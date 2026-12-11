#!/usr/bin/env python
"""The raw instrument's own positive control (spec 5.7, R76).

NOT part of the server import graph: a standalone operator tool.

It takes a stream of raw draws (recorded, from a ``record_dump.py``
manifest, or synthetic), bends a run of them by a known amount, and runs the
bent and the unbent stream through :class:`qbert0g.baseline.BaselineTracker`,
the server's own arithmetic. The bend is given in standard errors of the
draw (``sd(n)`` of the fingerprint) and is applied by adding a whole number
to the byte sum of each bent draw, so the shift of its mean is exact.

Because both streams share every unbent byte, the observed shift of a draw is
``z(bent) - z(unbent)``: the noise cancels and what remains is the instrument.

Predictions, for equal draw sizes ``n`` and a full window of ``W`` draws:

- frozen: every bent draw shifts by the bend;
- sliding: the draw that comes ``k`` draws after the bend began shifts by
  ``bend * (1 - min(k, W) / W) / sqrt(1 + 1 / W)``. A bend shorter than the
  window is recovered almost whole; one longer than the window fades to zero
  at that rate. After a bend ends, the draws whose window still holds bent
  draws shift by ``-bend * (bent draws in the window) / W / sqrt(1 + 1/W)``.
  The general form, used for every draw, is
  ``(b_k - sum of b over the window / W) / sqrt(1 + 1/W)``.

``sqrt(1 + 1/W)`` is the window's own uncertainty, ``sqrt(1 + n / N_w)`` with
``N_w = W n`` (spec 5.3). The check fails when any draw's observed shift is
further from its prediction than ``TOLERANCE_ABS + TOLERANCE_REL * |bend|``.

Usage:
    python scripts/instrument_check.py --synthetic --bend 0.5 --length 256 --window 1024
    python scripts/instrument_check.py --manifest dumps/df0.manifest.jsonl \\
        --fingerprint fingerprints/dragonfly-0_v2.json --bend 0.5 --length 64
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from qbert0g.baseline import BaselineTracker
from qbert0g.fingerprint import Fingerprint, load_fingerprint

#: The stated tolerance, in standard errors.
TOLERANCE_ABS = 0.001
TOLERANCE_REL = 0.01

STANDARD_DRAW = 4_800

#: A version 2 fingerprint of the ideal byte, for synthetic streams.
IDEAL_FINGERPRINT = {
    "schema": 2,
    "device_id": "synthetic",
    "firmware": "none",
    "ones_fraction": 0.5,
    "byte_mean": 127.5,
    "byte_std": math.sqrt((256**2 - 1) / 12),
    "bit_acf": {"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "8": 0.0},
    "neff_factor": 1.0,
    "quantum_fraction_tier": "unrated",
    "source_dumps_sha256": [],
    "fitted_utc": "1970-01-01T00:00:00+00:00",
    "session_ref": "instrument_check synthetic",
    "byte_acf": {str(lag): 0.0 for lag in range(1, 17)},
    "byte_neff_factor": 1.0,
    "draw_sd": {},
    "block_min_entropy_bits": 128.0,
    "device_mode": "synthetic",
}


def bend_draw(data: bytes, delta_sum: int) -> bytes:
    """Add exactly *delta_sum* to the byte sum of *data*, keeping every byte in 0..255."""
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int16)
    step = 1 if delta_sum > 0 else -1
    remaining = abs(delta_sum)
    while remaining:
        eligible = np.nonzero(arr < 255 if step > 0 else arr > 0)[0]
        if not eligible.size:
            raise ValueError(f"cannot bend a {len(data)}-byte draw by {delta_sum}")
        chosen = eligible[:remaining]
        arr[chosen] += step
        remaining -= chosen.size
    return arr.astype(np.uint8).tobytes()


def synthetic_draws(count: int, n: int = STANDARD_DRAW, seed: int = 0) -> list[bytes]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, n, dtype=np.uint8).tobytes() for _ in range(count)]


def ideal_fingerprint() -> tuple[Fingerprint, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ideal.json"
        path.write_text(json.dumps(IDEAL_FINGERPRINT), encoding="utf-8")
        return load_fingerprint(str(path))


def predict_sliding(bends: list[float], k: int, window: int) -> float:
    """``(b_k - sum of b over the W draws before k / W) / sqrt(1 + 1/W)``."""
    before = bends[max(0, k - window) : k]
    return (bends[k] - sum(before) / window) / math.sqrt(1.0 + 1.0 / window)


def check(
    draws: list[bytes],
    fingerprint: tuple[Fingerprint, str],
    *,
    bend: float,
    length: int,
    window: int,
    start: int | None = None,
    window_max_age_s: float = 1e18,
) -> dict[str, object]:
    """Bend *length* draws from *start* by *bend* standard errors; compare with predictions."""
    if not draws:
        raise ValueError("no draws")
    n = len(draws[0])
    if any(len(d) != n for d in draws):
        raise ValueError("the check needs equal draw sizes")
    start = window if start is None else start
    if start < window:
        raise ValueError(f"the bend must start after the window is full (start >= W = {window})")
    if start + length > len(draws):
        raise ValueError(f"{len(draws)} draws do not hold W = {window} plus a bend of {length}")

    fp, sha = fingerprint
    sd = fp.sd(n)
    delta_sum = round(bend * sd * n)
    achieved = delta_sum / n / sd
    trackers = {
        name: BaselineTracker(
            {"card": (fp, sha)}, window_draws=window, window_max_age_s=window_max_age_s
        )
        for name in ("plain", "bent")
    }
    bends = [bend if start <= i < start + length else 0.0 for i in range(len(draws))]
    tolerance = TOLERANCE_ABS + TOLERANCE_REL * abs(bend)
    rows: list[dict[str, object]] = []
    worst = {"frozen": 0.0, "sliding": 0.0}
    for i, data in enumerate(draws):
        t = float(i)
        plain = trackers["plain"].observe("card", data, t)
        bent_data = bend_draw(data, delta_sum) if bends[i] else data
        bent = trackers["bent"].observe("card", bent_data, t)
        if i < start:
            continue
        frozen_obs = bent.z_frozen - plain.z_frozen
        sliding_obs = bent.z_sliding - plain.z_sliding
        frozen_pred = bends[i]
        sliding_pred = predict_sliding(bends, i, window)
        worst["frozen"] = max(worst["frozen"], abs(frozen_obs - frozen_pred))
        worst["sliding"] = max(worst["sliding"], abs(sliding_obs - sliding_pred))
        rows.append(
            {
                "k": i - start,
                "bent": bool(bends[i]),
                "frozen_predicted": frozen_pred,
                "frozen_observed": frozen_obs,
                "sliding_predicted": sliding_pred,
                "sliding_observed": sliding_obs,
            }
        )
    bent_rows = [r for r in rows if r["bent"]]
    return {
        "draw_bytes": n,
        "window_draws": window,
        "bend_se": bend,
        "bend_achieved_se": achieved,
        "bend_bytes_per_draw": delta_sum,
        "length": length,
        "longer_than_window": length > window,
        "tolerance": tolerance,
        "tolerance_rule": f"{TOLERANCE_ABS} + {TOLERANCE_REL} * |bend| standard errors",
        "frozen_mean_shift": float(np.mean([r["frozen_observed"] for r in bent_rows])),
        "sliding_mean_shift": float(np.mean([r["sliding_observed"] for r in bent_rows])),
        "worst_error": worst,
        "passed": worst["frozen"] <= tolerance and worst["sliding"] <= tolerance,
        "rows": rows,
    }


def _summary(result: dict) -> str:
    lines = [
        f"bend {result['bend_se']} SE (achieved {result['bend_achieved_se']:.6f}) for "
        f"{result['length']} draws of {result['draw_bytes']} bytes, W = {result['window_draws']}"
        + (" (longer than the window)" if result["longer_than_window"] else ""),
        f"{'k':>6} {'frozen pred':>12} {'frozen obs':>12} {'sliding pred':>13} "
        f"{'sliding obs':>12}",
    ]
    rows = result["rows"]
    picks = sorted({0, 1, len(rows) // 4, len(rows) // 2, result["length"] - 1,
                    result["length"], len(rows) - 1} & set(range(len(rows))))
    for idx in picks:
        r = rows[idx]
        lines.append(
            f"{r['k']:>6} {r['frozen_predicted']:>12.6f} {r['frozen_observed']:>12.6f} "
            f"{r['sliding_predicted']:>13.6f} {r['sliding_observed']:>12.6f}"
        )
    lines.append(
        f"worst error: frozen {result['worst_error']['frozen']:.2e}, sliding "
        f"{result['worst_error']['sliding']:.2e}; tolerance {result['tolerance']:.2e} "
        f"({result['tolerance_rule']})"
    )
    lines.append("PASSED" if result["passed"] else "FAILED")
    return "\n".join(lines)


def _manifest_draws(manifest: Path, n: int) -> list[bytes]:
    spec = importlib.util.spec_from_file_location(
        "characterise", Path(__file__).resolve().parent / "characterise.py"
    )
    characterise = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("characterise", characterise)
    spec.loader.exec_module(characterise)
    draws: list[bytes] = []
    for segment in characterise.load_manifest(manifest):
        for k in range(len(segment.data) // n):
            draws.append(segment.data[k * n : (k + 1) * n])
    return draws


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="a record_dump.py manifest")
    source.add_argument("--synthetic", action="store_true", help="a seeded uniform stream")
    parser.add_argument("--fingerprint", type=Path, help="version 2 fingerprint (recorded stream)")
    parser.add_argument("--bend", type=float, default=0.5, help="standard errors")
    parser.add_argument("--length", type=int, default=64, help="bent draws")
    parser.add_argument("--window", type=int, default=4096, help="W")
    parser.add_argument("--draw-bytes", type=int, default=STANDARD_DRAW)
    parser.add_argument("--after", type=int, default=None, help="draws to follow after the bend")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="write the result as JSON")
    args = parser.parse_args(argv)

    after = args.window if args.after is None else args.after
    if args.synthetic:
        draws = synthetic_draws(args.window + args.length + after, args.draw_bytes, args.seed)
        fingerprint = ideal_fingerprint()
    else:
        if args.fingerprint is None:
            sys.exit("a recorded stream needs --fingerprint (the card's version 2 file)")
        draws = _manifest_draws(args.manifest, args.draw_bytes)
        fingerprint = load_fingerprint(str(args.fingerprint))
    result = check(draws, fingerprint, bend=args.bend, length=args.length, window=args.window)
    print(_summary(result))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    main()
