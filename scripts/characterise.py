#!/usr/bin/env python
"""Characterise a card from a dump manifest: the version 2 fingerprint and a report.

NOT part of the server import graph: a standalone operator tool (spec 5.7,
R73-R75). It supersedes ``fit_fingerprint.py``, which stays as a thin entry
point to the fitting functions here.

Input: a JSONL manifest written by ``scripts/record_dump.py``, one line per
segment (``utc``, ``file``, ``offset``, ``length``, ``sha256``,
``device_id``). Each segment is one read of the card; nothing is ever
computed across a segment boundary (consecutive segments are not
consecutive measurements).

Output, in ``<out>/<device>_<UTC date>_v<version>/``:

- ``fingerprint.json``  the version 2 fingerprint (``qbert0g.fingerprint``);
- ``report.json``       every number of the report, machine-readable;
- ``report.md``         the same, for a human.

The report holds every item of the table in spec 5.7: the byte histogram,
the share of ones, byte mean and spread, the bit and byte correlations, two
min-entropy estimates of a 16-byte block, the distribution of the draw's
statistic at 4,800 and 12,800 bytes, the uniformity of ``u`` under AES,
raw frozen and raw sliding, the Allan deviation of the draw mean, the
recommended window, when a frozen baseline is stale, and the identity of the
characterisation.

The reference arithmetic (``sd(n)``, ``z_frozen``, ``z_sliding``, the
window) is the server's own: the fingerprint is loaded with
:func:`qbert0g.fingerprint.load_fingerprint` and the dump is replayed
through :class:`qbert0g.baseline.BaselineTracker`, so the offline numbers
are the numbers the server would serve.

Usage:
    python scripts/characterise.py --manifest dumps/dragonfly-0.manifest.jsonl \\
        --out characterisation/ --firmware 1.7 --device-mode raw --feed-rate 2.0
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qbert0g.baseline import BaselineTracker
from qbert0g.config import DEFAULT_DISCARD_BITS, DEFAULT_KEY, QF_TIERS
from qbert0g.fingerprint import Fingerprint, load_fingerprint
from qbert0g.profiles import aes128_raw_bytes_needed, aes128_truncate

#: Version of this tool; recorded in every report and fingerprint session.
TOOL_VERSION = "2.0"

#: Bit lags of ``bit_acf`` (unchanged from version 1 fingerprints).
ACF_LAGS = (1, 2, 3, 4, 8)

#: Byte lags of ``byte_acf`` (spec 5.2).
BYTE_ACF_LAGS = tuple(range(1, 17))

#: The standard draw (bytes to the amplifier) and its raw bytes under the
#: default AES conditioning (spec 2.1).
STANDARD_DRAW = 4_800
STANDARD_RAW = aes128_raw_bytes_needed(STANDARD_DRAW, DEFAULT_DISCARD_BITS)  # 12,800
DRAW_SIZES = (STANDARD_DRAW, STANDARD_RAW)

#: A measured ``draw_sd`` is written to the fingerprint only when it rests on
#: at least this many draws; below it the model value serves ``sd(n)``.
MIN_DRAW_SD_BLOCKS = 30

#: The ideal byte the engine compares with (spec 5.3, ideal): the mean and the
#: standard deviation of one uniform byte, qr-sampler's ``UNIFORM_BYTE_STD``.
#: Until December 2026 the engine used 255 / sqrt(12) = 73.612 and so did this
#: script; a report made before then has a ``u`` under AES that is 0.39% too
#: wide in ``z``.
IDEAL_MEAN = 127.5
IDEAL_STD = math.sqrt((256**2 - 1) / 12)

#: Min-entropy: confidence of the upper bounds on probabilities (99%).
MIN_ENTROPY_ALPHA = 0.01
MCV_Z = 2.576  # 99% two-sided normal quantile, as in SP 800-90B 6.3.1
BLOCK_BYTES = 16

#: Allan deviation grid: one minute to a day, doubling.
ALLAN_TAUS_S = (*[60 * 2**k for k in range(11)], 86_400)  # 60 s .. 61,440 s, 1 day
MIN_ALLAN_PAIRS = 3
WHITE_TOLERANCE = 0.25  # "follows the white-noise line within 25%"

#: A frozen baseline is stale when the mean has drifted by this many standard
#: errors of the standard draw: the bend whose KS distance is the thesis
#: tolerance 0.005 (KS distance of a bend e is about 0.4 e).
STALE_BEND_SE = 0.0125

#: One session of the thesis protocol, and a default reply, in seconds.
SESSION_S = 1_800.0
DEFAULT_REPLY_S = 60.0

#: KS: DKW margin at this level.
DKW_ALPHA = 0.05
THESIS_KS_TOLERANCE = 0.005

#: The sentences of R38, quoted verbatim wherever the reference is chosen.
REFERENCE_CHOICE = (
    "A frozen baseline sees a sustained push, and it also reads the card's drift as "
    "a push. A sliding baseline removes drift, and with it any push that lasts "
    "longer than the window."
)


# ── input ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Segment:
    """One read of the card: its bytes and when it was taken."""

    t: float  # UTC epoch seconds
    utc: str
    data: bytes
    sha256: str
    device_id: str


def parse_utc(value: str) -> float:
    stamp = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=datetime.UTC)
    return stamp.timestamp()


def load_manifest(path: Path) -> list[Segment]:
    """Read every segment of a manifest, checking each SHA-256; sorted by time."""
    segments: list[Segment] = []
    handles: dict[Path, bytes] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        bin_path = (path.parent / entry["file"]).resolve()
        if bin_path not in handles:
            handles[bin_path] = bin_path.read_bytes()
        offset, length = int(entry["offset"]), int(entry["length"])
        data = handles[bin_path][offset : offset + length]
        if len(data) != length:
            raise SystemExit(f"{path}:{number}: segment runs past the end of {bin_path}")
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry["sha256"]:
            raise SystemExit(f"{path}:{number}: sha256 mismatch ({digest} != {entry['sha256']})")
        segments.append(
            Segment(
                t=parse_utc(entry["utc"]),
                utc=entry["utc"],
                data=data,
                sha256=digest,
                device_id=str(entry.get("device_id", "")),
            )
        )
    if not segments:
        raise SystemExit(f"{path}: no segments")
    segments.sort(key=lambda s: s.t)
    return segments


# ── bytes and bits ───────────────────────────────────────────────────────────


def _pooled_acf(arrays: list[np.ndarray], mean: float, lags: tuple[int, ...]) -> dict[int, float]:
    """ACF pooled over arrays, centred on *mean*, never across array boundaries."""
    numerators = dict.fromkeys(lags, 0.0)
    denominator = 0.0
    for values in arrays:
        x = values.astype(np.float64) - mean
        denominator += float(np.dot(x, x))
        for lag in lags:
            if len(x) > lag:
                numerators[lag] += float(np.dot(x[:-lag], x[lag:]))
    if denominator <= 0.0:
        raise SystemExit("characterise: degenerate dumps (zero variance)")
    return {lag: numerators[lag] / denominator for lag in lags}


def _neff(acf: dict[int, float], name: str) -> float:
    total = sum(acf.values())
    denominator = 1.0 + 2.0 * total
    if denominator <= 0.0:
        raise SystemExit(
            f"characterise: {name} sum {total:.6f} leaves no positive effective sample "
            "size (1 + 2*sum(rho) <= 0); this fingerprint would be refused"
        )
    return 1.0 / denominator


def fit_v1(dumps: list[bytes]) -> dict[str, object]:
    """The version 1 statistics: ones fraction, byte mean and spread, bit ACF, neff.

    Bit ACF at lag k pools per-dump numerators and denominators centred on
    the global bit mean, so no lagged product crosses a dump boundary.
    """
    arr = np.frombuffer(b"".join(dumps), dtype=np.uint8)
    if arr.size == 0:
        raise SystemExit("characterise: dumps are empty")
    ones_fraction = float(np.unpackbits(arr).mean())
    bit_arrays = [np.unpackbits(np.frombuffer(d, dtype=np.uint8)) for d in dumps]
    bit_acf = _pooled_acf(bit_arrays, ones_fraction, ACF_LAGS)
    return {
        "ones_fraction": ones_fraction,
        "byte_mean": float(arr.mean()),
        "byte_std": float(arr.std()),
        "bit_acf": bit_acf,
        "neff_factor": _neff(bit_acf, "bit ACF"),
    }


def byte_correlations(dumps: list[bytes], byte_mean: float) -> dict[str, object]:
    arrays = [np.frombuffer(d, dtype=np.uint8) for d in dumps]
    byte_acf = _pooled_acf(arrays, byte_mean, BYTE_ACF_LAGS)
    return {"byte_acf": byte_acf, "byte_neff_factor": _neff(byte_acf, "byte ACF")}


def histogram(dumps: list[bytes]) -> list[int]:
    counts = np.zeros(256, dtype=np.int64)
    for d in dumps:
        counts += np.bincount(np.frombuffer(d, dtype=np.uint8), minlength=256)
    return [int(c) for c in counts]


# ── min-entropy (SP 800-90B, over bytes) ─────────────────────────────────────


def min_entropy(dumps: list[bytes]) -> dict[str, object]:
    """Two estimates of the min-entropy of a 16-byte block, in the manner of SP 800-90B.

    - most common value (6.3.1): the byte probability's 99% upper bound
      ``p_u = p + 2.576 sqrt(p (1 - p) / (N - 1))``; a block holds
      ``16 * -log2(p_u)`` bits.
    - order-1 Markov (6.3.3, over bytes): the initial and transition
      probabilities each raised to a 99% upper bound
      ``p + sqrt(ln(1/alpha) / (2 n))`` (Hoeffding), then the probability of
      the most likely 16-byte path, found by dynamic programming.

    The lower is the estimate. Each estimator sees only the dependencies it
    models, so the true min-entropy may be lower still.
    """
    counts = np.zeros(256, dtype=np.float64)
    transitions = np.zeros(256 * 256, dtype=np.float64)
    for d in dumps:
        x = np.frombuffer(d, dtype=np.uint8)
        counts += np.bincount(x, minlength=256)
        if len(x) > 1:
            pairs = x[:-1].astype(np.int64) * 256 + x[1:]
            transitions += np.bincount(pairs, minlength=256 * 256)
    total = counts.sum()
    if total < 2:
        raise SystemExit("characterise: too few bytes for a min-entropy estimate")

    p_max = counts.max() / total
    p_u = min(1.0, p_max + MCV_Z * math.sqrt(p_max * (1.0 - p_max) / (total - 1)))
    mcv_byte = -math.log2(p_u)

    log_alpha = math.log(1.0 / MIN_ENTROPY_ALPHA)
    p0 = np.minimum(1.0, counts / total + math.sqrt(log_alpha / (2.0 * total)))
    matrix = transitions.reshape(256, 256)
    row = matrix.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        bound = np.where(
            row > 0,
            np.minimum(1.0, matrix / row + np.sqrt(log_alpha / (2.0 * np.maximum(row, 1)))),
            1.0,
        )
        log_t = np.log2(bound)
        path = np.log2(p0)
    for _ in range(BLOCK_BYTES - 1):
        path = np.max(path[:, None] + log_t, axis=0)
    markov_block = -float(path.max())

    mcv_block = BLOCK_BYTES * mcv_byte
    estimate = min(mcv_block, markov_block, 128.0)
    return {
        "bytes": int(total),
        "alpha": MIN_ENTROPY_ALPHA,
        "mcv": {
            "p_max": float(p_max),
            "p_upper": float(p_u),
            "bits_per_byte": mcv_byte,
            "bits_per_block": min(mcv_block, 128.0),
        },
        "markov": {"bits_per_block": min(markov_block, 128.0)},
        "block_bits": estimate,
        "half_block_bits": estimate / 2.0,
        "served_bits_per_block": 128 - DEFAULT_DISCARD_BITS,
        "note": (
            "Upper bound on the true value: each estimator sees only the dependencies "
            "it models (none for the most common value, one byte back for Markov)."
        ),
    }


# ── the draw statistic ───────────────────────────────────────────────────────


def draw_means(segments: list[Segment], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Means of consecutive non-overlapping n-byte draws inside each segment, with times."""
    means: list[np.ndarray] = []
    times: list[np.ndarray] = []
    for s in segments:
        k = len(s.data) // n
        if not k:
            continue
        x = np.frombuffer(s.data, dtype=np.uint8)[: k * n].reshape(k, n)
        means.append(x.mean(axis=1))
        times.append(np.full(k, s.t))
    if not means:
        return np.empty(0), np.empty(0)
    return np.concatenate(means), np.concatenate(times)


def draw_statistic(segments: list[Segment], byte_std: float, byte_neff: float) -> dict:
    """The draw mean at each standard size: its mean and its spread.

    The spread is pooled **within segments** (each draw against the mean of
    its own segment, ``sum of squares / (draws - segments)``), so the slow
    drift of the card between segments does not enter the scale of a draw:
    the drift is measured on its own, by the Allan deviation. A draw size
    whose spread rests on fewer than ``MIN_DRAW_SD_BLOCKS`` degrees of freedom
    is reported but not written to the fingerprint.
    """
    out: dict[str, dict] = {}
    for n in DRAW_SIZES:
        model = byte_std / math.sqrt(n * byte_neff)
        all_means: list[np.ndarray] = []
        squares = 0.0
        dof = 0
        for s in segments:
            per, _ = draw_means([s], n)
            if per.size:
                all_means.append(per)
            if per.size >= 2:
                squares += float(np.sum((per - per.mean()) ** 2))
                dof += per.size - 1
        means = np.concatenate(all_means) if all_means else np.empty(0)
        entry: dict[str, object] = {"draws": int(means.size), "dof": dof, "model_sd": model}
        if means.size:
            entry["mean"] = float(means.mean())
        if dof >= 1:
            entry["sd"] = math.sqrt(squares / dof)
            entry["sd_over_model"] = entry["sd"] / model
        entry["stored"] = dof >= MIN_DRAW_SD_BLOCKS
        out[str(n)] = entry
    return out


# ── uniformity of u ──────────────────────────────────────────────────────────


def phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def ks_uniform(u: list[float]) -> dict[str, object]:
    """KS distance of *u* from the uniform law, with its DKW margin."""
    m = len(u)
    if not m:
        return {"draws": 0, "ks": None, "dkw_margin": None, "within_margin": None}
    x = np.sort(np.asarray(u, dtype=np.float64))
    i = np.arange(1, m + 1)
    ks = float(max(np.max(i / m - x), np.max(x - (i - 1) / m)))
    margin = math.sqrt(math.log(2.0 / DKW_ALPHA) / (2.0 * m))
    return {
        "draws": m,
        "ks": ks,
        "dkw_margin": margin,
        "within_margin": ks <= margin,
        "thesis_tolerance": THESIS_KS_TOLERANCE,
        "resolves_tolerance": margin <= THESIS_KS_TOLERANCE,
    }


def u_aes(segments: list[Segment]) -> list[float]:
    """``u`` of standard AES draws (default key and discard), against the ideal byte."""
    key = bytes.fromhex(DEFAULT_KEY)
    se = IDEAL_STD / math.sqrt(STANDARD_DRAW)
    out: list[float] = []
    for s in segments:
        for k in range(len(s.data) // STANDARD_RAW):
            raw = s.data[k * STANDARD_RAW : (k + 1) * STANDARD_RAW]
            served = aes128_truncate(raw, STANDARD_DRAW, key, DEFAULT_DISCARD_BITS)
            mean = np.frombuffer(served, dtype=np.uint8).mean()
            out.append(phi((float(mean) - IDEAL_MEAN) / se))
    return out


def replay_raw(
    segments: list[Segment],
    fingerprint: Fingerprint,
    sha256: str,
    *,
    window_draws: int,
    window_max_age_s: float,
    n: int = STANDARD_DRAW,
) -> dict[str, object]:
    """Replay raw standard draws through the server's tracker, in time order."""
    tracker = BaselineTracker(
        {"card": (fingerprint, sha256)},
        window_draws=window_draws,
        window_max_age_s=window_max_age_s,
    )
    frozen: list[float] = []
    sliding_full: list[float] = []
    sliding_any: list[float] = []
    for s in segments:
        for k in range(len(s.data) // n):
            obs = tracker.observe("card", s.data[k * n : (k + 1) * n], s.t)
            frozen.append(phi(obs.z_frozen))
            if obs.z_sliding is not None:
                sliding_any.append(phi(obs.z_sliding))
                if obs.window_full:
                    sliding_full.append(phi(obs.z_sliding))
    partial = len(sliding_full) < 20
    sliding = ks_uniform(sliding_any if partial else sliding_full)
    sliding.update(
        {
            "window_draws": window_draws,
            "window_max_age_s": window_max_age_s,
            "full_window_draws": len(sliding_full),
            "partial_window": partial,
        }
    )
    return {"frozen": ks_uniform(frozen), "sliding": sliding}


# ── drift ────────────────────────────────────────────────────────────────────


def allan(means: np.ndarray, times: np.ndarray, sd: float) -> list[dict[str, object]]:
    """Allan deviation of the draw mean over the log grid of averaging times.

    Draws are averaged in time bins of width tau; the Allan variance is half
    the mean square difference of consecutive non-empty bins. The white-noise
    line is what independent draws of scale ``sd`` would give for the same
    bins: ``0.5 sd^2 (1/m_a + 1/m_b)`` averaged over the pairs.
    """
    rows: list[dict[str, object]] = []
    if means.size == 0:
        return rows
    t0 = float(times.min())
    for tau in ALLAN_TAUS_S:
        bins = np.floor((times - t0) / tau).astype(np.int64)
        index, inverse, count = np.unique(bins, return_inverse=True, return_counts=True)
        sums = np.bincount(inverse, weights=means)
        bin_means = sums / count
        adjacent = np.nonzero(np.diff(index) == 1)[0]
        row: dict[str, object] = {"tau_s": tau, "pairs": int(adjacent.size)}
        if adjacent.size >= MIN_ALLAN_PAIRS:
            diffs = bin_means[adjacent + 1] - bin_means[adjacent]
            avar = 0.5 * float(np.mean(diffs**2))
            white = 0.5 * sd**2 * float(np.mean(1.0 / count[adjacent] + 1.0 / count[adjacent + 1]))
            # The excess over white noise that is beyond the noise of the estimate
            # itself (two standard errors of an Allan variance on `pairs` pairs).
            noise = white * 2.0 * math.sqrt(2.0 / adjacent.size)
            drift_var = max(0.0, avar - white - noise)
            row.update(
                {
                    "draws_per_bin": float(np.mean(count[adjacent])),
                    "adev": math.sqrt(avar),
                    "white_adev": math.sqrt(white),
                    "ratio": math.sqrt(avar / white),
                    "follows_white": abs(math.sqrt(avar / white) - 1.0) <= WHITE_TOLERANCE,
                    "drift": math.sqrt(2.0 * drift_var),
                    "drift_se": math.sqrt(2.0 * drift_var) / sd,
                }
            )
        rows.append(row)
    return rows


def recommend_window(
    rows: list[dict[str, object]], *, feed_rate: float, reply_s: float
) -> dict[str, object]:
    """The longest tau, from the shortest up, at which the Allan deviation is white."""
    measured = [r for r in rows if "adev" in r]
    tau: float | None = None
    for r in measured:
        if not r["follows_white"]:
            break
        tau = float(r["tau_s"])
    warnings: list[str] = []
    if tau is None:
        warnings.append(
            "The Allan deviation is not white at the shortest averaging time measured: "
            "the card drifts faster than one minute, or the dump is too short. No window "
            "is recommended."
        )
        return {
            "tau_s": None,
            "window_draws": None,
            "window_max_age_s": None,
            "feed_rate_draws_per_s": feed_rate,
            "warnings": warnings,
        }
    longest = float(measured[-1]["tau_s"])
    if tau == longest:
        warnings.append(
            f"The Allan deviation is white up to the longest averaging time measured "
            f"({tau:.0f} s): no drift was seen, and a longer dump could allow a longer window."
        )
    if tau < SESSION_S:
        warnings.append(
            f"The window ({tau:.0f} s) is shorter than one {SESSION_S:.0f}-second session: "
            "a push that lasts a session would fade under the sliding baseline."
        )
    return {
        "tau_s": tau,
        "window_draws": max(1, round(tau * feed_rate)),
        "window_max_age_s": tau,
        "feed_rate_draws_per_s": feed_rate,
        "replies_per_window": tau / reply_s,
        "sessions_per_window": tau / SESSION_S,
        "reply_s": reply_s,
        "session_s": SESSION_S,
        "warnings": warnings,
    }


def staleness(rows: list[dict[str, object]]) -> dict[str, object]:
    """The shortest tau at which the drift of the mean exceeds 0.0125 standard errors."""
    measured = [r for r in rows if "adev" in r]
    for r in measured:
        if r["drift_se"] > STALE_BEND_SE:
            return {
                "threshold_se": STALE_BEND_SE,
                "stale_after_s": float(r["tau_s"]),
                "reached": True,
                "advice": (
                    f"Characterise the card again at least every {r['tau_s']} s of "
                    "operation, or use the sliding baseline."
                ),
            }
    span = float(measured[-1]["tau_s"]) if measured else 0.0
    return {
        "threshold_se": STALE_BEND_SE,
        "stale_after_s": None,
        "reached": False,
        "longest_measured_s": span,
        "advice": (
            f"The drift stayed below {STALE_BEND_SE} standard errors over the longest time "
            f"measured ({span:.0f} s); characterise the card again after at most that long, "
            "or take a longer dump."
        ),
    }


# ── identity ─────────────────────────────────────────────────────────────────


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


# ── the run ──────────────────────────────────────────────────────────────────


def characterise(
    segments: list[Segment],
    out_root: Path,
    *,
    device_id: str = "",
    firmware: str = "",
    device_mode: str = "raw",
    tier: str = "unrated",
    session: str = "",
    version: int = 1,
    feed_rate: float = 1.0,
    reply_s: float = DEFAULT_REPLY_S,
    window_draws: int | None = None,
    now: datetime.datetime | None = None,
) -> Path:
    """Write the fingerprint and the report; returns the output folder."""
    now = now or datetime.datetime.now(datetime.UTC)
    devices = {s.device_id for s in segments if s.device_id}
    if device_id and devices - {device_id}:
        raise SystemExit(f"manifest names devices {sorted(devices)}, expected {device_id!r}")
    if len(devices) > 1:
        raise SystemExit(f"manifest mixes devices {sorted(devices)}: characterise one card")
    device_id = device_id or (devices.pop() if devices else "")
    if not device_id:
        raise SystemExit("no device id: pass --device-id or a manifest that names one")

    dumps = [s.data for s in segments]
    v1 = fit_v1(dumps)
    corr = byte_correlations(dumps, float(v1["byte_mean"]))
    entropy = min_entropy(dumps)
    stat = draw_statistic(segments, float(v1["byte_std"]), float(corr["byte_neff_factor"]))
    if entropy["block_bits"] <= 0.0:
        raise SystemExit("characterise: zero min-entropy; the dump is constant")

    folder = out_root / f"{device_id}_{now.strftime('%Y-%m-%d')}_v{version}"
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        "schema": 2,
        "device_id": device_id,
        "firmware": firmware,
        "ones_fraction": v1["ones_fraction"],
        "byte_mean": v1["byte_mean"],
        "byte_std": v1["byte_std"],
        "bit_acf": {str(k): v for k, v in v1["bit_acf"].items()},
        "neff_factor": v1["neff_factor"],
        "quantum_fraction_tier": tier,
        "source_dumps_sha256": [s.sha256 for s in segments],
        "fitted_utc": now.isoformat(timespec="seconds"),
        "session_ref": session or f"characterise.py {TOOL_VERSION}",
        "byte_acf": {str(k): v for k, v in corr["byte_acf"].items()},
        "byte_neff_factor": corr["byte_neff_factor"],
        "draw_sd": {
            n: {"sd": e["sd"], "blocks": e["draws"]} for n, e in stat.items() if e["stored"]
        },
        "block_min_entropy_bits": entropy["block_bits"],
        "device_mode": device_mode,
    }
    fp_path = folder / "fingerprint.json"
    fp_path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    fp, fp_sha = load_fingerprint(str(fp_path))  # the server's validation and arithmetic

    sd = fp.sd(STANDARD_DRAW)
    means, times = draw_means(segments, STANDARD_DRAW)
    rows = allan(means, times, sd)
    window = recommend_window(rows, feed_rate=feed_rate, reply_s=reply_s)
    stale = staleness(rows)
    replay_w = window_draws or window["window_draws"] or 4096
    replay_age = float(window["window_max_age_s"] or 3600.0)
    raw = replay_raw(segments, fp, fp_sha, window_draws=replay_w, window_max_age_s=replay_age)
    arr = np.frombuffer(b"".join(dumps), dtype=np.uint8)

    report = {
        "identity": {
            "device_id": device_id,
            "firmware": firmware,
            "device_mode": device_mode,
            "characterised_utc": now.isoformat(timespec="seconds"),
            "first_segment_utc": segments[0].utc,
            "last_segment_utc": segments[-1].utc,
            "segments": len(segments),
            "bytes": int(arr.size),
            "dumps_sha256": [s.sha256 for s in segments],
            "tool": "scripts/characterise.py",
            "tool_version": TOOL_VERSION,
            "commit": git_commit(),
            "fingerprint_sha256": fp_sha,
        },
        "histogram": histogram(dumps),
        "ones_fraction": v1["ones_fraction"],
        "byte_mean": v1["byte_mean"],
        "byte_std": v1["byte_std"],
        "correlations": {
            "bit_acf": {str(k): v for k, v in v1["bit_acf"].items()},
            "neff_factor": v1["neff_factor"],
            "byte_acf": {str(k): v for k, v in corr["byte_acf"].items()},
            "byte_neff_factor": corr["byte_neff_factor"],
        },
        "min_entropy": entropy,
        "draw_statistic": stat,
        "uniformity": {
            "aes128": {
                "key": DEFAULT_KEY,
                "discard_bits": DEFAULT_DISCARD_BITS,
                **ks_uniform(u_aes(segments)),
            },
            "raw_frozen": raw["frozen"],
            "raw_sliding": raw["sliding"],
        },
        "drift": {"draw_bytes": STANDARD_DRAW, "sd": sd, "allan": rows},
        "window": window,
        "stale": stale,
        "reference_choice": REFERENCE_CHOICE,
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (folder / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return folder


def _f(value: object, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def render_markdown(r: dict) -> str:
    ident = r["identity"]
    lines = [
        f"# Characterisation of {ident['device_id']}",
        "",
        "## Identity",
        "",
        f"- firmware: {ident['firmware'] or 'not given'}",
        f"- device mode: {ident['device_mode']}",
        f"- date (UTC): {ident['characterised_utc']}",
        f"- dumps: {ident['segments']} segments, {ident['bytes']} bytes, "
        f"{ident['first_segment_utc']} to {ident['last_segment_utc']}",
        f"- tool: {ident['tool']} {ident['tool_version']}, commit {ident['commit']}",
        f"- fingerprint sha256: {ident['fingerprint_sha256']}",
        "- dump sha256: " + ", ".join(ident["dumps_sha256"][:4])
        + (" ..." if len(ident["dumps_sha256"]) > 4 else ""),
        "",
        "## Byte histogram, share of ones, byte mean and spread",
        "",
        f"- share of ones: {_f(r['ones_fraction'], 8)}",
        f"- byte mean: {_f(r['byte_mean'], 8)} (ideal 127.5)",
        f"- byte spread (sd): {_f(r['byte_std'], 8)}",
        f"- histogram: min count {min(r['histogram'])}, max count {max(r['histogram'])} "
        "(all 256 counts in report.json)",
        "",
        "## Correlation between neighbouring bits and bytes",
        "",
        "| lag | bit ACF | byte ACF |",
        "|---|---|---|",
    ]
    bit, byte = r["correlations"]["bit_acf"], r["correlations"]["byte_acf"]
    for lag in BYTE_ACF_LAGS:
        lines.append(f"| {lag} | {_f(bit.get(str(lag)))} | {_f(byte[str(lag)])} |")
    lines += [
        "",
        f"neff factor (bits) {_f(r['correlations']['neff_factor'])}, "
        f"(bytes) {_f(r['correlations']['byte_neff_factor'])}. "
        "Never computed across segment boundaries.",
        "",
        "## Min-entropy of a 16-byte block",
        "",
    ]
    me = r["min_entropy"]
    lines += [
        f"- most common value (99% bound): {_f(me['mcv']['bits_per_block'])} bits",
        f"- order-1 Markov, most likely 16-byte path (99% bounds): "
        f"{_f(me['markov']['bits_per_block'])} bits",
        f"- estimate (the lower): {_f(me['block_bits'])} bits; half of it "
        f"{_f(me['half_block_bits'])} against {me['served_bits_per_block']} bits served per block",
        f"- {me['note']}",
        "",
        "## Distribution of the draw's statistic",
        "",
        "| draw bytes | draws | mean | sd | model sd | sd / model | in fingerprint |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, e in r["draw_statistic"].items():
        lines.append(
            f"| {n} | {e['draws']} | {_f(e.get('mean'))} | {_f(e.get('sd'))} | "
            f"{_f(e['model_sd'])} | {_f(e.get('sd_over_model'))} | {_f(e['stored'])} |"
        )
    lines += [
        "",
        "## Uniformity of u under each instrument",
        "",
        "| instrument | draws | KS distance | DKW margin (95%) | within margin |",
        "|---|---|---|---|---|",
    ]
    for name, label in (
        ("aes128", "AES-128 (zero key, 80 bits discarded), ideal byte"),
        ("raw_frozen", "raw, frozen baseline"),
        ("raw_sliding", "raw, sliding baseline (window replayed in time order)"),
    ):
        u = r["uniformity"][name]
        lines.append(
            f"| {label} | {u['draws']} | {_f(u['ks'])} | {_f(u['dkw_margin'])} | "
            f"{_f(u['within_margin'])} |"
        )
    sl = r["uniformity"]["raw_sliding"]
    lines += [
        "",
        f"Sliding replay: W = {sl['window_draws']}, max age {_f(sl['window_max_age_s'])} s, "
        f"{sl['full_window_draws']} draws with a full window"
        + (" (too few: the KS row uses every draw with a non-empty window)."
           if sl["partial_window"] else "."),
        "",
        "## Drift: Allan deviation of the draw mean",
        "",
        f"Draws of {r['drift']['draw_bytes']} bytes, sd(n) = {_f(r['drift']['sd'])}.",
        "",
        "| tau (s) | pairs | draws per bin | Allan dev | white line | ratio | white | "
        "drift (SE) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in r["drift"]["allan"]:
        lines.append(
            f"| {row['tau_s']} | {row['pairs']} | {_f(row.get('draws_per_bin'))} | "
            f"{_f(row.get('adev'))} | {_f(row.get('white_adev'))} | {_f(row.get('ratio'))} | "
            f"{_f(row.get('follows_white'))} | {_f(row.get('drift_se'))} |"
        )
    w = r["window"]
    lines += [
        "",
        "## Recommended window",
        "",
        f"- averaging time: {_f(w['tau_s'])} s; at {w['feed_rate_draws_per_s']} draws per "
        f"second, W = {_f(w['window_draws'])} and window_max_age_s = {_f(w['window_max_age_s'])}",
    ]
    if w["tau_s"] is not None:
        lines.append(
            f"- the window spans {_f(w['replies_per_window'], 3)} replies of {w['reply_s']} s "
            f"and {_f(w['sessions_per_window'], 3)} sessions of {w['session_s']} s"
        )
    lines += [f"- WARNING: {text}" for text in w["warnings"]]
    s = r["stale"]
    lines += [
        "",
        "## When a frozen baseline is stale",
        "",
        f"- threshold: a drift of {s['threshold_se']} standard errors of the standard draw "
        "(the bend whose KS distance is the thesis tolerance 0.005)",
        f"- stale after: {_f(s['stale_after_s'])} s",
        f"- {s['advice']}",
        "",
        "## Choosing the reference",
        "",
        f"> {r['reference_choice']}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    parser.add_argument("--device-id", default="")
    parser.add_argument("--firmware", default="")
    parser.add_argument("--device-mode", default="raw")
    parser.add_argument("--tier", default="unrated", choices=sorted(QF_TIERS))
    parser.add_argument("--session", default="")
    parser.add_argument("--version", type=int, default=1, help="characterisation version")
    parser.add_argument(
        "--feed-rate",
        type=float,
        default=1.0,
        help="expected reads per second of the card (the coherence monitor alone: 1)",
    )
    parser.add_argument("--reply-s", type=float, default=DEFAULT_REPLY_S)
    parser.add_argument(
        "--window-draws",
        type=int,
        default=None,
        help="W for the sliding replay (default: the recommendation)",
    )
    args = parser.parse_args(argv)
    folder = characterise(
        load_manifest(args.manifest),
        args.out,
        device_id=args.device_id,
        firmware=args.firmware,
        device_mode=args.device_mode,
        tier=args.tier,
        session=args.session,
        version=args.version,
        feed_rate=args.feed_rate,
        reply_s=args.reply_s,
        window_draws=args.window_draws,
    )
    print(f"characterisation written to {folder}")
    print((folder / "report.md").read_text(encoding="utf-8"))
    return folder


if __name__ == "__main__":
    main()
