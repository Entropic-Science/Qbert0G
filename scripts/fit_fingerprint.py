#!/usr/bin/env python
"""Fit a per-source fingerprint: a thin entry point to ``characterise.py``.

NOT part of the server import graph. ``scripts/characterise.py`` is the
characterisation tool (spec 5.7): from a dump manifest it writes the
version 2 fingerprint a referenced raw draw needs, and the report. This
script keeps the old instructions working:

- ``fit_fingerprint.py --manifest M --out DIR ...`` runs ``characterise.py``
  (every other option is passed through);
- ``fit_fingerprint.py --device-id ID --out FILE dump1.bin [...]`` writes a
  version 1 fingerprint from plain dumps, as before (PurityService draws):
  ``ones_fraction``, ``byte_mean`` / ``byte_std``, ``bit_acf`` at lags
  {1, 2, 3, 4, 8}, ``neff_factor = 1 / (1 + 2 * sum(rho_k))`` and the
  provenance metadata. The arithmetic is ``characterise.fit_v1``.

ACF is never computed across dump boundaries. Prints a side-by-side
dump-vs-stored comparison so a human can eyeball the fit before signing
it off.

Usage:
    python scripts/fit_fingerprint.py --device-id dragonfly-0 \\
        --out fingerprints/dragonfly-0_v1.json dump1.bin [dump2.bin ...]
    python scripts/fit_fingerprint.py --manifest dumps/dragonfly-0.manifest.jsonl \\
        --out characterisation/ --firmware 1.7
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "characterise", Path(__file__).resolve().parent / "characterise.py"
)
characterise = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("characterise", characterise)
_spec.loader.exec_module(characterise)

ACF_LAGS = characterise.ACF_LAGS
QF_TIERS = ("99+", "98+", "95+", "90+", "unrated")
fit = characterise.fit_v1


def print_comparison(dump_stats: dict, stored: dict) -> None:
    """Side-by-side dump-vs-stored summary for human sign-off."""
    stored_acf = {int(k): v for k, v in stored["bit_acf"].items()}
    print(f"{'fingerprint':<24}{'dumps':>16}{'stored':>16}")
    print("-" * 56)
    print(
        f"{'ones fraction':<24}"
        f"{dump_stats['ones_fraction']:>16.8f}{stored['ones_fraction']:>16.8f}"
    )
    print(f"{'byte mean':<24}{dump_stats['byte_mean']:>16.4f}{stored['byte_mean']:>16.4f}")
    print(f"{'byte std':<24}{dump_stats['byte_std']:>16.4f}{stored['byte_std']:>16.4f}")
    for lag in ACF_LAGS:
        print(
            f"{f'bit ACF lag {lag}':<24}"
            f"{dump_stats['bit_acf'][lag]:>16.8f}{stored_acf[lag]:>16.8f}"
        )
    print(f"{'neff factor':<24}{dump_stats['neff_factor']:>16.8f}{stored['neff_factor']:>16.8f}")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--manifest" in argv:
        characterise.main(argv)
        return
    parser = argparse.ArgumentParser(
        description="Fit a version 1 fingerprint JSON from raw QRNG dumps "
        "(use --manifest for the version 2 characterisation)."
    )
    parser.add_argument("dumps", nargs="+", help="Raw .bin dump file(s)")
    parser.add_argument("--out", required=True, help="Output fingerprint JSON path")
    parser.add_argument("--device-id", required=True, help="Source device id (meta)")
    parser.add_argument("--firmware", default="", help="Device firmware version (meta)")
    parser.add_argument("--session", default="", help="Measurement session id (meta)")
    parser.add_argument(
        "--tier",
        default="unrated",
        choices=QF_TIERS,
        help="Quantum-fraction tier from a characterization (default: unrated)",
    )
    args = parser.parse_args(argv)

    dumps = [Path(p).read_bytes() for p in args.dumps]
    total = sum(len(d) for d in dumps)
    print(f"Fitting on {len(dumps)} dump(s), {total} bytes total.")

    stats = fit(dumps)
    fingerprint = {
        "device_id": args.device_id,
        "firmware": args.firmware,
        "ones_fraction": stats["ones_fraction"],
        "byte_mean": stats["byte_mean"],
        "byte_std": stats["byte_std"],
        "bit_acf": {str(lag): rho for lag, rho in stats["bit_acf"].items()},
        "neff_factor": stats["neff_factor"],
        "quantum_fraction_tier": args.tier,
        "source_dumps_sha256": [hashlib.sha256(d).hexdigest() for d in dumps],
        "fitted_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "session_ref": args.session,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    print(f"Fingerprint written to {out_path}\n")
    stored = json.loads(out_path.read_text(encoding="utf-8"))
    print_comparison(stats, stored)


if __name__ == "__main__":
    main()
