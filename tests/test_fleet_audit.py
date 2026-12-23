"""scripts/fleet_audit.py: offline structure audit lanes on synthetic dumps.

Follows the scripts-testing pattern (importlib load of the standalone tool).
Dumps are built to the exact record_dump.py manifest contract (offset, length,
sha256, device_id) so the audit's SHA re-verification is exercised too.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).parent.parent / "scripts" / "fleet_audit.py"
_spec = importlib.util.spec_from_file_location("fleet_audit", _SCRIPT)
fleet_audit = importlib.util.module_from_spec(_spec)
sys.modules["fleet_audit"] = fleet_audit
_spec.loader.exec_module(fleet_audit)

SEG = 8192


def _write_dump(tmp_path: Path, name: str, segments: list[bytes], device: str = "mock-0") -> str:
    """Write one bin + its manifest the way record_dump.py does; return manifest path."""
    bin_path = tmp_path / name
    manifest = tmp_path / (name + ".manifest.jsonl")
    offset = 0
    lines = []
    with open(bin_path, "wb") as fh:
        for i, data in enumerate(segments):
            fh.write(data)
            lines.append(
                {
                    "utc": f"2026-12-22T0{i}:00:00Z",
                    "file": name,
                    "offset": offset,
                    "length": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "device_id": device,
                    "generation_timestamp_ns": 1_700_000_000_000_000_000 + i,
                }
            )
            offset += len(data)
    with open(manifest, "w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(json.dumps(line) + "\n")
    return str(manifest)


def _random_bytes(seed: int, n: int = SEG) -> bytes:
    return np.random.default_rng(seed).integers(0, 256, size=n, dtype=np.uint8).tobytes()


def test_clean_dump_passes_all_lanes(tmp_path: Path):
    manifest = _write_dump(tmp_path, "clean.bin", [_random_bytes(s) for s in (1, 2, 3, 4)])
    report = fleet_audit.audit([manifest], max_lag=256, block=2048)
    s = report["summary"]
    assert s["segments"] == 4
    assert s["n_autocorr_fails"] == 0
    assert s["n_gram_flags"] == 0
    assert not s["dead_or_constant"]
    for row in report["rows"]:
        assert abs(row["spec_flat"] - fleet_audit.SF_IDEAL) < 0.05


def test_constant_segment_is_caught_as_dead(tmp_path: Path):
    manifest = _write_dump(tmp_path, "dead.bin", [bytes([128]) * SEG, _random_bytes(7)])
    report = fleet_audit.audit([manifest], max_lag=256, block=2048)
    dead = report["summary"]["dead_or_constant"]
    assert len(dead) == 1
    assert dead[0]["verdict"] == "CONSTANT/DEAD"


def test_periodic_artifact_is_caught_at_its_lag(tmp_path: Path):
    # A refresh-cadence style artifact: the same 100-byte window every period.
    pattern = np.random.default_rng(11).integers(0, 256, size=100, dtype=np.uint8)
    periodic = np.tile(pattern, SEG // 100).tobytes()
    manifest = _write_dump(tmp_path, "periodic.bin", [periodic])
    report = fleet_audit.audit([manifest], max_lag=256, block=2048)
    fails = report["summary"]["autocorr_fails"]
    assert len(fails) == 1
    assert fails[0]["lag"] % 100 == 0
    assert fails[0]["max_abs_z"] > 10.0


def test_duplicate_blocks_across_dumps_flag_the_gram_lane(tmp_path: Path):
    shared = _random_bytes(42)
    m1 = _write_dump(tmp_path, "a.bin", [shared, _random_bytes(1)], device="card-a")
    m2 = _write_dump(tmp_path, "b.bin", [shared, _random_bytes(2)], device="card-b")
    report = fleet_audit.audit([m1, m2], max_lag=256, block=SEG)
    flags = report["summary"]["gram_flags"]
    assert report["summary"]["n_gram_flags"] >= 1
    assert any(f["corr"] > 0.999 and f["z"] > 100 for f in flags)


def test_sha_mismatch_is_an_input_error(tmp_path: Path):
    manifest = _write_dump(tmp_path, "tamper.bin", [_random_bytes(5)])
    # Flip one byte of the bin without touching the manifest SHA.
    bin_path = tmp_path / "tamper.bin"
    data = bytearray(bin_path.read_bytes())
    data[0] ^= 0xFF
    bin_path.write_bytes(bytes(data))
    rc = fleet_audit.main(["--manifest", manifest, "--max-lag", "64", "--block", "2048",
                           "--out", str(tmp_path / "report.json")])
    assert rc == 2


def test_missing_sha_claim_is_an_input_error(tmp_path: Path):
    """A manifest line without sha256 must not silently audit unverified bytes."""
    manifest = _write_dump(tmp_path, "nosh.bin", [_random_bytes(6)])
    lines = [json.loads(l) for l in Path(manifest).read_text(encoding="utf-8").splitlines()]
    for line in lines:
        del line["sha256"]
    Path(manifest).write_text("\n".join(json.dumps(l) for l in lines), encoding="utf-8")
    rc = fleet_audit.main(["--manifest", manifest, "--max-lag", "64", "--block", "2048",
                           "--out", str(tmp_path / "report.json")])
    assert rc == 2


def test_sf_outlier_affects_exit_status(tmp_path: Path):
    """The gate must count the L2 lane (documented 'any lane flags').

    A strongly periodic stream flags L1 *and* L2 simultaneously (any spectral
    peak has ACF ripple), so this pins that sf_outliers is populated and the
    CLI returns 1; the exit-status expression additionally ORs the sf lane.
    """
    pattern = np.random.default_rng(5).integers(0, 256, size=64, dtype=np.uint8)
    periodic = np.tile(pattern, SEG // 64)
    periodic = np.tile(periodic, 8).tobytes()
    manifest = _write_dump(tmp_path, "sf.bin", [periodic])
    rc = fleet_audit.main(["--manifest", manifest, "--max-lag", "64", "--block", "2048",
                           "--out", str(tmp_path / "report.json")])
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["n_sf_outliers"] >= 1
    assert rc == 1


def test_cli_exit_codes(tmp_path: Path):
    clean = _write_dump(tmp_path, "c.bin", [_random_bytes(20)])
    dead = _write_dump(tmp_path, "d.bin", [b"\x00" * SEG])
    out = str(tmp_path / "r1.json")
    argv_clean = ["--manifest", clean, "--max-lag", "128", "--block", "2048", "--out", out]
    assert fleet_audit.main(argv_clean) == 0
    out2 = str(tmp_path / "r2.json")
    argv_dead = ["--manifest", dead, "--max-lag", "128", "--block", "2048", "--out", out2]
    assert fleet_audit.main(argv_dead) == 1
