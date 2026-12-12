"""CLI: `sources list` and `profiles pull` + the provenance-replay proof.

Sync tests on purpose — these subcommands call ``asyncio.run`` internally,
so they must not execute inside an already-running event loop.

The acceptance slice is deliberately DISTRIBUTION-AGNOSTIC: no entropy or
uniformity threshold is ever a pass criterion on served output (matched,
fitted PRNG controls are legitimately non-uniform). The pipeline proof is
byte-identity: regenerate the served block offline from NOTHING but its
provenance record (keying facts + the normative xnor).
"""

import hashlib
import json
import math
from pathlib import Path

import pytest
import yaml
from conftest import SEED_A, SEED_B

from qbert0g.cli import main, render_watch_sample
from qbert0g.controls import regenerate
from qbert0g.profiles import xnor
from qbert0g.purity import EntropyLabel


def _write_config(tmp_path: Path) -> Path:
    data = {
        "server": {"listen": "127.0.0.1:0"},
        "database": {"path": str(tmp_path / "cli.db")},
        "devices": [{"id": "mock-0", "type": "mock"}, {"id": "mock-1", "type": "mock"}],
        "controls": [
            {"id": "prng-a", "type": "prng_uniform", "seed": SEED_A},
            {"id": "prng-b", "type": "prng_uniform", "seed": SEED_B},
        ],
        "profiles": [
            {"id": "pp-match", "transform": "xnor", "inputs": ["prng-a", "prng-b"]},
            {"id": "raw-mock", "transform": "identity", "inputs": ["mock-0"]},
        ],
        "pools": [{"id": "cards", "devices": ["mock-0", "mock-1"]}],
        "provenance": {"path": str(tmp_path / "provenance.jsonl")},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


#: A neff-consistent synthetic fingerprint matching the mock device.
_FP_JSON = {
    "device_id": "mock",
    "firmware": "none",
    "ones_fraction": 0.5,
    "byte_mean": 127.5,
    "byte_std": 73.9,
    "bit_acf": {"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "8": 0.0},
    "neff_factor": 1.0,
    "quantum_fraction_tier": "unrated",
    "source_dumps_sha256": ["ab" * 32],
    "fitted_utc": "2026-07-04T00:00:00+00:00",
    "session_ref": "synthetic-test-fixture",
}


def _write_fingerprint(tmp_path: Path, device_id: str) -> Path:
    path = tmp_path / f"fp-{device_id}.json"
    path.write_text(json.dumps(dict(_FP_JSON, device_id=device_id)), encoding="utf-8")
    return path


def _write_draw_config(tmp_path: Path) -> tuple[Path, Path]:
    """A QPI-enabled config: fingerprinted drawable mock-0, coherence pair."""
    fp_path = _write_fingerprint(tmp_path, "mock-0")
    data = {
        "server": {"listen": "127.0.0.1:0"},
        "database": {"path": str(tmp_path / "cli.db")},
        "devices": [
            {"id": "mock-0", "type": "mock", "fingerprint": str(fp_path)},
            {"id": "mock-1", "type": "mock"},
        ],
        "controls": [{"id": "prng-a", "type": "prng_uniform", "seed": SEED_A}],
        "integration": {
            "block_bytes": 4096,
            "sources": ["mock-0"],
            "secondaries": ["cusum"],
        },
        "coherence": {"enabled": True, "pair": ["mock-0", "mock-1"]},
        "provenance": {"path": str(tmp_path / "provenance.jsonl")},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path, fp_path


class TestSourcesList:
    def test_lists_all_kinds_with_availability(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        main(["sources", "--config", str(config), "list", "--probe"])
        out = capsys.readouterr().out
        assert "mock-0" in out and "mock" in out
        assert "prng-a" in out and "prng" in out
        assert "pp-match" in out and "xnor" in out and "prng-a,prng-b" in out
        assert "ready" in out and "online" in out
        assert "cards" in out and "pool" in out and "mock-0,mock-1" in out

    def test_without_probe_no_device_is_opened(self, tmp_path, capsys, monkeypatch):
        """Beside a running daemon the command must not touch a device node.

        A card allows one reader (the open fails with "Device or resource
        busy") and its error bits clear when read, so the listing comes
        from the config alone.
        """
        from qbert0g.devices import DeviceManager

        async def opened(self):
            raise AssertionError("sources list opened the devices")

        monkeypatch.setattr(DeviceManager, "initialize", opened)
        config = _write_config(tmp_path)
        main(["sources", "--config", str(config), "list"])
        out = capsys.readouterr().out
        rows = {line.split()[0]: line for line in out.splitlines()[2:]}
        assert set(rows) == {"mock-0", "mock-1", "prng-a", "prng-b", "cards", "pp-match",
                             "raw-mock"}
        assert all("configured (not probed)" in line for line in rows.values())
        assert "mock-0,mock-1" in rows["cards"] and "pool" in rows["cards"]
        assert "xnor" in rows["pp-match"] and "prng-a,prng-b" in rows["pp-match"]
        assert "prng_uniform" in rows["prng-a"]


class TestProfilesPull:
    def test_pull_writes_file_and_cli_provenance(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        out_file = tmp_path / "raw.bin"
        main([
            "profiles", "--config", str(config), "pull",
            "--id", "raw-mock", "--bytes", "4096", "--out", str(out_file),
        ])
        assert out_file.stat().st_size == 4096
        record = json.loads(
            (tmp_path / "provenance.jsonl").read_text().splitlines()[-1]
        )
        assert record["protocol"] == "cli"
        assert record["source_id"] == "raw-mock"
        assert record["inputs"][0]["kind"] == "mock"

    def test_pp_match_pull_regenerates_from_provenance_alone(self, tmp_path):
        """Acceptance slice (spec §13, amended): ~1 MB through the full
        pipeline, regenerated byte-for-byte offline from the provenance
        record only. Deterministic, CI-friendly, no entropy threshold."""
        config = _write_config(tmp_path)
        out_file = tmp_path / "pp.bin"
        n = 1_000_000
        main([
            "profiles", "--config", str(config), "pull",
            "--id", "pp-match", "--bytes", str(n), "--out", str(out_file),
        ])
        served = out_file.read_bytes()
        assert len(served) == n

        # ── offline regeneration: ONLY the record + the normative xnor ──
        record = json.loads(
            (tmp_path / "provenance.jsonl").read_text().splitlines()[-1]
        )
        assert record["transform"] == "xnor"
        # `profiles pull` sends no draw context: each control input is keyed
        # by the nonce row (its own control seed + the request's nonce).
        assert [f["keying"] for f in record["inputs"]] == ["nonce", "nonce"]
        assert record["inputs"][0]["nonce"] == record["inputs"][1]["nonce"]
        streams = [regenerate(fact) for fact in record["inputs"]]
        assert streams[0] != streams[1]
        assert served == xnor(streams[0], streams[1])

    def test_control_pull_without_context_uses_the_nonce_row(self, tmp_path):
        config = _write_config(tmp_path)
        out_file = tmp_path / "ctl.bin"
        for _ in range(2):
            main([
                "profiles", "--config", str(config), "pull",
                "--id", "prng-a", "--bytes", "4800", "--out", str(out_file),
            ])
        lines = (tmp_path / "provenance.jsonl").read_text().splitlines()
        first, second = (json.loads(line)["inputs"][0] for line in lines[-2:])
        assert first["keying"] == second["keying"] == "nonce"
        assert first["control_seed"] == SEED_A and first["position"] == 0
        assert first["nonce"] != second["nonce"]  # a fresh nonce per request
        assert out_file.read_bytes() == regenerate(second)


class TestSourcesWatch:
    """`sources watch` — the bitstream sync viewer (spec §14 addendum)."""

    def test_golden_render_pair(self):
        # 0xFF agrees on all 8 bits; 0x0F vs 0xF0 disagrees on all 8.
        block, agree, total = render_watch_sample(
            ids=["dev-a", "dev-b"],
            chunks=[b"\xff\x0f", b"\xff\xf0"],
            capture_ns=[1_000, 3_000],
            render_ns=501_000,
            skew_ns=2_000,
        )
        assert block == (
            "dev-a  11111111 00001111  cap=1000ns  lat=500us\n"
            "agree  |||||||| ........  50.0% (running 50.0%)  dt=2us\n"
            "dev-b  11111111 11110000  cap=3000ns  lat=498us"
        )
        assert (agree, total) == (8, 16)

    def test_render_running_percentage_accumulates(self):
        block, _, _ = render_watch_sample(
            ids=["a", "b"],
            chunks=[b"\xff", b"\xff"],  # this row: 100% agreement
            capture_ns=[0, 0],
            render_ns=0,
            skew_ns=0,
            running_agree_bits=0,
            running_total_bits=8,  # prior row: 0% agreement
        )
        assert "100.0% (running 50.0%)" in block

    def test_golden_render_single_stream(self):
        block, agree, total = render_watch_sample(
            ids=["mock-0"],
            chunks=[b"\xb4"],
            capture_ns=[2_000],
            render_ns=12_000,
            skew_ns=None,
        )
        assert block == "mock-0  10110100  cap=2000ns  lat=10us"
        assert (agree, total) == (0, 0)  # no agreement accounting in single mode

    def test_watch_end_to_end_against_two_mocks(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        main([
            "sources", "--config", str(config), "watch",
            "--ids", "mock-0,mock-1", "--rows", "3", "--interval", "0",
            "--bytes-per-row", "4",
        ])
        lines = capsys.readouterr().out.splitlines()
        blocks = [line for line in lines if line.startswith("mock-")]
        agree_lines = [line for line in lines if line.startswith("agree")]
        assert len(blocks) == 6  # 3 rows x 2 streams
        assert len(agree_lines) == 3
        for line in agree_lines:
            assert "running" in line and "dt=" in line
        # 4 bytes per row -> 32 bit columns, grouped 8 per byte
        assert blocks[0].count(" ") >= 3 and "cap=" in blocks[0] and "lat=" in blocks[0]

    def test_watch_single_stream_mode(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        main([
            "sources", "--config", str(config), "watch",
            "--ids", "mock-0", "--rows", "2", "--interval", "0",
        ])
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 2
        assert all(line.startswith("mock-0") for line in lines)
        assert not any("agree" in line for line in lines)


class TestDrawsPull:
    """`draws pull` — QPI draws through the exact serving path (spec §3.8)."""

    def test_pull_writes_u_file_and_cli_provenance_with_draw_extras(self, tmp_path):
        config, fp_path = _write_draw_config(tmp_path)
        out_file = tmp_path / "u.txt"
        main([
            "draws", "--config", str(config), "pull",
            "--source", "mock-0", "--n", "5", "--out", str(out_file),
        ])
        lines = out_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 5
        for line in lines:
            u = float(line)
            assert 0.0 < u < 1.0  # clamped; never degenerate

        records = [
            json.loads(line)
            for line in (tmp_path / "provenance.jsonl").read_text().splitlines()
        ]
        draw_records = [r for r in records if r["protocol"] == "cli"]
        assert len(draw_records) == 5
        fp_sha256 = hashlib.sha256(fp_path.read_bytes()).hexdigest()
        for record in draw_records:
            assert record["source_id"] == "mock-0"
            assert record["served_bytes"] == 4096
            assert record["integrator"] == "bit_z"
            assert record["integrated_bytes"] == 4096
            assert math.isfinite(record["z"])
            assert set(record["secondaries"]) == {"cusum"}
            label = EntropyLabel.from_canonical(record["purity_label"])  # round-trips
            assert label.amplified and label.integration_n == 4096
            assert record["fingerprint_sha256"] == fp_sha256
            assert record["coherence"] is None  # no monitor in the CLI — never faked

    def test_block_bytes_override(self, tmp_path):
        config, _ = _write_draw_config(tmp_path)
        out_file = tmp_path / "u.txt"
        main([
            "draws", "--config", str(config), "pull",
            "--source", "mock-0", "--n", "1", "--bytes", "1024", "--out", str(out_file),
        ])
        record = json.loads(
            (tmp_path / "provenance.jsonl").read_text().splitlines()[-1]
        )
        assert record["integrated_bytes"] == 1024

    def test_non_drawable_source_is_refused(self, tmp_path, capsys):
        config, _ = _write_draw_config(tmp_path)
        with pytest.raises(SystemExit) as excinfo:
            main([
                "draws", "--config", str(config), "pull",
                "--source", "mock-1", "--n", "1", "--out", str(tmp_path / "u.txt"),
            ])
        assert excinfo.value.code == 2
        assert "not drawable" in capsys.readouterr().err


class TestCoherenceNull:
    """`coherence null` — the empirical PRNG-pair null (spec §3.8)."""

    def test_output_schema_and_summary(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        out_file = tmp_path / "null.json"
        main([
            "coherence", "--config", str(config), "null",
            "--evaluations", "50", "--ids", "prng-a,prng-b", "--out", str(out_file),
        ])
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["protocol"] == "coherence_null"
        assert data["config"] == {
            "block_bytes": 1024,
            "blocks_per_side": 32,
            "lag_scan_blocks": 4,
            "min_valid_blocks": 24,
            "refresh_s": 1.0,
        }
        assert [p["id"] for p in data["pair"]] == ["prng-a", "prng-b"]
        assert data["pair"][0]["seed"] == SEED_A
        assert data["pair"][0]["generator"] == "philox;key=seed;counter=[0,0,0,evaluation]"
        assert "stream_offset_bytes_start" not in data["pair"][0]
        assert data["evaluations_requested"] == 50
        assert data["evaluations_valid"] == 50
        assert data["evaluations_invalid"] == 0
        assert "0.999" in data["z_c"]["quantiles"]
        assert "0.999" in data["abs_z_c"]["quantiles"]
        # Independent PRNGs: max-over-lags inflates |z_c| above N(0,1),
        # but the null stays finite, positive, and loosely bounded.
        assert 0.0 < data["suggested_threshold"] < 10.0
        assert data["suggested_threshold"] == data["abs_z_c"]["quantiles"]["0.999"]
        assert "Suggested threshold" in capsys.readouterr().out

    def test_minutes_map_to_refresh_cadence(self, tmp_path):
        config = _write_config(tmp_path)
        out_file = tmp_path / "null.json"
        main([
            "coherence", "--config", str(config), "null",
            "--minutes", "0.1", "--ids", "prng-a,prng-b", "--out", str(out_file),
        ])
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["evaluations_requested"] == 6  # 0.1 * 60 / refresh_s(1.0)

    def test_markov_pair_is_refused(self, tmp_path, capsys):
        data = yaml.safe_load(_write_config(tmp_path).read_text(encoding="utf-8"))
        data["controls"].append(
            {"id": "markov-a", "type": "prng_markov", "seed": SEED_B,
             "model": str(tmp_path / "missing.npz")}
        )
        config = tmp_path / "config-markov.yaml"
        config.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(SystemExit) as excinfo:
            main([
                "coherence", "--config", str(config), "null",
                "--evaluations", "1", "--ids", "markov-a,prng-b",
                "--out", str(tmp_path / "null.json"),
            ])
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "prng_uniform" in err

    def test_non_control_id_is_refused(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        with pytest.raises(SystemExit) as excinfo:
            main([
                "coherence", "--config", str(config), "null",
                "--evaluations", "1", "--ids", "mock-0,prng-b",
                "--out", str(tmp_path / "null.json"),
            ])
        assert excinfo.value.code == 2
        assert "not a configured control" in capsys.readouterr().err


class TestSourcesDescribe:
    """`sources describe` — config-only QPI facts per source (spec §3.8)."""

    def test_golden_output_drawable_device(self, tmp_path, capsys):
        config, fp_path = _write_draw_config(tmp_path)
        main(["sources", "--config", str(config), "describe", "mock-0"])
        fp_sha256 = hashlib.sha256(fp_path.read_bytes()).hexdigest()
        assert capsys.readouterr().out == (
            "id:                  mock-0\n"
            "kind:                device (mock)\n"
            "purity_label:        true_random/intact/raw/qf:unrated\n"
            f"fingerprint:         {fp_path}\n"
            f"fingerprint_sha256:  {fp_sha256}\n"
            "integrator:          bit_z (block 4096 bytes)\n"
            "drawable:            yes (in integration.sources)\n"
            "coherence_pair:      yes (mock-0,mock-1)\n"
        )

    def test_control_without_fingerprint(self, tmp_path, capsys):
        config, _ = _write_draw_config(tmp_path)
        main(["sources", "--config", str(config), "describe", "prng-a"])
        out = capsys.readouterr().out
        assert "kind:                control (prng_uniform) -- PRNG, NOT quantum\n" in out
        assert "purity_label:        pseudo/intact/raw/qf:unrated\n" in out
        assert "fingerprint:         none\n" in out
        assert "fingerprint_sha256:  none\n" in out
        assert "drawable:            no (not in integration.sources)\n" in out
        assert "coherence_pair:      no\n" in out

    def test_profile_combines_input_labels(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        main(["sources", "--config", str(config), "describe", "pp-match"])
        out = capsys.readouterr().out
        assert "kind:                profile (xnor over prng-a,prng-b)\n" in out
        assert "purity_label:        pseudo/intact/raw/qf:unrated\n" in out

    def test_unknown_id_is_refused(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        with pytest.raises(SystemExit) as excinfo:
            main(["sources", "--config", str(config), "describe", "nope"])
        assert excinfo.value.code == 2
        assert "not a configured" in capsys.readouterr().err

    def test_a_pool_is_refused_with_its_cards(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        with pytest.raises(SystemExit) as excinfo:
            main(["sources", "--config", str(config), "describe", "cards"])
        assert excinfo.value.code == 2
        assert "pool of cards (mock-0, mock-1)" in capsys.readouterr().err


class TestKeysBindToAPool:
    def test_create_and_update_with_a_pool_id(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        main(["keys", "--config", str(config), "create", "--name", "engine", "--device", "mock-0"])
        out = capsys.readouterr().out
        key_id = next(
            line.split(":", 1)[1].strip() for line in out.splitlines() if "ID:" in line
        )
        main(["keys", "--config", str(config), "update", "--id", key_id, "--device", "cards"])
        out = capsys.readouterr().out
        assert "Device:             cards" in out
        main(["keys", "--config", str(config), "list"])
        assert "cards" in capsys.readouterr().out
