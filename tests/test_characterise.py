"""scripts/record_dump.py and scripts/characterise.py (spec 5.7, acceptance 12).

The scripts are NOT part of the server import graph; tests load them from
their file paths. A synthetic card is "recorded" through record_dump.record
with a fake reader and a fake clock, then characterised.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from qbert0g.fingerprint import load_fingerprint

_SCRIPTS = Path(__file__).parent.parent / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


record_dump = _load("record_dump")
characterise = _load("characterise")
fit_fingerprint = _load("fit_fingerprint")

T0 = datetime.datetime(2026, 12, 11, tzinfo=datetime.UTC)
SEGMENT = 65_536
SEGMENTS = 40
EVERY = 60.0


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds

    def utc(self) -> datetime.datetime:
        return T0 + datetime.timedelta(seconds=self.t)


def _reader(drift: float = 0.0, device: str = "dragonfly-0", seed: int = 3):
    """A fake card: uniform bytes, the mean raised by up to *drift* over the dump."""
    rng = np.random.default_rng(seed)
    count = 0

    def read(n: int) -> tuple[bytes, str, int]:
        nonlocal count
        x = rng.integers(0, 256, n, dtype=np.int16)
        if drift:
            shift = drift * count / (SEGMENTS - 1)
            whole, part = int(shift), shift - int(shift)
            x = np.minimum(255, x + whole + (rng.random(n) < part))
        count += 1
        return x.astype(np.uint8).tobytes(), device, 1_000 + count

    return read


def _record(tmp_path: Path, **reader_kwargs) -> Path:
    clock = FakeClock()
    out = tmp_path / "dumps" / "dragonfly-0.bin"
    out.parent.mkdir()
    record_dump.record(
        _reader(**reader_kwargs),
        out,
        segment_bytes=SEGMENT,
        every_s=EVERY,
        duration_s=EVERY * (SEGMENTS - 1),
        expect_device="dragonfly-0",
        clock=clock,
        sleep=clock.sleep,
        utc_now=clock.utc,
    )
    return record_dump.manifest_path(out)


class TestRecordDump:
    def test_manifest_lines(self, tmp_path):
        manifest = _record(tmp_path)
        lines = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == SEGMENTS
        data = (manifest.parent / "dragonfly-0.bin").read_bytes()
        assert len(data) == SEGMENTS * SEGMENT
        for i, line in enumerate(lines):
            assert set(line) >= {"utc", "offset", "length", "sha256", "file", "device_id"}
            assert line["offset"] == i * SEGMENT and line["length"] == SEGMENT
            segment = data[line["offset"] : line["offset"] + SEGMENT]
            assert line["sha256"] == hashlib.sha256(segment).hexdigest()
            stamp = datetime.datetime.fromisoformat(line["utc"])
            assert stamp == T0 + datetime.timedelta(seconds=i * EVERY)

    def test_refuses_another_card(self, tmp_path):
        with pytest.raises(RuntimeError, match="one card"):
            record_dump.record(
                _reader(device="dragonfly-1"),
                tmp_path / "d.bin",
                segment_bytes=16,
                every_s=0,
                duration_s=0,
                expect_device="dragonfly-0",
            )

    def test_never_overwrites(self, tmp_path):
        (tmp_path / "d.bin").write_bytes(b"old")
        with pytest.raises(FileExistsError):
            record_dump.record(_reader(), tmp_path / "d.bin", segment_bytes=16, every_s=0,
                               duration_s=0)
        assert (tmp_path / "d.bin").read_bytes() == b"old"

    def test_back_to_back_segments(self, tmp_path):
        lines = record_dump.record(
            _reader(), tmp_path / "d.bin", segment_bytes=32, every_s=0, duration_s=0,
            max_segments=5,
        )
        assert len(lines) == 1  # duration 0: one segment
        lines = record_dump.record(
            _reader(), tmp_path / "e.bin", segment_bytes=32, every_s=0, duration_s=1e9,
            max_segments=5,
        )
        assert len(lines) == 5

    def test_manifest_hash_is_checked(self, tmp_path):
        manifest = _record(tmp_path)
        bin_path = manifest.parent / "dragonfly-0.bin"
        data = bytearray(bin_path.read_bytes())
        data[10] ^= 0xFF
        bin_path.write_bytes(bytes(data))
        with pytest.raises(SystemExit, match="sha256 mismatch"):
            characterise.load_manifest(manifest)


#: Every item of R74 and R75, as keys of report.json and headings of report.md.
R74_R75_JSON = {
    "histogram",
    "ones_fraction",
    "byte_mean",
    "byte_std",
    "correlations",
    "min_entropy",
    "draw_statistic",
    "uniformity",
    "drift",
    "window",
    "stale",
    "identity",
}
R74_R75_HEADINGS = (
    "## Identity",
    "## Byte histogram, share of ones, byte mean and spread",
    "## Correlation between neighbouring bits and bytes",
    "## Min-entropy of a 16-byte block",
    "## Distribution of the draw's statistic",
    "## Uniformity of u under each instrument",
    "## Drift: Allan deviation of the draw mean",
    "## Recommended window",
    "## When a frozen baseline is stale",
)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("char")
    manifest = _record(tmp_path)
    folder = characterise.main(
        [
            "--manifest", str(manifest),
            "--out", str(tmp_path / "out"),
            "--firmware", "1.7",
            "--device-mode", "raw",
            "--feed-rate", "2",
        ]
    )
    return manifest, folder


class TestCharacterise:
    def test_folder_named_by_device_date_version(self, result):
        _, folder = result
        assert folder.name.startswith("dragonfly-0_")
        assert folder.name.endswith("_v1")
        assert {p.name for p in folder.iterdir()} == {
            "fingerprint.json", "report.json", "report.md",
        }

    def test_fingerprint_is_version_2_and_loads(self, result):
        manifest, folder = result
        fp, sha = load_fingerprint(str(folder / "fingerprint.json"))
        assert fp.serves_reference and fp.schema == 2
        assert fp.device_id == "dragonfly-0" and fp.firmware == "1.7"
        assert fp.device_mode == "raw"
        assert set(fp.byte_acf) == set(range(1, 17))
        assert abs(fp.byte_mean - 127.5) < 0.5
        assert 4800 in fp.draw_sd and 12800 in fp.draw_sd
        assert fp.draw_sd[4800].blocks == SEGMENTS * (SEGMENT // 4800)
        # A fair card: the measured scale is near the model's.
        model = fp.byte_std / (4800 * fp.byte_neff_factor) ** 0.5
        assert abs(fp.draw_sd[4800].sd / model - 1) < 0.15
        assert 0 < fp.block_min_entropy_bits <= 128
        lines = manifest.read_text(encoding="utf-8").splitlines()
        assert list(fp.source_dumps_sha256) == [json.loads(x)["sha256"] for x in lines]
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        assert report["identity"]["fingerprint_sha256"] == sha

    def test_report_holds_every_item_of_r74_and_r75(self, result):
        _, folder = result
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        assert set(report) >= R74_R75_JSON
        assert len(report["histogram"]) == 256
        assert sum(report["histogram"]) == SEGMENTS * SEGMENT
        assert set(report["correlations"]) == {
            "bit_acf", "neff_factor", "byte_acf", "byte_neff_factor",
        }
        me = report["min_entropy"]
        assert me["block_bits"] == min(me["mcv"]["bits_per_block"],
                                       me["markov"]["bits_per_block"])
        assert "upper bound" in me["note"].lower()
        assert set(report["draw_statistic"]) == {"4800", "12800"}
        assert set(report["uniformity"]) == {"aes128", "raw_frozen", "raw_sliding"}
        for u in report["uniformity"].values():
            assert u["draws"] > 0 and u["ks"] is not None and u["dkw_margin"] > 0
        taus = [row["tau_s"] for row in report["drift"]["allan"]]
        assert taus[0] == 60 and taus[-1] == 86_400
        measured = [row for row in report["drift"]["allan"] if "adev" in row]
        assert measured and all(row["white_adev"] > 0 for row in measured)
        assert {"tau_s", "window_draws", "window_max_age_s", "warnings"} <= set(report["window"])
        assert {"stale_after_s", "threshold_se", "advice"} <= set(report["stale"])
        ident = report["identity"]
        assert ident["firmware"] == "1.7" and ident["device_mode"] == "raw"
        assert len(ident["dumps_sha256"]) == SEGMENTS
        assert ident["tool_version"] == characterise.TOOL_VERSION
        assert ident["commit"]
        text = (folder / "report.md").read_text(encoding="utf-8")
        for heading in R74_R75_HEADINGS:
            assert heading in text, heading
        assert characterise.REFERENCE_CHOICE in text

    def test_fair_card_u_is_uniform_under_each_instrument(self, result):
        _, folder = result
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        for name in ("aes128", "raw_frozen"):
            u = report["uniformity"][name]
            assert u["ks"] < 2 * u["dkw_margin"], name

    def test_sliding_replay_uses_the_server_tracker(self, result):
        _, folder = result
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        sliding = report["uniformity"]["raw_sliding"]
        # W from the recommendation at 2 reads per second (or the default without one).
        tau = report["window"]["tau_s"]
        assert sliding["window_draws"] == (round(tau * 2) if tau else 4096)
        assert sliding["draws"] > 0
        assert sliding["full_window_draws"] <= sliding["draws"]

    def test_drift_is_seen_and_makes_frozen_stale(self, tmp_path):
        manifest = _record(tmp_path, drift=3.0)
        folder = characterise.characterise(
            characterise.load_manifest(manifest), tmp_path / "out", firmware="x"
        )
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        assert report["stale"]["reached"] is True
        assert report["stale"]["stale_after_s"] <= 1_920
        assert report["byte_mean"] > 127.5

    def test_fit_fingerprint_forwards_a_manifest(self, tmp_path):
        manifest = _record(tmp_path)
        fit_fingerprint.main(["--manifest", str(manifest), "--out", str(tmp_path / "o")])
        (folder,) = (tmp_path / "o").iterdir()
        fp, _ = load_fingerprint(str(folder / "fingerprint.json"))
        assert fp.schema == 2


class TestWindowRules:
    @staticmethod
    def _rows(white_until: float) -> list[dict]:
        rows = []
        for tau in characterise.ALLAN_TAUS_S[:8]:
            rows.append(
                {"tau_s": tau, "pairs": 10, "adev": 1.0, "white_adev": 1.0,
                 "follows_white": tau <= white_until, "drift_se": 0.0}
            )
        return rows

    def test_longest_white_tau_sets_w_and_max_age(self):
        w = characterise.recommend_window(self._rows(3840), feed_rate=2.0, reply_s=60)
        assert w["tau_s"] == 3840 and w["window_max_age_s"] == 3840
        assert w["window_draws"] == 7680
        assert w["sessions_per_window"] == pytest.approx(3840 / 1800)
        assert not any("shorter than one" in x for x in w["warnings"])

    def test_window_shorter_than_a_session_is_warned(self):
        w = characterise.recommend_window(self._rows(960), feed_rate=1.0, reply_s=60)
        assert w["tau_s"] == 960
        assert any("shorter than one 1800-second session" in x for x in w["warnings"])

    def test_no_white_tau_recommends_nothing(self):
        w = characterise.recommend_window(self._rows(0), feed_rate=1.0, reply_s=60)
        assert w["tau_s"] is None and w["window_draws"] is None and w["warnings"]

    def test_stale_threshold(self):
        rows = self._rows(1e9)
        rows[3]["drift_se"] = 0.02
        assert characterise.staleness(rows)["stale_after_s"] == rows[3]["tau_s"]
        rows[3]["drift_se"] = 0.01
        stale = characterise.staleness(rows)
        assert stale["reached"] is False and stale["stale_after_s"] is None


#: contract-vectors.json, messages.reference_choice (R38): pinned, never edited.
R38 = (
    "A frozen baseline sees a sustained push, and it also reads the card's drift as a push. "
    "A sliding baseline removes drift, and with it any push that lasts longer than the window."
)


def test_r38_sentences_are_verbatim():
    assert characterise.REFERENCE_CHOICE == R38
    doc = (Path(__file__).parent.parent / "docs" / "INSTRUMENT.md").read_text(encoding="utf-8")
    assert R38 in doc
    for heading in (
        "## 1. What a draw is, and the statistic",
        "## 2. The two paths",
        "## 3. The three references",
        "## 4. What each reference can and cannot see",
        "## 5. The window",
        "## 6. Characterising a card, and when to do it again",
        "## 7. The controls",
        "## 8. What is recorded, and how to recompute `u`",
        "## 9. The instrument's positive control",
    ):
        assert heading in doc, heading


def test_example_configs_name_the_draw_cap():
    root = Path(__file__).parent.parent
    for path in (root / "config.yaml.example",
                 root / "deployments" / "qr-server" / "qbert0g.config.yaml.example"):
        text = path.read_text(encoding="utf-8")
        words = " ".join(text.replace("#", " ").split())
        assert "81,920 raw bytes of a research draw" in words, path
        assert "reference:" in text and "pools:" in text, path
