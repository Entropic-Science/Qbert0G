"""scripts/instrument_check.py: the instrument's positive control (R76, acceptance 10)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parent.parent / "scripts" / "instrument_check.py"
_spec = importlib.util.spec_from_file_location("instrument_check", _SCRIPT)
instrument_check = importlib.util.module_from_spec(_spec)
sys.modules["instrument_check"] = instrument_check
_spec.loader.exec_module(instrument_check)

W = 64
BEND = 0.5


def _run(length: int, after: int = W, bend: float = BEND) -> dict:
    draws = instrument_check.synthetic_draws(W + length + after, seed=11)
    return instrument_check.check(
        draws, instrument_check.ideal_fingerprint(), bend=bend, length=length, window=W
    )


def test_bend_draw_is_exact_and_in_range():
    data = bytes([0, 255, 128, 3]) * 100
    for delta in (1, 57, 400, -400, -3):
        bent = instrument_check.bend_draw(data, delta)
        assert sum(bent) - sum(data) == delta
    with pytest.raises(ValueError):
        instrument_check.bend_draw(b"\xff" * 4, 1)


def test_frozen_recovers_the_bend():
    result = _run(16)
    assert result["passed"]
    assert result["frozen_mean_shift"] == pytest.approx(BEND, abs=1e-3)
    bent = [r for r in result["rows"] if r["bent"]]
    assert all(r["frozen_observed"] == pytest.approx(BEND, abs=1e-3) for r in bent)
    unbent = [r for r in result["rows"] if not r["bent"]]
    assert all(abs(r["frozen_observed"]) < 1e-9 for r in unbent)


def test_sliding_recovers_a_bend_shorter_than_the_window():
    length = 16
    result = _run(length)
    assert result["passed"] and not result["longer_than_window"]
    rows = result["rows"]
    factor = math.sqrt(1 + 1 / W)
    # The spec's prediction bend * (1 - min(k, W) / W), with the window's own se.
    for k in (0, 1, length // 2, length - 1):
        assert rows[k]["sliding_observed"] == pytest.approx(BEND * (1 - k / W) / factor, abs=1e-3)
    # Almost whole: at least 1 - L/W of the bend.
    assert rows[length - 1]["sliding_observed"] > BEND * (1 - length / W) * 0.99
    # After the bend, the window still holds it: a small negative shift.
    assert rows[length]["sliding_observed"] == pytest.approx(
        -BEND * length / W / factor, abs=1e-3
    )
    # Once the bent draws have left the window, no shift remains.
    assert abs(rows[length + W]["sliding_observed"]) < 1e-9 if len(rows) > length + W else True


def test_sliding_fades_a_bend_longer_than_the_window():
    length = 3 * W
    result = _run(length)
    assert result["passed"] and result["longer_than_window"]
    rows = result["rows"]
    factor = math.sqrt(1 + 1 / W)
    for k in (0, W // 4, W // 2, W - 1):
        assert rows[k]["sliding_observed"] == pytest.approx(BEND * (1 - k / W) / factor, abs=1e-3)
    for k in (W, W + 1, 2 * W, length - 1):
        assert abs(rows[k]["sliding_observed"]) < 1e-3  # faded to zero
    # Frozen still sees the whole bend however long it lasts.
    assert rows[length - 1]["frozen_observed"] == pytest.approx(BEND, abs=1e-3)


def test_negative_bend():
    assert _run(16, bend=-0.75)["passed"]


def test_a_wrong_instrument_fails(monkeypatch):
    monkeypatch.setattr(instrument_check, "predict_sliding", lambda bends, k, window: bends[k])
    result = _run(16)
    assert not result["passed"]
    assert result["worst_error"]["sliding"] > result["tolerance"]


def test_bend_must_start_on_a_full_window():
    draws = instrument_check.synthetic_draws(W + 8, n=480)
    with pytest.raises(ValueError, match="window is full"):
        instrument_check.check(
            draws, instrument_check.ideal_fingerprint(), bend=BEND, length=4, window=W, start=2
        )


def test_cli_on_a_synthetic_stream(tmp_path, capsys):
    out = tmp_path / "check.json"
    result = instrument_check.main(
        ["--synthetic", "--window", "32", "--length", "8", "--draw-bytes", "960",
         "--out", str(out)]
    )
    assert result["passed"] and out.exists()
    assert "PASSED" in capsys.readouterr().out


def test_cli_on_a_recorded_stream(tmp_path):
    """A recorded manifest (record_dump) with its characterised fingerprint."""
    import test_characterise as tc

    manifest = tc._record(tmp_path)
    folder = tc.characterise.characterise(
        tc.characterise.load_manifest(manifest), tmp_path / "out"
    )
    result = instrument_check.main(
        ["--manifest", str(manifest), "--fingerprint", str(folder / "fingerprint.json"),
         "--window", "64", "--length", "32", "--bend", "1.0"]
    )
    assert result["passed"]
    # The card's own measured scale serves sd(n): the bend is in its standard errors.
    assert result["bend_achieved_se"] == pytest.approx(1.0, abs=1e-3)
