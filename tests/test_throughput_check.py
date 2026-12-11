"""scripts/throughput_check.py with doubles of a fast and a slow source (acceptance 13)."""

from __future__ import annotations

import datetime
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parent.parent / "scripts" / "throughput_check.py"
_spec = importlib.util.spec_from_file_location("throughput_check", _SCRIPT)
tc = importlib.util.module_from_spec(_spec)
sys.modules["throughput_check"] = tc
_spec.loader.exec_module(tc)

Generation = tc.Generation
PER_REPLY = 50.0  # tokens per second of one reply when nothing limits it


def control(concurrency: int, draw_bytes: int) -> Generation:
    """The uniform PRNG control: never a bottleneck."""
    return Generation(tokens=int(PER_REPLY * concurrency * 10), seconds=10.0)


def fast_cards(concurrency: int, draw_bytes: int) -> Generation:
    return Generation(tokens=int(PER_REPLY * concurrency * 10 * 0.99), seconds=10.0)


def slow_cards(concurrency: int, draw_bytes: int) -> Generation:
    """Cards that deliver at most 4 x 4,800 bytes per token-time: a ceiling of draws."""
    budget = 4 * 4_800 / draw_bytes  # replies the cards can feed at full speed
    rate = PER_REPLY * min(concurrency, budget)
    return Generation(tokens=int(rate * 10), seconds=10.0)


CONCURRENCIES = [1, 2, 3, 4, 5, 6, 8]


def test_fast_source_passes_every_concurrency():
    result = tc.compare_concurrency(fast_cards, control, CONCURRENCIES)
    assert all(row["passed"] for row in result["rows"])
    assert result["highest_passing_concurrency"] == 8


def test_slow_source_fails_above_its_ceiling():
    result = tc.compare_concurrency(slow_cards, control, CONCURRENCIES)
    passed = {row["concurrency"]: row["passed"] for row in result["rows"]}
    assert passed[1] and passed[4]
    assert not passed[5] and not passed[8]
    assert result["highest_passing_concurrency"] == 4


def test_margin_is_applied():
    def cards(c, n):
        return Generation(tokens=int(PER_REPLY * c * 10 * 0.96), seconds=10.0)

    assert tc.compare_concurrency(cards, control, [1])["highest_passing_concurrency"] == 1
    tight = tc.compare_concurrency(cards, control, [1], margin=0.03)
    assert tight["highest_passing_concurrency"] is None


def test_highest_passing_needs_an_unbroken_run():
    def flaky(c, n):
        factor = 0.5 if c == 2 else 1.0
        return Generation(tokens=int(PER_REPLY * c * 10 * factor), seconds=10.0)

    result = tc.compare_concurrency(flaky, control, [1, 2, 3])
    assert result["highest_passing_concurrency"] == 1


def test_largest_passing_draw_is_named():
    sizes = [1_200, 2_400, 4_800, 6_000, 9_600, 19_200]
    slow = tc.largest_passing_draw(slow_cards, control, 4, sizes)
    assert slow["largest_passing_draw"] == 4_800
    assert [r["passed"] for r in slow["rows"]] == [True, True, True, False, False, False]
    fast = tc.largest_passing_draw(fast_cards, control, 4, sizes)
    assert fast["largest_passing_draw"] == 19_200
    none = tc.largest_passing_draw(slow_cards, control, 64, sizes)
    assert none["largest_passing_draw"] is None


def test_draw_size_grid_is_whole_blocks():
    grid = tc.draw_size_grid(1_200, 19_200)
    assert grid[0] == 1_200 and grid[-1] == 19_200
    assert all(n % 6 == 0 for n in grid)  # 6 bytes served per block at 80 bits discarded
    assert grid == sorted(set(grid))
    assert tc.raw_bytes(4_800) == 12_800


def test_measure_reads():
    figures = tc.measure_reads(lambda i: 4_800, 20, concurrency=2)
    assert figures["reads"] == 20 and figures["bytes"] == 96_000
    assert figures["bytes_per_s"] > 0
    lat = figures["latency_s"]
    assert lat["median"] <= lat["p95"] <= lat["p99"]


def test_daemon_figures_per_card_and_pool():
    calls = []

    def read(n, device="", conditioned=False, reply_id=""):
        calls.append((device, conditioned, bool(reply_id)))
        return n

    figures = tc.daemon_figures(read, ["dragonfly-0", "dragonfly-1"], count=3, draw_bytes=4_800)
    assert set(figures) == {"dragonfly-0", "dragonfly-1", "pool"}
    for entry in figures.values():
        assert set(entry) == {"raw", "conditioned"}
    assert ("dragonfly-0", True, False) in calls
    assert ("", False, True) in calls  # pool reads: no pin, a new reply each


def test_other_traffic_note():
    assert tc.other_traffic_note(0.0, [1.0, 2.0], 4) == ""
    assert "before" in tc.other_traffic_note(3.0, [], 4)
    assert "while the check ran" in tc.other_traffic_note(0.0, [9.0], 4)
    assert "not readable" in tc.other_traffic_note(None, [], 4)


def test_record_is_written(tmp_path):
    now = datetime.datetime(2026, 12, 11, 12, 30, tzinfo=datetime.UTC)
    record = tc.build_record(
        concurrency=tc.compare_concurrency(slow_cards, control, CONCURRENCIES),
        draw_sizes=tc.largest_passing_draw(slow_cards, control, 4, [2_400, 4_800, 9_600]),
        daemon=None,
        server_config_sha256="ab" * 32,
        qr_sampler_version="1.2.3",
        engine_version="0.17.0",
        other_traffic="",
        now=now,
    )
    path = tc.write_record(record, tmp_path, now)
    assert path.name == "throughput_20261211T123000Z.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["highest_passing_concurrency"] == 4
    assert stored["largest_passing_draw"] == 4_800
    assert stored["conditioning"] == "aes128;" + "0" * 32 + ";80"
    assert stored["draw_bytes"] == 4_800 and stored["raw_bytes"] == 12_800
    assert stored["qbert0g_commit"]
    for key in ("server_config_sha256", "qr_sampler_version", "concurrency", "draw_sizes",
                "other_traffic", "daemon_reads", "sources"):
        assert key in stored
    assert "highest passing concurrency: 4" in tc.summary(stored)


def test_engine_generate_envelopes_differ_in_the_source_only(monkeypatch):
    bodies = []

    def fake_http(url, body=None, timeout=600.0):
        bodies.append(body)
        return {"usage": {"completion_tokens": 7}}

    monkeypatch.setattr(tc, "http_json", fake_http)
    cards = tc.engine_generate("http://e", "m", ["p"], tc.CARDS, max_tokens=7)
    ctrl = tc.engine_generate("http://e", "m", ["p"], tc.CONTROL, max_tokens=7)
    assert cards(2, 4_800).tokens == 14
    assert ctrl(1, 4_800).tokens == 7
    a, _, c = bodies
    xa, xc = dict(a["vllm_xargs"]), dict(c["vllm_xargs"])
    assert xa.pop("qr_entropy_source_type") == "quantum_grpc"
    assert xc.pop("qr_entropy_source_type") == "qbert_prng_uniform"
    assert "qr_seed" in xc and "qr_seed" not in xa
    xc.pop("qr_seed")
    xa.pop("qr_request_id"), xc.pop("qr_request_id")
    assert xa == xc
    assert xa["qr_sample_count"] == 4_800 and xa["qr_conditioning_mode"] == "aes128"
    assert {k: v for k, v in a.items() if k != "vllm_xargs"} == {
        k: v for k, v in c.items() if k != "vllm_xargs"
    }


@pytest.mark.parametrize("n", [1, 6, 4_800])
def test_raw_bytes(n):
    assert tc.raw_bytes(n) % 16 == 0
