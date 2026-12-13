"""scripts/draw_latency.py: the figures, the flatness rule and one client against a live server."""

from __future__ import annotations

import datetime
import importlib.util
import sys
from pathlib import Path

from conftest import ADMIN_KEY, SEED_A, make_config

from qbert0g.server import QbertServer

_SCRIPT = Path(__file__).parent.parent / "scripts" / "draw_latency.py"
_spec = importlib.util.spec_from_file_location("draw_latency", _SCRIPT)
dl = importlib.util.module_from_spec(_spec)
sys.modules["draw_latency"] = dl
_spec.loader.exec_module(dl)

Sample = dl.Sample


def _minute(index: int, latency_ms: float, n: int = 100, error: str = "") -> list:
    return [Sample(index * 60.0 + i * 0.5, latency_ms / 1000.0, error) for i in range(n)]


def test_figures_are_in_milliseconds_and_count_errors_apart():
    samples = [Sample(0.0, ms / 1000.0) for ms in range(1, 101)]
    samples += [Sample(1.0, 9.0, "UNAVAILABLE"), Sample(2.0, 9.0, "UNAVAILABLE")]
    row = dl.figures(samples, skipped=3)
    assert row["draws"] == 100 and row["skipped"] == 3
    assert row["errors"] == {"UNAVAILABLE": 2}
    assert (row["median_ms"], row["p95_ms"], row["p99_ms"], row["max_ms"]) == (50.5, 95, 99, 100)


def test_windows_are_minutes_of_the_run_in_order():
    rows = dl.windows(_minute(0, 1.0) + _minute(2, 3.0), skipped_at=[61.0, 62.0])
    assert [r["window"] for r in rows] == [0, 1, 2]
    assert rows[0]["median_ms"] == 1.0 and rows[2]["median_ms"] == 3.0
    assert rows[1]["draws"] == 0 and rows[1]["skipped"] == 2  # a minute of skipped draws only


def test_a_flat_run_is_flat():
    rows = dl.windows([s for m in range(30) for s in _minute(m, 1.0 + 0.01 * (m % 3))])
    verdict = dl.flatness(rows)
    assert verdict["flat"] is True and verdict["baseline_windows"] == 5


def test_one_slow_minute_late_in_the_run_is_not_flat():
    """What the first run on the box looked like: fine for minutes, then a slow tail."""
    samples = [s for m in range(10) for s in _minute(m, 15.0)]
    samples += _minute(10, 15.0, n=90) + [Sample(10 * 60.0 + 50.0, 0.070)] * 10
    verdict = dl.flatness(dl.windows(samples))
    assert verdict["flat"] is False
    assert verdict["worst_later_window"]["window"] == 10
    assert verdict["largest_p99_ms"] == 70.0


def test_a_run_that_grows_slower_is_not_flat():
    rows = dl.windows([s for m in range(20) for s in _minute(m, 6.0 + 2.0 * m)])
    assert dl.flatness(rows)["flat"] is False


def test_a_failed_or_skipped_draw_is_not_flat():
    samples = [s for m in range(12) for s in _minute(m, 1.0)]
    assert dl.flatness(dl.windows(samples + [Sample(700.0, 0.001, "DEADLINE_EXCEEDED")]))[
        "flat"
    ] is False
    assert dl.flatness(dl.windows(samples, skipped_at=[700.0]))["flat"] is False


def test_small_absolute_differences_are_flat():
    """0.4 ms after 0.2 ms is twice as slow and of no consequence: within one millisecond."""
    rows = dl.windows([s for m in range(12) for s in _minute(m, 0.2 if m < 6 else 0.4)])
    assert dl.flatness(rows)["flat"] is True


def test_too_short_a_run_has_no_verdict():
    assert dl.flatness(dl.windows(_minute(0, 1.0)))["flat"] is None


def test_clients_one_per_card_and_the_controls_with_seeds():
    specs = dl.client_specs(["c0", "c1"], 2, card_key_env="A", control_key_env="B")
    assert [(s.name, s.kind, s.device, s.seed, s.key_env) for s in specs] == [
        ("card-c0", "card", "c0", None, "A"),
        ("card-c1", "card", "c1", None, "A"),
        ("control-0", "control", "", 1, "B"),
        ("control-1", "control", "", 2, "B"),
    ]


def test_record_has_one_block_per_kind_and_an_overall_verdict():
    specs = dl.client_specs(["c0"], 1, card_key_env="A", control_key_env="B")
    samples = {
        "card-c0": [s for m in range(12) for s in _minute(m, 1.0)],
        "control-0": [s for m in range(12) for s in _minute(m, 6.0 + 2.0 * m)],
    }
    record = dl.build_record(
        {"rate": 80.0},
        specs,
        samples,
        {"card-c0": [], "control-0": []},
        tolerance=1.5,
        now=datetime.datetime(2026, 12, 12, 20, 0, tzinfo=datetime.UTC),
    )
    assert record["kinds"]["card"]["flatness"]["flat"] is True
    assert record["kinds"]["control"]["flatness"]["flat"] is False
    assert record["flat"] is False and record["utc"] == "2026-12-12T20:00:00Z"
    assert len(record["kinds"]["card"]["per_minute"]) == 12


async def test_one_client_drives_a_live_server(tmp_path):
    """A card client (pinned) and a control client against the real request path."""
    config = make_config(
        tmp_path,
        devices=[{"id": "mock-0", "type": "mock"}, {"id": "mock-1", "type": "mock"}],
        controls=[{"id": "prng-a", "type": "prng_uniform", "seed": SEED_A}],
        pools=[{"id": "cards", "devices": ["mock-0", "mock-1"]}],
    )
    srv = QbertServer(config)
    await srv.start()
    try:
        pool_key, pool_info = await srv.db.create_api_key("engine", "cards")
        control_key, _ = await srv.db.create_api_key("control", "prng-a")
        settings = {
            "address": f"127.0.0.1:{srv.port}",
            "header": "api-key",
            "rate": 50.0,
            "seconds": 0.5,
        }
        card = dl.ClientSpec("card-mock-1", "card", "unused", device="mock-1")
        samples, skipped = await dl.drive(card, api_key=pool_key, **settings)
        assert len(samples) == 25 and not skipped
        assert all(not s.error for s in samples), {s.error for s in samples}
        assert srv.accounting.usage_today(pool_info["id"]) == {
            "requests": 25,
            "bytes_served": 25 * dl.STANDARD_DRAW,
        }
        control = dl.ClientSpec("control-0", "control", "unused", seed=1)
        reported: list[int] = []
        samples, _ = await dl.drive(
            control,
            api_key=control_key,
            report=lambda new, _skipped: reported.append(len(new)),
            **settings,
        )
        assert len(samples) == 25 and all(not s.error for s in samples)
        assert sum(reported) == 25  # every sample reaches the progress report once
        # A wrong key is an error of every draw, not a crash of the client.
        samples, _ = await dl.drive(card, api_key=ADMIN_KEY + "x", **settings)
        assert {s.error for s in samples} == {"UNAUTHENTICATED"}
    finally:
        await srv.stop(grace=0.5)
