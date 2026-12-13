"""scripts/throughput_check.py with doubles of the daemon and the engine (acceptance 13)."""

from __future__ import annotations

import datetime
import http.server
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parent.parent / "scripts" / "throughput_check.py"
_spec = importlib.util.spec_from_file_location("throughput_check", _SCRIPT)
tc = importlib.util.module_from_spec(_spec)
sys.modules["throughput_check"] = tc
_spec.loader.exec_module(tc)

Mix, Reply, Stream = tc.Mix, tc.Reply, tc.Stream
CARD_0, CARD_1 = tc.DEFAULT_CARDS
NS = 1_000_000_000


def reply(
    stream: int,
    source: str,
    *,
    start: float,
    seconds: float = 10.0,
    tokens: int = 500,
    device: str | None = None,
    fallback: int = 0,
    counted: bool = True,
    draw_bytes: int = 4_800,
) -> Reply:
    """A finished reply whose token log was read: one token every seconds/tokens."""
    if device is None:
        device = "prng_uniform" if source == tc.CONTROL else (CARD_0, CARD_1)[stream % 2]
    return Reply(
        stream,
        source,
        f"r-{source}-{stream}-{start}",
        draw_bytes,
        tokens=tokens,
        started=start,
        ended=start + seconds,
        first_token_s=0.2,
        counted=counted,
        rows=tokens,
        fallback=fallback,
        devices={device: tokens},
        draw_sizes=[draw_bytes],
        first_ns=int(start * NS),
        last_ns=int((start + seconds) * NS),
        gaps_ms=[seconds * 1000.0 / tokens] * (tokens - 1),
    )


def cell_of(mix: str, card_tokens: int = 500, **card_options: object) -> list[Reply]:
    """Three replies one after the other on every stream of *mix*; the cell starts at 0."""
    out = []
    for stream in Mix.parse(mix).streams():
        for k in range(3):
            if stream.source == tc.CARDS:
                out.append(
                    reply(
                        stream.index,
                        tc.CARDS,
                        start=k * 10.0,
                        tokens=card_tokens,
                        **card_options,
                    )
                )
            else:
                out.append(reply(stream.index, tc.CONTROL, start=k * 10.0))
    return out


def summary(replies: list[Reply], mix: str, **options: object) -> dict:
    return tc.summarise_cell(replies, Mix.parse(mix), 4_800, 0.0, **options)


def ticking_send(now: list[float], streams: int):
    """A send whose every reply takes one second of a clock the test owns.

    The first replies of all *streams* start together, as they do on an engine.
    """
    lock = threading.Lock()
    together = threading.Barrier(streams)

    def send(stream, draw_bytes, k):
        if k == 0:
            together.wait()
        with lock:
            now[0] += 1.0
            return Reply(
                stream.index,
                stream.source,
                f"{stream.index}-{k}",
                draw_bytes,
                tokens=100,
                started=now[0] - 1.0,
                ended=now[0],
            )

    return send


# ── blocks and sizes ─────────────────────────────────────────────────────────


def test_bytes_kept_and_read_per_block():
    assert tc.kept_bytes(80) == 6 and tc.kept_bytes(88) == 5
    assert tc.raw_bytes(4_800) == 12_800
    assert tc.raw_bytes(4_800, 88) == 15_360
    assert tc.raw_bytes(1, 88) == 16


def test_draw_sizes_are_whole_blocks():
    assert tc.check_draw_sizes([19_200, 4_800, 4_800], 88) == [4_800, 19_200]
    assert tc.check_draw_sizes([4_806], 80) == [4_806]
    with pytest.raises(ValueError, match="whole numbers of blocks"):
        tc.check_draw_sizes([4_806], 88)
    with pytest.raises(ValueError):
        tc.check_draw_sizes([0], 88)


def test_mix_is_read_and_written():
    mix = Mix.parse("2+3")
    assert (mix.cards, mix.control, str(mix)) == (2, 3, "2+3")
    assert [s.source for s in mix.streams()] == [tc.CARDS] * 2 + [tc.CONTROL] * 3
    assert [s.index for s in mix.streams()] == [0, 1, 2, 3, 4]
    assert Mix.parse("0+4").streams()[0].source == tc.CONTROL
    for bad in ("0+0", "2", "a+b", "-1+2"):
        with pytest.raises(ValueError):
            Mix.parse(bad)


# ── reads ────────────────────────────────────────────────────────────────────


def test_timed_reads_counts_bytes_devices_and_errors():
    class Refused(Exception):
        def code(self):
            class Code:
                name = "RESOURCE_EXHAUSTED"

            return Code()

    def read(i):
        if i == 3:
            raise Refused
        if i == 4:
            raise TimeoutError
        return 4_800, CARD_0

    figures = tc.timed_reads(read, 10)
    assert figures["reads"] == 8 and figures["bytes"] == 8 * 4_800
    assert figures["served_by"] == {CARD_0: 8}
    assert figures["errors"] == {"RESOURCE_EXHAUSTED": 1, "TimeoutError": 1}
    lat = figures["latency_ms"]
    assert lat["median"] <= lat["p95"] <= lat["p99"] <= lat["max"]

    def refused(i):
        raise OSError

    assert tc.timed_reads(refused, 3)["latency_ms"] is None


def test_timed_reads_keeps_a_clock():
    figures = tc.timed_reads(lambda i: (1, "x"), 5, rate_hz=100.0)
    assert figures["reads"] == 5
    assert figures["bytes_per_s"] < 5 / 0.04 + 1  # five draws on a 100 Hz clock take 40 ms


def test_layouts_each_card_alone_then_all_then_the_control():
    assert tc.read_layouts([CARD_0, CARD_1], control=True) == [
        (CARD_0, [CARD_0]),
        (CARD_1, [CARD_1]),
        ("all cards", [CARD_0, CARD_1]),
        (tc.CONTROL, [tc.CONTROL]),
    ]
    assert tc.read_layouts([CARD_0], control=False) == [(CARD_0, [CARD_0])]
    shared = tc.read_layouts([CARD_0, CARD_1], control=False, readers_per_card=(1, 2, 3))
    assert shared[3] == ("all cards x2", [CARD_0, f"{CARD_0}#2", CARD_1, f"{CARD_1}#2"])
    assert shared[4][0] == "all cards x3" and len(shared[4][1]) == 6


def test_a_cards_further_readers_are_opened_by_the_cards_name():
    opened = []

    def open_read(name, n, conditioned):
        opened.append(name)
        return lambda i: (n, name)

    rows = tc.measure_reads(
        open_read,
        [CARD_0, CARD_1],
        [4_800],
        control=False,
        count=3,
        rate_hz=0.0,
        discard_bits=88,
        readers_per_card=(1, 2),
    )
    assert set(opened) == {CARD_0, CARD_1}
    shared = [r for r in rows if r["layout"] == "all cards x2"]
    assert len(shared) == 2  # raw and conditioned
    assert set(shared[0]["readers"]) == {CARD_0, f"{CARD_0}#2", CARD_1, f"{CARD_1}#2"}
    assert shared[0]["readers"][f"{CARD_1}#2"]["served_by"] == {CARD_1: 3}


def test_measure_reads_rows():
    opened = []

    def open_read(name, n, conditioned):
        opened.append((name, n, conditioned))
        return lambda i: (n, "prng_uniform" if name == tc.CONTROL else name)

    seen = []
    rows = tc.measure_reads(
        open_read,
        [CARD_0, CARD_1],
        [4_800, 9_600],
        control=True,
        count=4,
        rate_hz=0.0,
        discard_bits=88,
        budget_ms=1_000.0,
        on_row=seen.append,
    )
    assert rows == seen
    # per size: raw on three layouts, conditioned on four (the control is never read raw)
    assert [(r["mode"], r["layout"]) for r in rows[:7]] == [
        ("raw", CARD_0),
        ("raw", CARD_1),
        ("raw", "all cards"),
        ("aes128", CARD_0),
        ("aes128", CARD_1),
        ("aes128", "all cards"),
        ("aes128", tc.CONTROL),
    ]
    assert len(rows) == 14 and (tc.CONTROL, 4_800, False) not in opened
    raw, conditioned = rows[0], rows[3]
    assert raw["card_bytes"] == 4_800 and conditioned["card_bytes"] == 15_360
    both = rows[2]["readers"]
    assert set(both) == {CARD_0, CARD_1} and both[CARD_1]["served_by"] == {CARD_1: 4}
    assert all(r["fits_budget"] for r in rows)


def test_a_reader_without_an_answer_does_not_fit_the_budget():
    def open_read(name, n, conditioned):
        def read(i):
            raise OSError("refused")

        return read

    (row,) = tc.measure_reads(
        open_read,
        [CARD_0],
        [4_800],
        control=False,
        count=2,
        rate_hz=0.0,
        discard_bits=88,
        budget_ms=50.0,
    )[:1]
    assert row["worst_p99_ms"] is None and row["fits_budget"] is False
    assert "no answer" in tc.read_line(row) and "OSError" in tc.read_line(row)


# ── a cell ───────────────────────────────────────────────────────────────────


def test_run_cell_counts_only_replies_that_ended_while_it_was_open():
    now = [0.0]
    replies, start = tc.run_cell(
        ticking_send(now, 3),
        Mix.parse("2+1"),
        4_800,
        seconds=10.0,
        clock=lambda: now[0],
        pause=lambda s: None,
    )
    assert start == 0.0
    counted = [r for r in replies if r.counted]
    late = [r for r in replies if not r.counted]
    assert {r.stream for r in replies} == {0, 1, 2}
    assert max(r.ended for r in counted) >= 10.0  # the reply that closed the cell counts
    assert len(late) <= 2  # at most the other streams' replies that were in flight
    assert all(r.ended > max(c.ended for c in counted) for r in late)


def test_run_cell_waits_for_the_card_streams_tokens():
    now = [0.0]
    options = {"seconds": 0.0, "clock": lambda: now[0], "pause": lambda s: None}
    replies, _ = tc.run_cell(
        ticking_send(now, 4), Mix.parse("2+2"), 4_800, min_card_tokens=1_000, **options
    )
    for stream in (0, 1):
        assert sum(r.tokens for r in replies if r.stream == stream and r.counted) >= 1_000
    alone, _ = tc.run_cell(
        ticking_send(now, 2), Mix.parse("0+2"), 4_800, min_card_tokens=1_000, **options
    )
    assert len([r for r in alone if r.counted]) == 1  # no card stream: the time decides


def test_run_cell_gives_up_on_a_stream_that_keeps_failing():
    pauses = []

    def send(stream, draw_bytes, k):
        return Reply(
            stream.index, stream.source, f"{stream.index}-{k}", draw_bytes, error="HTTP 400: no"
        )

    replies, start = tc.run_cell(
        send,
        Mix.parse("1+0"),
        4_800,
        seconds=3_600.0,
        clock=lambda: 0.0,
        pause=pauses.append,
        max_errors=3,
    )
    assert len(replies) == 3 and not any(r.counted for r in replies)
    assert pauses == [1.0, 1.0]
    cell = tc.summarise_cell(replies, Mix.parse("1+0"), 4_800, start)
    assert not cell["passed"] and cell["problems"]["errors"] == 3
    assert cell["error_examples"] == ["HTTP 400: no"]


def test_cards_that_keep_up_pass():
    cell = summary(cell_of("2+3", card_tokens=495), "2+3")
    assert cell["passed"] and cell["cards_over_control"] == pytest.approx(0.99)
    cards, control = cell[tc.CARDS], cell[tc.CONTROL]
    assert cards["streams"] == 2 and control["streams"] == 3
    assert control["tokens_per_s_per_stream"] == pytest.approx(50.0)
    assert control["tokens_per_s_total"] == pytest.approx(150.0)
    assert cell["tokens_per_s_total"] == pytest.approx(150.0 + 2 * 49.5)
    assert cards["tokens_min_per_stream"] == 3 * 495
    assert cards["devices"] == {CARD_0: 3 * 495, CARD_1: 3 * 495}
    assert cards["gap_ms"]["median"] == pytest.approx(10_000 / 495)
    assert cell["seconds"] == pytest.approx(30.0)
    assert not any(cell["problems"].values())


def test_cards_that_wait_for_their_bytes_fail():
    cell = summary(cell_of("2+3", card_tokens=450), "2+3")
    assert not cell["passed"] and cell["cards_over_control"] == pytest.approx(0.9)
    assert not any(cell["problems"].values())  # slow, but nothing else is wrong


def test_the_margin_is_applied():
    replies = cell_of("2+1", card_tokens=480)
    assert summary(replies, "2+1")["passed"]
    assert not summary(replies, "2+1", margin=0.03)["passed"]


def test_the_control_alone_has_no_ratio_and_passes_when_clean():
    cell = summary(cell_of("0+4"), "0+4")
    assert cell["passed"] and cell["cards_over_control"] is None and tc.CARDS not in cell
    assert cell["tokens_per_s_total"] == pytest.approx(200.0)


def test_one_fallback_token_fails_a_cell_even_in_a_reply_that_is_not_counted():
    replies = cell_of("2+1")
    replies.append(reply(0, tc.CARDS, start=30.0, fallback=1, counted=False))
    cell = summary(replies, "2+1")
    assert not cell["passed"] and cell["problems"]["fallback_tokens"] == 1
    assert cell[tc.CARDS]["fallback_tokens"] == 1
    assert cell[tc.CARDS]["tokens"] == 2 * 3 * 500  # the late reply adds no tokens


def test_two_card_replies_at_once_on_one_card_fail():
    replies = cell_of("2+1", device=CARD_0)  # both card streams were given the first card
    cell = summary(replies, "2+1")
    assert not cell["passed"] and cell["problems"]["cards_over_their_share"] == 1
    assert cell["card_replies_at_once"] == {"share": 1, "most": {CARD_0: 2}}
    assert cell["problems"]["replies_off_one_card"] == 0


def test_several_card_replies_share_a_card_evenly():
    def cell(devices: list[str]) -> dict:
        mix = Mix.parse(f"{len(devices)}+{len(devices)}")
        replies = [
            reply(s.index, s.source, start=k * 10.0, device=None if s.source == tc.CONTROL else d)
            for s, d in zip(mix.streams(), devices + devices, strict=True)
            for k in range(3)
        ]
        return tc.summarise_cell(replies, mix, 4_800, 0.0)

    even = cell([CARD_0, CARD_1, CARD_0, CARD_1])
    assert even["passed"] and even["card_replies_at_once"]["share"] == 2
    assert even["card_replies_at_once"]["most"] == {CARD_0: 2, CARD_1: 2}
    lopsided = cell([CARD_0, CARD_0, CARD_0, CARD_1])
    assert not lopsided["passed"] and lopsided["problems"]["cards_over_their_share"] == 1
    assert lopsided["card_replies_at_once"]["most"] == {CARD_0: 3, CARD_1: 1}
    six = cell([CARD_0, CARD_1] * 3)
    assert six["passed"] and six["card_replies_at_once"]["share"] == 3


def test_one_card_after_the_other_is_one_reply_at_a_time():
    a = reply(0, tc.CARDS, start=0.0, device=CARD_0)
    b = reply(1, tc.CARDS, start=10.5, device=CARD_0)  # starts after the first one ended
    c = reply(0, tc.CARDS, start=10.5, device=CARD_1)
    assert tc.card_peaks([a, b, c]) == {CARD_0: 1, CARD_1: 1}
    touching = reply(1, tc.CARDS, start=10.0, device=CARD_0)  # starts as the first one ends
    assert tc.card_peaks([a, touching]) == {CARD_0: 1}
    overlapping = reply(1, tc.CARDS, start=9.0, device=CARD_0)
    assert tc.card_peaks([a, overlapping]) == {CARD_0: 2}


def test_a_reply_that_changed_card_or_left_the_cards_fails():
    replies = cell_of("1+1")
    moved = reply(0, tc.CARDS, start=30.0)
    moved.devices = {CARD_0: 300, CARD_1: 200}
    assert summary([*replies, moved], "1+1")["problems"]["replies_off_one_card"] == 1
    elsewhere = reply(0, tc.CARDS, start=30.0, device="prng_uniform")
    assert not summary([*replies, elsewhere], "1+1")["passed"]
    unnamed = reply(0, tc.CARDS, start=30.0, device="")  # the engine's own fallback names none
    assert summary([*replies, unnamed], "1+1")["problems"]["replies_off_one_card"] == 1


def test_a_cell_without_token_logs_or_with_another_draw_size_fails():
    replies = cell_of("1+1")
    replies[0].rows = None
    cell = summary(replies, "1+1")
    assert not cell["passed"] and cell["problems"]["logs_not_read"] == 1
    other = cell_of("1+1")
    other[0].draw_sizes = [10_000]
    assert summary(other, "1+1")["problems"]["wrong_draw_size"] == 1


def test_a_draw_that_slows_every_stream_alike_fails_against_the_smallest_draw():
    # The engine samples a batch in one step: beside a slow card draw the control
    # streams wait too, so the cards keep up with the control at every draw size.
    def cell(draw_bytes: int, tokens: int) -> dict:
        replies = [
            reply(s.index, s.source, start=k * 10.0, tokens=tokens, draw_bytes=draw_bytes)
            for s in Mix.parse("2+2").streams()
            for k in range(3)
        ]
        return tc.summarise_cell(replies, Mix.parse("2+2"), draw_bytes, 0.0)

    cells = [cell(76_800, 465), cell(4_800, 500), cell(38_400, 480)]
    assert all(c["passed"] and c["cards_over_control"] == pytest.approx(1.0) for c in cells)
    tc.compare_with_smallest_draw(cells)
    slow, smallest, kept_up = cells
    assert {c["smallest_draw_bytes"] for c in cells} == {4_800}
    assert smallest["over_smallest_draw"] == pytest.approx(1.0) and smallest["passed"]
    assert kept_up["over_smallest_draw"] == pytest.approx(0.96) and kept_up["passed"]
    assert slow["over_smallest_draw"] == pytest.approx(0.93) and not slow["passed"]
    assert slow["sound"]  # nothing was wrong with the cell itself
    assert tc.largest_passing(cells) == {"2+2": 38_400}
    tc.compare_with_smallest_draw(cells, margin=0.03)  # judged again, from the same cells
    assert tc.largest_passing(cells) == {"2+2": 4_800}
    assert "over 4800 bytes 0.930" in tc.cell_line(slow) and "FAIL" in tc.cell_line(slow)


def test_a_cell_that_is_not_sound_fails_whatever_its_speed():
    replies = cell_of("2+1")
    replies[0].fallback = 1
    cells = [summary(replies, "2+1"), summary(cell_of("0+3"), "0+3")]
    tc.compare_with_smallest_draw(cells)
    assert cells[0]["over_smallest_draw"] == pytest.approx(1.0) and not cells[0]["passed"]
    assert cells[1]["passed"]  # each mix is held against its own smallest draw


def test_largest_passing_draw_per_mix():
    cells = [
        {"mix": "2+3", "draw_bytes": 4_800, "passed": True},
        {"mix": "2+3", "draw_bytes": 19_200, "passed": True},
        {"mix": "2+3", "draw_bytes": 76_800, "passed": False},
        {"mix": "2+6", "draw_bytes": 4_800, "passed": False},
        {"mix": "0+4", "draw_bytes": 4_800, "passed": True},
    ]
    assert tc.largest_passing(cells) == {"2+3": 19_200, "2+6": None, "0+4": 4_800}


def test_windows_show_when_something_happened():
    replies = cell_of("1+1")
    replies.append(reply(0, tc.CARDS, start=30.0, seconds=20.0, tokens=500, fallback=2))
    rows = tc.windows(replies, 0.0, 30.0)
    assert [r["from_s"] for r in rows] == [0.0, 30.0]
    first, second = rows
    # replies end at 10, 20 and 30 s: the one that ends at 30 s is in the second window
    assert first[tc.CARDS]["replies"] == 2 and first[tc.CARDS]["fallback_tokens"] == 0
    assert first[tc.CARDS]["tokens_per_s_per_stream"] == pytest.approx(50.0)
    assert second[tc.CARDS]["replies"] == 2 and second[tc.CARDS]["fallback_tokens"] == 2
    assert second[tc.CARDS]["tokens_per_s_per_stream"] == pytest.approx(1_000 / 30.0)
    assert second[tc.CARDS]["gap_ms"]["max"] == pytest.approx(40.0, rel=0.01)
    assert "windows" in summary(replies, "1+1", window_s=30.0)
    assert "windows" not in summary(replies, "1+1")


# ── the engine ───────────────────────────────────────────────────────────────


def token_row(i: int, ns: int, **fields: object) -> str:
    row = {
        "token_index": i,
        "timestamp_ns": ns,
        "entropy_is_fallback": False,
        "sample_count": 4_800,
        "entropy_device": CARD_1,
        **fields,
    }
    return json.dumps(row) + "\n"


def test_token_log_is_read(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(
        token_row(0, 1_000_000_000)
        + json.dumps({"event": "freeze", "timestamp_ns": 1_010_000_000})
        + "\n"
        + token_row(1, 1_060_000_000)
        + token_row(2, 1_130_000_000, entropy_is_fallback=True, entropy_device=None)
        + '{"token_index": 3, "timest',  # the engine is still writing this line
        encoding="utf-8",
    )
    got = Reply(0, tc.CARDS, "r", 4_800)
    tc.read_token_log(path, got)
    assert got.rows == 3 and got.fallback == 1
    assert got.devices == {CARD_1: 2, "": 1}
    assert got.draw_sizes == [4_800]
    assert (got.first_ns, got.last_ns) == (1_000_000_000, 1_130_000_000)
    assert got.gaps_ms == pytest.approx([60.0, 70.0])
    assert tc.off_card(got, tc.DEFAULT_CARDS)
    stored = got.as_json()
    assert stored["gap_ms"]["max"] == pytest.approx(70.0) and "gaps_ms" not in stored


def test_request_bodies_differ_in_the_source_and_the_seed_only():
    options = {"model": "m", "prompts": ["p", "q"], "max_tokens": 7, "discard_bits": 88}
    cards = tc.request_body(Stream(0, tc.CARDS), 9_600, 0, "id", **options)
    control = tc.request_body(Stream(0, tc.CONTROL), 9_600, 0, "id", **options)
    xa, xc = dict(cards["vllm_xargs"]), dict(control["vllm_xargs"])
    assert xa.pop("qr_entropy_source_type") == "quantum_grpc"
    assert xc.pop("qr_entropy_source_type") == "qbert_prng_uniform"
    assert "qr_seed" not in xa and isinstance(xc.pop("qr_seed"), int)
    assert xa == xc
    assert xa["qr_sample_count"] == 9_600 and xa["qr_conditioning_discard_bits"] == 88
    assert xa["qr_conditioning_mode"] == "aes128" and xa["qr_token_log"] is True
    assert xa["qr_entropy_prefetch"] is False and xa["qr_request_id"] == "id"
    assert {k: v for k, v in cards.items() if k != "vllm_xargs"} == {
        k: v for k, v in control.items() if k != "vllm_xargs"
    }
    assert cards["stream"] is True and cards["max_tokens"] == 7
    seeds = {
        tc.request_body(Stream(s, tc.CONTROL), 4_800, k, "id", **options)["vllm_xargs"]["qr_seed"]
        for s in range(4)
        for k in range(50)
    }
    assert len(seeds) == 200  # every control reply of a cell has a seed of its own


class _Engine(http.server.BaseHTTPRequestHandler):
    """Answers a chat completion as a stream and writes its token log, as the engine does."""

    log_dir: Path
    bodies: list[dict] = []

    def do_POST(self):  # noqa: N802 - the base class's name
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        xargs = body["vllm_xargs"]
        if xargs["qr_sample_count"] == 665:
            self.send_error(400, "refused")
            return
        device = CARD_0 if xargs["qr_entropy_source_type"] == "quantum_grpc" else "prng_uniform"
        rows = [
            token_row(
                i,
                1_000_000 * (1 + 50 * i),
                entropy_device=device,
                sample_count=xargs["qr_sample_count"],
            )
            for i in range(3)
        ]
        log = self.log_dir / f"{xargs['qr_request_id']}.jsonl"
        log.write_text("".join(rows), encoding="utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = [{"choices": [{"delta": {"content": "a"}}]}] * 3
        chunks.append({"choices": [], "usage": {"completion_tokens": 3}})
        for chunk in chunks:
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


@pytest.fixture
def engine(tmp_path):
    _Engine.log_dir, _Engine.bodies = tmp_path, []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_a_reply_through_the_engine(engine, tmp_path):
    send = tc.engine_send(engine, tmp_path, model="m", prompts=["p"], max_tokens=3, discard_bits=88)
    got = send(Stream(0, tc.CARDS), 4_800, 0)
    assert got.error == "" and got.tokens == 3 and got.rows == 3
    assert got.devices == {CARD_0: 3} and got.draw_sizes == [4_800] and got.fallback == 0
    assert got.gaps_ms == pytest.approx([50.0, 50.0])
    assert got.first_token_s is not None and got.ended >= got.started
    assert _Engine.bodies[0]["vllm_xargs"]["qr_request_id"] == got.request_id
    control = send(Stream(1, tc.CONTROL), 4_800, 0)
    assert control.devices == {"prng_uniform": 3} and control.request_id != got.request_id

    refused = send(Stream(0, tc.CARDS), 665, 1)
    assert refused.error.startswith("HTTP 400") and refused.rows is None

    replies, start = tc.run_cell(send, Mix.parse("1+1"), 4_800, seconds=0.0)
    cell = tc.summarise_cell(replies, Mix.parse("1+1"), 4_800, start, cards=[CARD_0])
    assert not any(cell["problems"].values())
    assert cell[tc.CARDS]["devices"] == {CARD_0: 3 * len([r for r in replies if r.stream == 0])}


def test_a_reply_without_a_token_log_is_not_read(engine, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    send = tc.engine_send(
        engine, elsewhere, log_wait_s=0.0, model="m", prompts=["p"], max_tokens=3, discard_bits=88
    )
    got = send(Stream(0, tc.CARDS), 4_800, 0)
    assert got.error == "" and got.tokens == 3 and got.rows is None
    cell = tc.summarise_cell([got], Mix.parse("1+0"), 4_800, got.started)
    assert not cell["passed"] and cell["problems"]["logs_not_read"] == 1


def test_other_traffic_note():
    assert tc.other_traffic_note(0.0, [1.0, 2.0], 4) == ""
    assert "before" in tc.other_traffic_note(3.0, [], 4)
    assert "while the check ran" in tc.other_traffic_note(0.0, [9.0], 4)
    assert "not readable" in tc.other_traffic_note(None, [], 4)


# ── the records and the commands ─────────────────────────────────────────────


def test_record_is_written_whole(tmp_path):
    now = datetime.datetime(2026, 12, 13, 12, 30, tzinfo=datetime.UTC)
    config = tmp_path / "qbert0g.config.yaml"
    config.write_text("devices: []\n", encoding="utf-8")
    record = tc.record_header("streams", now, discard_bits=88, server_config=config, cells=[])
    path = tc.write_record(record, tc.record_path(tmp_path / "records", "streams", now))
    assert path.name == "throughput_streams_20261213T123000Z.json"
    assert not list(path.parent.glob("*.part"))
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["conditioning"] == "aes128;" + "0" * 32 + ";88"
    assert stored["bytes_kept_per_block"] == 5 and stored["kind"] == "streams"
    assert len(stored["server_config_sha256"]) == 64 and stored["tool_commit"]
    assert stored["utc"] == "2026-12-13T12:30:00+00:00"


def test_streams_command_writes_the_record_and_the_replies(engine, tmp_path, capsys):
    out = tmp_path / "records"
    argv = ["streams", "--engine", engine, "--model", "m", "--discard-bits", "88"]
    argv += ["--mix", "1+1", "0+2", "--draw-bytes", "9600", "4800", "--seconds", "0"]
    argv += ["--pause-s", "0", "--token-log-dir", str(tmp_path), "--out", str(out)]
    argv += ["--window-s", "60", "--cards", CARD_0]
    path = tc.main(argv)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert [(c["mix"], c["draw_bytes"]) for c in record["cells"]] == [
        ("1+1", 4_800),
        ("1+1", 9_600),
        ("0+2", 4_800),
        ("0+2", 9_600),
    ]
    assert set(record["largest_passing_draw"]) == {"1+1", "0+2"}
    assert record["largest_passing_draw"]["0+2"] == 9_600
    assert record["cells"][0]["windows"] and "engine_after" in record["cells"][0]
    assert {c["smallest_draw_bytes"] for c in record["cells"]} == {4_800}
    assert record["cells"][0]["over_smallest_draw"] == pytest.approx(1.0)
    assert not any(any(c["problems"].values()) for c in record["cells"])
    lines = (out / record["replies_file"]).read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 8 and json.loads(lines[0])["mix"] == "1+1"
    printed = capsys.readouterr().out
    assert "largest passing draw at 0+2: 9600" in printed and "record:" in printed


def test_reads_command_needs_the_pool_key(monkeypatch, tmp_path):
    monkeypatch.delenv("QBERT0G_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="QBERT0G_API_KEY"):
        tc.main(["reads", "--out", str(tmp_path)])


def test_a_draw_size_that_is_no_whole_number_of_blocks_is_refused(tmp_path):
    argv = ["streams", "--engine", "http://127.0.0.1:9", "--model", "m", "--discard-bits", "88"]
    with pytest.raises(ValueError, match="whole numbers of blocks"):
        tc.main([*argv, "--mix", "2+1", "--draw-bytes", "4804", "--out", str(tmp_path)])
