#!/usr/bin/env python
"""How many bytes can stand behind a token? The throughput check (spec 11, R42-R45).

NOT part of the server import graph: a standalone operator tool. It talks
to the daemon over gRPC and to the engine's OpenAI endpoint with the
standard library's HTTP client, so Qbert0G gains no dependency.

A study keeps a few replies in flight at once. Some draw from a card, the
others from the keyed uniform control, which is served over the same route
and reads no card. The tool measures such a *mix*, written ``q+c``: ``q``
replies on the cards beside ``c`` on the control (``2+3``; ``0+4`` is the
control alone). Every stream sends one reply after the other for the length
of a cell, with the request a study sends: a streamed chat completion with
the token log, AES-conditioned draws of the stated size.

Two commands, one record each:

``reads``
    Directly against the daemon: the latency of one draw (median, 95th and
    99th percentile, largest) and the bytes per second, raw and conditioned,
    for each draw size. One reader per card alone, one on every card at once,
    and the control. A reader is paced at a token rate (``--rate``) or sends
    as fast as it is answered (``--rate 0``).

``streams``
    Through the engine: each mix at each draw size. Per source it reports the
    tokens per second of a stream and of all streams, and from the engine's
    token logs the fallback tokens, the time between tokens, and which card
    served each card reply. A cell is sound when nothing failed, no token
    fell back, every card reply stayed on one card, no card held more than
    its even share of the card replies at once (one each when there are no
    more card replies than cards), and the card streams kept the control
    streams' tokens per second within the margin (default 5%). It passes
    when it is sound and its streams kept, within the margin, the tokens per
    second of the same mix at the smallest draw size of the run. The second
    comparison is the one that finds a draw that is too large: an engine
    that samples the replies of a batch in one step waits for the slowest
    draw of the batch, so a card draw slows the control replies beside it
    as much as its own. Per mix the largest draw size that passed is named.
    With ``--window-s`` a cell is also reported in windows of time, for a
    long run at one point.

Both read the engine's ``/metrics`` and say so in the record if requests
other than the tool's own were running: the check is meant to run while
nothing else is generating.

The measuring functions take "read once" and "send one reply" callables, so
they are tested with doubles.

Usage:
    QBERT0G_API_KEY=... QBERT0G_CONTROL_KEY=... python scripts/throughput_check.py reads \\
        --discard-bits 88 --draw-bytes 4800 19200 76800 --out records/
    python scripts/throughput_check.py streams --engine http://127.0.0.1:8000 --model qr-llm \\
        --discard-bits 88 --mix 0+4 2+2 2+3 --draw-bytes 4800 19200 --seconds 300 \\
        --token-log-dir /var/lib/qr-sampler/token-log --out records/
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

STANDARD_DRAW = 4_800
DEFAULT_KEY = "0" * 32
DEFAULT_DISCARD_BITS = 80
AES_BLOCK_BYTES = 16
DEFAULT_MARGIN = 0.05
DEFAULT_CARDS = ("dragonfly-0", "dragonfly-1")

#: The two sources of a mix, and the engine's name for each (qr-sampler
#: entropy source types).
CARDS = "cards"
CONTROL = "control"
SOURCE_TYPES = {CARDS: "quantum_grpc", CONTROL: "qbert_prng_uniform"}

#: The amplifier a study pins on every arm (qr-llm-evals ``amplifier_pins``):
#: the mean of the draw's bytes against one uniform byte, nothing fetched ahead.
AMPLIFIER_PINS = {
    "qr_signal_amplifier_type": "zscore_mean",
    "qr_entropy_prefetch": False,
    "qr_zscore_calibration_samples": 0,
    "qr_population_std": 73.90027063549903,
}

#: Prompts that ask for a long reply, so a stream spends its time generating.
PROMPTS = (
    "Write a story of about 500 words about a lighthouse keeper who finds a letter.",
    "Explain in about 500 words why the sky is blue and the sunset red.",
    "Describe your ideal weekend, hour by hour, in about 500 words.",
    "Invent a board game for four players and write its rules in about 500 words.",
    "Write an essay of about 500 words on whether cities should ban cars from their centres.",
    "Give ten cooking tips for a beginner, each with two sentences of explanation.",
    "Write a dialogue of about 500 words between a gardener and a passing stranger.",
    "Describe in about 500 words how a bill becomes a law in a country you invent.",
)


def kept_bytes(discard_bits: int = DEFAULT_DISCARD_BITS) -> int:
    """Bytes served of each 16-byte block."""
    return (AES_BLOCK_BYTES * 8 - discard_bits) // 8


def raw_bytes(draw_bytes: int, discard_bits: int = DEFAULT_DISCARD_BITS) -> int:
    """Raw bytes read from a card for a conditioned draw of *draw_bytes*."""
    return -(-draw_bytes // kept_bytes(discard_bits)) * AES_BLOCK_BYTES


def check_draw_sizes(sizes: Iterable[int], discard_bits: int) -> list[int]:
    """The sizes in rising order; each must be a whole number of blocks."""
    kept = kept_bytes(discard_bits)
    out = sorted(set(sizes))
    bad = [n for n in out if n <= 0 or n % kept]
    if bad:
        raise ValueError(
            f"draw sizes {bad} are not whole numbers of blocks: at {discard_bits} bits "
            f"discarded a block serves {kept} bytes"
        )
    return out


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def spread(values: Sequence[float]) -> dict[str, float] | None:
    """Median, 95th and 99th percentile and the largest of *values*; None when empty."""
    if not values:
        return None
    return {
        "median": statistics.median(values),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


# ── reads: directly against the daemon ───────────────────────────────────────

#: ``read(i) -> (bytes served, the device that served)`` for the i-th draw.
Read = Callable[[int], tuple[int, str]]


def error_name(exc: BaseException) -> str:
    """A short name for a failed draw: the gRPC status code, else the class."""
    code = getattr(exc, "code", None)
    if callable(code):
        try:
            return str(getattr(code(), "name", None) or code())
        except Exception:  # noqa: BLE001 - any failure falls back to the class name
            return type(exc).__name__
    return type(exc).__name__


def timed_reads(read: Read, count: int, *, rate_hz: float = 0.0) -> dict[str, object]:
    """*count* draws by one reader: latency in ms, bytes per second, who served, errors.

    With *rate_hz* the draws are sent on a clock, whether or not the one
    before was answered late; a latency is always from sending to the answer.
    """
    latencies: list[float] = []
    served: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    total = 0
    start = time.perf_counter()
    for i in range(count):
        if rate_hz > 0:
            time.sleep(max(0.0, start + i / rate_hz - time.perf_counter()))
        sent = time.perf_counter()
        try:
            got, device = read(i)
        except Exception as exc:  # noqa: BLE001 - a refusal is a result of the measurement
            errors[error_name(exc)] += 1
            continue
        latencies.append((time.perf_counter() - sent) * 1000.0)
        total += got
        served[device] += 1
    wall = time.perf_counter() - start
    return {
        "reads": len(latencies),
        "errors": dict(errors),
        "latency_ms": spread(latencies),
        "bytes": total,
        "bytes_per_s": total / wall if wall > 0 else 0.0,
        "served_by": dict(served),
    }


def read_layout(
    readers: Mapping[str, Read], count: int, *, rate_hz: float = 0.0
) -> dict[str, object]:
    """Every reader of *readers* at once, each on its own thread: ``{name: figures}``."""
    results: dict[str, object] = {}
    gate = threading.Barrier(len(readers))

    def one(name: str, read: Read) -> None:
        gate.wait()
        results[name] = timed_reads(read, count, rate_hz=rate_hz)

    threads = [threading.Thread(target=one, args=item) for item in readers.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return {name: results[name] for name in readers}


def read_layouts(
    cards: Sequence[str], control: bool, readers_per_card: Sequence[int] = (1,)
) -> list[tuple[str, list[str]]]:
    """``(layout, readers)``: each card alone, every card at once, the control alone.

    For every number above 1 in *readers_per_card* there is one more layout
    with that many readers on every card at once (``card#2`` is a card's
    second reader): several replies of a study that share a card.
    """
    layouts = [(card, [card]) for card in cards]
    if len(cards) > 1:
        layouts.append(("all cards", list(cards)))
    for k in readers_per_card:
        if k > 1:
            names = [card if i == 0 else f"{card}#{i + 1}" for card in cards for i in range(k)]
            layouts.append((f"all cards x{k}", names))
    if control:
        layouts.append((CONTROL, [CONTROL]))
    return layouts


def measure_reads(
    open_read: Callable[[str, int, bool], Read],
    cards: Sequence[str],
    sizes: Sequence[int],
    *,
    control: bool,
    count: int,
    rate_hz: float,
    discard_bits: int,
    budget_ms: float | None = None,
    readers_per_card: Sequence[int] = (1,),
    on_row: Callable[[dict], None] = lambda _row: None,
) -> list[dict[str, object]]:
    """One row per draw size, mode and layout.

    ``open_read(reader, draw_bytes, conditioned)`` gives the reader's
    :data:`Read`; a card's further readers (``card#2``) are opened by the
    card's name. The control is read conditioned only: no study reads it raw.
    ``fits_budget`` says whether the slowest reader's 99th percentile is
    within *budget_ms*.
    """
    rows: list[dict[str, object]] = []
    for n in sizes:
        for conditioned in (False, True):
            for layout, names in read_layouts(cards, control and conditioned, readers_per_card):
                figures = read_layout(
                    {name: open_read(name.split("#")[0], n, conditioned) for name in names},
                    count,
                    rate_hz=rate_hz,
                )
                p99s = [f["latency_ms"]["p99"] for f in figures.values() if f["latency_ms"]]
                answered = len(p99s) == len(figures)
                row = {
                    "draw_bytes": n,
                    "card_bytes": raw_bytes(n, discard_bits) if conditioned else n,
                    "mode": "aes128" if conditioned else "raw",
                    "layout": layout,
                    "readers": figures,
                    "worst_p99_ms": max(p99s) if answered else None,
                }
                if budget_ms is not None:
                    row["fits_budget"] = answered and max(p99s) <= budget_ms
                rows.append(row)
                on_row(row)
    return rows


def grpc_reader(
    address: str,
    api_key: str,
    *,
    header: str = "api-key",
    device: str = "",
    seed: int | None = None,
    discard_bits: int = DEFAULT_DISCARD_BITS,
    key: str = DEFAULT_KEY,
) -> Callable[[int, bool], Read]:
    """``reader(draw_bytes, conditioned) -> Read`` on a channel of its own.

    A card reader pins its card and names no reply, so it leaves no binding
    in the pool. A control reader sends a new seed with every draw.
    """
    import grpc

    from qbert0g.proto import entropy_service_pb2, entropy_service_pb2_grpc

    channel = grpc.insecure_channel(
        address, options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)]
    )
    stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)

    def reader(draw_bytes: int, conditioned: bool) -> Read:
        metadata = [(header, api_key)]
        if conditioned:
            metadata += [
                ("qr-conditioning", "aes128"),
                ("qr-conditioning-key", key),
                ("qr-conditioning-discard-bits", str(discard_bits)),
            ]

        def read(i: int) -> tuple[int, str]:
            request = entropy_service_pb2.EntropyRequest(
                bytes_needed=draw_bytes, device=device, request_class="research"
            )
            if seed is not None:
                request.seed, request.has_seed = seed + i, True
            response = stub.GetEntropy(request, metadata=tuple(metadata), timeout=30.0)
            return len(response.data), response.device_id

        return read

    return reader


# ── streams: through the engine ──────────────────────────────────────────────


@dataclass(frozen=True)
class Stream:
    """One stream of a mix: replies one after the other from one source."""

    index: int
    source: str


@dataclass(frozen=True)
class Mix:
    """``q+c``: *cards* streams on the cards beside *control* streams on the control."""

    cards: int
    control: int

    @classmethod
    def parse(cls, text: str) -> Mix:
        try:
            cards, control = (int(part) for part in text.split("+"))
        except ValueError:
            raise ValueError(f"a mix is written q+c, for example 2+3; got {text!r}") from None
        if cards < 0 or control < 0 or cards + control == 0:
            raise ValueError(f"a mix needs at least one stream; got {text!r}")
        return cls(cards, control)

    def __str__(self) -> str:
        return f"{self.cards}+{self.control}"

    def streams(self) -> list[Stream]:
        sources = [CARDS] * self.cards + [CONTROL] * self.control
        return [Stream(i, source) for i, source in enumerate(sources)]


@dataclass
class Reply:
    """One reply of a stream, and what the engine's token log says about it."""

    stream: int
    source: str
    request_id: str
    draw_bytes: int
    tokens: int = 0
    started: float = 0.0
    ended: float = 0.0
    first_token_s: float | None = None
    error: str = ""
    #: The reply ended while the cell was open, so every stream ran beside it.
    counted: bool = True
    #: From the token log; ``rows`` is None when the log was not read.
    rows: int | None = None
    fallback: int = 0
    devices: dict[str, int] = field(default_factory=dict)
    draw_sizes: list[int] = field(default_factory=list)
    first_ns: int = 0
    last_ns: int = 0
    gaps_ms: list[float] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return self.ended - self.started

    def as_json(self) -> dict[str, object]:
        out = asdict(self)
        out["gap_ms"] = spread(out.pop("gaps_ms"))
        return out


#: ``send(stream, draw_bytes, k) -> Reply``: the stream's k-th reply, start to end.
Send = Callable[[Stream, int, int], Reply]


def read_token_log(path: Path, reply: Reply) -> None:
    """Fill *reply* from its token log: rows, fallback tokens, devices, time between tokens."""
    stamps: list[int] = []
    devices: Counter[str] = Counter()
    sizes: set[int] = set()
    fallback = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line still being written
            if "event" in row or "token_index" not in row:
                continue
            stamps.append(int(row.get("timestamp_ns") or 0))
            if row.get("entropy_is_fallback"):
                fallback += 1
            devices[str(row.get("entropy_device") or "")] += 1
            if row.get("sample_count") is not None:
                sizes.add(int(row["sample_count"]))
    reply.rows = len(stamps)
    reply.fallback = fallback
    reply.devices = dict(devices)
    reply.draw_sizes = sorted(sizes)
    if stamps:
        reply.first_ns, reply.last_ns = stamps[0], stamps[-1]
        reply.gaps_ms = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:], strict=False)]


def run_cell(
    send: Send,
    mix: Mix,
    draw_bytes: int,
    *,
    seconds: float,
    min_card_tokens: int = 0,
    clock: Callable[[], float] = time.time,
    pause: Callable[[float], None] = time.sleep,
    max_errors: int = 5,
) -> tuple[list[Reply], float]:
    """Run every stream of *mix* until the cell closes; ``(replies, start)``.

    The cell closes when *seconds* have passed and every card stream has
    *min_card_tokens*, or when a stream failed *max_errors* times in a row.
    Each stream then finishes the reply it is in; such a reply is kept but
    not counted, because it ran beside fewer streams than the mix has.
    """
    streams = mix.streams()
    replies: list[Reply] = []
    tokens = dict.fromkeys((s.index for s in streams), 0)
    lock = threading.Lock()
    closed = threading.Event()
    start = clock()

    def enough() -> bool:
        return clock() - start >= seconds and all(
            tokens[s.index] >= min_card_tokens for s in streams if s.source == CARDS
        )

    def work(stream: Stream) -> None:
        failures = 0
        k = 0
        while not closed.is_set():
            reply = send(stream, draw_bytes, k)
            k += 1
            failures = failures + 1 if reply.error else 0
            with lock:
                reply.counted = not closed.is_set() and not reply.error
                if reply.counted:
                    tokens[stream.index] += reply.tokens
                replies.append(reply)
                if failures >= max_errors or enough():
                    closed.set()
            if reply.error and not closed.is_set():
                pause(1.0)

    threads = [threading.Thread(target=work, args=(s,)) for s in streams]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return replies, start


def card_peaks(replies: Sequence[Reply]) -> dict[str, int]:
    """Per card, the most card replies it served at the same time.

    A reply is on a card from its first token to its last; the stamps are the
    engine's own monotonic clock. A reply that ends at the instant another
    starts does not overlap it.
    """
    events: dict[str, list[tuple[int, int]]] = {}
    for r in replies:
        if r.source != CARDS or not r.rows:
            continue
        for device in r.devices:
            if device:
                events.setdefault(device, []).extend([(r.first_ns, 1), (r.last_ns, -1)])
    peaks = {}
    for device, changes in events.items():
        level = peak = 0
        for _, change in sorted(changes):  # at one instant an end sorts before a start
            level += change
            peak = max(peak, level)
        peaks[device] = peak
    return dict(sorted(peaks.items()))


def card_share(mix: Mix, cards: Sequence[str]) -> int:
    """The most replies a card should hold at once when the mix is spread evenly."""
    return -(-mix.cards // max(1, len(cards)))


def off_card(reply: Reply, cards: Sequence[str]) -> bool:
    """A card reply whose tokens were not all served by one card of *cards*."""
    if reply.source != CARDS:
        return False
    return len(reply.devices) != 1 or not set(reply.devices) <= set(cards)


def source_figures(replies: Sequence[Reply], start: float) -> dict[str, object]:
    """Tokens per second of the streams of one source, from their counted replies."""
    counted = [r for r in replies if r.counted]
    tokens: Counter[int] = Counter()
    ends: dict[int, float] = {}
    for r in counted:
        tokens[r.stream] += r.tokens
        ends[r.stream] = max(ends.get(r.stream, start), r.ended)
    rates = [
        tokens[s] / (ends[s] - start) if ends.get(s, start) > start else 0.0
        for s in sorted({r.stream for r in replies})
    ]
    return {
        "streams": len(rates),
        "replies": len(counted),
        "tokens": sum(tokens.values()),
        "tokens_min_per_stream": min(tokens.values(), default=0),
        "tokens_per_s_per_stream": statistics.fmean(rates) if rates else 0.0,
        "tokens_per_s_slowest_stream": min(rates, default=0.0),
        "tokens_per_s_total": sum(rates),
        "first_token_s": spread([r.first_token_s for r in counted if r.first_token_s is not None]),
        "gap_ms": spread([g for r in counted for g in r.gaps_ms]),
        "fallback_tokens": sum(r.fallback for r in replies),
        "devices": dict(sum((Counter(r.devices) for r in replies), Counter())),
    }


def windows(replies: Sequence[Reply], start: float, window_s: float) -> list[dict[str, object]]:
    """The cell in windows of *window_s*: a reply belongs to the window it ended in.

    Tokens per second here are those of a stream while it generates (its
    replies' tokens over their seconds), so a window can be compared with
    the next without the replies that straddle its edges.
    """
    out = []
    last = max((r.ended for r in replies), default=start)
    for w in range(int((last - start) // window_s) + 1):
        lo = start + w * window_s
        row: dict[str, object] = {"from_s": w * window_s}
        for source in (CARDS, CONTROL):
            part = [r for r in replies if r.source == source and lo <= r.ended < lo + window_s]
            busy = sum(r.seconds for r in part if not r.error)
            row[source] = {
                "replies": len(part),
                "tokens_per_s_per_stream": sum(r.tokens for r in part) / busy if busy > 0 else None,
                "gap_ms": spread([g for r in part for g in r.gaps_ms]),
                "fallback_tokens": sum(r.fallback for r in part),
                "errors": sum(1 for r in part if r.error),
            }
        out.append(row)
    return out


def summarise_cell(
    replies: Sequence[Reply],
    mix: Mix,
    draw_bytes: int,
    start: float,
    *,
    cards: Sequence[str] = DEFAULT_CARDS,
    margin: float = DEFAULT_MARGIN,
    window_s: float = 0.0,
) -> dict[str, object]:
    """What a cell measured, and whether it is sound (see the module text).

    ``passed`` is the cell's own verdict here; :func:`compare_with_smallest_draw`
    adds the comparison with the same mix at the smallest draw size.
    """
    figures = {
        source: source_figures([r for r in replies if r.source == source], start)
        for source in (CARDS, CONTROL)
        if any(r.source == source for r in replies)
    }
    card_rate = figures.get(CARDS, {}).get("tokens_per_s_per_stream")
    control_rate = figures.get(CONTROL, {}).get("tokens_per_s_per_stream")
    ratio = card_rate / control_rate if card_rate is not None and control_rate else None
    peaks, share = card_peaks(replies), card_share(mix, cards)
    problems = {
        "errors": sum(1 for r in replies if r.error),
        "logs_not_read": sum(1 for r in replies if not r.error and r.rows is None),
        "fallback_tokens": sum(r.fallback for r in replies),
        "replies_off_one_card": sum(1 for r in replies if r.rows and off_card(r, cards)),
        "cards_over_their_share": sum(1 for peak in peaks.values() if peak > share),
        "wrong_draw_size": sum(1 for r in replies if r.rows and r.draw_sizes != [draw_bytes]),
    }
    total = sum(f["tokens_per_s_total"] for f in figures.values())
    sound = not any(problems.values()) and (ratio is None or ratio >= 1.0 - margin)
    cell: dict[str, object] = {
        "mix": str(mix),
        "draw_bytes": draw_bytes,
        "seconds": max((r.ended for r in replies if r.counted), default=start) - start,
        **figures,
        "tokens_per_s_total": total,
        "tokens_per_s_per_stream": total / (mix.cards + mix.control),
        "cards_over_control": ratio,
        "problems": problems,
        "card_replies_at_once": {"share": share, "most": peaks},
        "error_examples": sorted({r.error for r in replies if r.error})[:5],
        "sound": sound,
        "passed": sound,
    }
    if window_s > 0:
        cell["windows"] = windows(replies, start, window_s)
    return cell


def compare_with_smallest_draw(
    cells: Sequence[dict[str, object]], *, margin: float = DEFAULT_MARGIN
) -> None:
    """Hold every cell against the cell of its mix at the smallest draw size.

    Sets ``over_smallest_draw``, the tokens per second of a stream over those
    of the same mix at ``smallest_draw_bytes``, and ``passed``: the cell is
    sound and that ratio is within *margin* of 1. A slow draw slows every
    stream of an engine's batch alike, so this is the comparison that shows
    what a draw size costs. Works on the cells of a stored record too.
    """
    smallest: dict[str, dict[str, object]] = {}
    for cell in cells:
        mix = str(cell["mix"])
        if mix not in smallest or cell["draw_bytes"] < smallest[mix]["draw_bytes"]:
            smallest[mix] = cell
    for cell in cells:
        base = smallest[str(cell["mix"])]
        base_rate = base["tokens_per_s_per_stream"]
        ratio = cell["tokens_per_s_per_stream"] / base_rate if base_rate else None
        cell["smallest_draw_bytes"] = base["draw_bytes"]
        cell["over_smallest_draw"] = ratio
        cell["passed"] = bool(cell["sound"]) and (ratio is None or ratio >= 1.0 - margin)


def largest_passing(cells: Sequence[Mapping[str, object]]) -> dict[str, int | None]:
    """Per mix, the largest draw size whose cell passed (None when none did)."""
    out: dict[str, int | None] = {}
    for cell in cells:
        mix, n = str(cell["mix"]), int(cell["draw_bytes"])
        best = out.setdefault(mix, None)
        if cell["passed"] and (best is None or n > best):
            out[mix] = n
    return out


# ── the engine ───────────────────────────────────────────────────────────────


def http_json(url: str, *, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


def stream_chat(url: str, body: dict, *, timeout: float = 3600.0) -> tuple[int, float | None]:
    """Send a streamed chat completion; ``(completion tokens, time of the first chunk)``."""
    request = urllib.request.Request(  # noqa: S310
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    tokens, first = 0, None
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        for raw in response:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            chunk = json.loads(payload)
            if first is None and chunk.get("choices"):
                first = time.time()
            if chunk.get("usage"):
                tokens = int(chunk["usage"].get("completion_tokens") or tokens)
    return tokens, first


def request_body(
    stream: Stream,
    draw_bytes: int,
    k: int,
    request_id: str,
    *,
    model: str,
    prompts: Sequence[str],
    max_tokens: int,
    discard_bits: int,
    key: str = DEFAULT_KEY,
    preset: str = "creative_sampling",
    top_logprobs: int = 20,
    thinking: bool = False,
) -> dict[str, object]:
    """The chat completion a study sends for one sample (qr-llm-evals ``build_request_body``)."""
    xargs: dict[str, object] = {
        "qr_entropy_source_type": SOURCE_TYPES[stream.source],
        "qr_preset": preset,
        **AMPLIFIER_PINS,
        "qr_sample_count": draw_bytes,
        "qr_conditioning_mode": "aes128",
        "qr_conditioning_key": key,
        "qr_conditioning_discard_bits": discard_bits,
        "qr_token_log": True,
        "qr_request_id": request_id,
        "qr_request_class": "research",
    }
    if stream.source == CONTROL:
        xargs["qr_seed"] = 1 + stream.index * 100_003 + k
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompts[(stream.index + k) % len(prompts)]}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "request_id": request_id,
        "vllm_xargs": xargs,
        "priority": 0,
    }


def engine_send(
    engine: str, token_log_dir: Path | None, *, log_wait_s: float = 5.0, **body_options: object
) -> Send:
    """A :data:`Send` over the engine's chat completions endpoint."""
    run = uuid.uuid4().hex[:8]

    def send(stream: Stream, draw_bytes: int, k: int) -> Reply:
        rid = f"throughput-{run}-{draw_bytes}-s{stream.index}-{k}"
        reply = Reply(stream.index, stream.source, rid, draw_bytes, started=time.time())
        try:
            reply.tokens, first = stream_chat(
                f"{engine}/v1/chat/completions",
                request_body(stream, draw_bytes, k, rid, **body_options),
            )
        except urllib.error.HTTPError as exc:
            reply.error = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}"
        except (OSError, ValueError) as exc:
            reply.error = f"{type(exc).__name__}: {exc}"[:300]
        else:
            reply.first_token_s = None if first is None else first - reply.started
        reply.ended = time.time()
        if token_log_dir is not None and not reply.error:
            path = token_log_dir / f"{rid}.jsonl"
            deadline = time.time() + log_wait_s
            while True:  # the engine may still be writing the last rows
                if path.exists():
                    read_token_log(path, reply)
                if (reply.rows or 0) >= reply.tokens or time.time() >= deadline:
                    break
                time.sleep(0.2)
        return reply

    return send


def running_requests(engine: str) -> float | None:
    """``vllm:num_requests_running`` from the engine's Prometheus metrics, if it has one."""
    try:
        with urllib.request.urlopen(f"{engine}/metrics", timeout=10) as response:  # noqa: S310
            text = response.read().decode("utf-8")
    except OSError:
        return None
    total = None
    for line in text.splitlines():
        if line.startswith("vllm:num_requests_running"):
            total = (total or 0.0) + float(line.rsplit(" ", 1)[1])
    return total


def entropy_health(engine: str) -> dict[str, object] | None:
    """The engine's own account of its draws: fallback counts and the wait for entropy."""
    try:
        health = http_json(f"{engine}/health/entropy")
    except (OSError, ValueError):
        return None
    perf = health.get("perf") or {}
    stages = perf.get("stage_ms") or {}
    return {
        "fallback_count": health.get("fallback_count"),
        "fallback_tokens_total": perf.get("fallback_tokens_total"),
        "tokens_total": perf.get("tokens_total"),
        "entropy_wait_ms": stages.get("entropy_wait"),
        "total_ms": stages.get("total"),
    }


class EngineWatch:
    """Samples the engine while a cell runs: running requests, and its entropy health."""

    def __init__(self, engine: str, *, interval_s: float = 1.0, health_every: int = 30) -> None:
        self.engine = engine
        self.interval_s = interval_s
        self.health_every = health_every
        self.running: list[float] = []
        self.health: list[dict[str, object]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        start = time.time()
        tick = 0
        while not self._stop.wait(self.interval_s):
            value = running_requests(self.engine)
            if value is not None:
                self.running.append(value)
            tick += 1
            if tick % self.health_every == 0:
                health = entropy_health(self.engine)
                if health is not None:
                    self.health.append({"at_s": round(time.time() - start, 1), **health})

    def __enter__(self) -> EngineWatch:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=15)


def other_traffic_note(before: float | None, during: Sequence[float], own_max: int) -> str:
    """The "something else was generating" note of the record ("" when nothing was)."""
    if before is None and not during:
        return "the engine's metrics were not readable: other traffic could not be ruled out"
    notes = []
    if before:
        notes.append(f"{before:g} requests were running before the check started")
    if during and max(during) > own_max:
        notes.append(
            f"up to {max(during):g} requests were running while the check ran at most "
            f"{own_max} of its own"
        )
    return "; ".join(notes)


# ── the records ──────────────────────────────────────────────────────────────


def git_commit() -> str:
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def record_header(
    kind: str,
    now: datetime.datetime,
    *,
    discard_bits: int,
    key: str = DEFAULT_KEY,
    server_config: Path | None = None,
    **facts: object,
) -> dict[str, object]:
    """What every record starts with: when, which tool, which server config and conditioning."""
    return {
        "kind": kind,
        "utc": now.isoformat(timespec="seconds"),
        "tool_commit": git_commit(),
        "server_config_sha256": (
            hashlib.sha256(server_config.read_bytes()).hexdigest() if server_config else None
        ),
        "conditioning": f"aes128;{key};{discard_bits}",
        "bytes_kept_per_block": kept_bytes(discard_bits),
        **facts,
    }


def write_record(record: Mapping[str, object], path: Path) -> Path:
    """Write *record* whole: to a temporary file first, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)
    return path


def record_path(out_dir: Path, kind: str, now: datetime.datetime) -> Path:
    return out_dir / f"throughput_{kind}_{now.strftime('%Y%m%dT%H%M%SZ')}.json"


def read_line(row: Mapping[str, object]) -> str:
    """One printed line of a ``reads`` row: median/p95/p99/largest per reader."""
    parts = []
    for name, figures in row["readers"].items():
        lat = figures["latency_ms"]
        text = (
            f"{name} no answer"
            if lat is None
            else f"{name} {lat['median']:.2f}/{lat['p95']:.2f}/{lat['p99']:.2f}/{lat['max']:.2f} ms"
        )
        parts.append(text + (f", errors {figures['errors']}" if figures["errors"] else ""))
    return f"  {row['draw_bytes']:>8} {row['mode']:<6} {row['layout']:<12} " + "; ".join(parts)


def cell_line(cell: Mapping[str, object]) -> str:
    """One printed line of a ``streams`` cell."""
    parts = [
        f"{source} {cell[source]['tokens_per_s_per_stream']:.2f} tok/s per stream"
        for source in (CARDS, CONTROL)
        if source in cell
    ]
    ratio, over = cell["cards_over_control"], cell.get("over_smallest_draw")
    bad = {k: v for k, v in cell["problems"].items() if v}
    return (
        f"  {cell['mix']:>5} at {cell['draw_bytes']:>7} bytes: "
        + ", ".join(parts)
        + f", total {cell['tokens_per_s_total']:.1f} tok/s"
        + (f", cards/control {ratio:.3f}" if ratio is not None else "")
        + (f", over {cell['smallest_draw_bytes']} bytes {over:.3f}" if over is not None else "")
        + (" pass" if cell["passed"] else f" FAIL {bad or ''}")
    )


# ── the two commands ─────────────────────────────────────────────────────────


def run_reads(args: argparse.Namespace) -> Path:
    card_key = os.environ.get("QBERT0G_API_KEY", "")
    control_key = os.environ.get("QBERT0G_CONTROL_KEY", "")
    if not card_key:
        raise SystemExit("QBERT0G_API_KEY (the key of the cards' pool) is not set")
    sizes = check_draw_sizes(args.draw_bytes, args.discard_bits)
    common = {"header": args.header, "discard_bits": args.discard_bits, "key": args.key}
    readers = {c: grpc_reader(args.address, card_key, device=c, **common) for c in args.cards}
    if control_key:
        readers[CONTROL] = grpc_reader(args.address, control_key, seed=1, **common)

    now = datetime.datetime.now(datetime.UTC)
    path = record_path(args.out, "reads", now)
    record = record_header(
        "reads",
        now,
        discard_bits=args.discard_bits,
        key=args.key,
        server_config=args.server_config,
        reads_per_figure=args.reads,
        rate_hz=args.rate,
        budget_ms=args.budget_ms,
        engine_requests_running_before=running_requests(args.engine) if args.engine else None,
        rows=[],
    )

    def on_row(row: dict) -> None:
        record["rows"].append(row)
        write_record(record, path)
        print(read_line(row), flush=True)

    print(f"reads ({record['conditioning']}; median/p95/p99/largest)", flush=True)
    measure_reads(
        lambda name, n, conditioned: readers[name](n, conditioned),
        args.cards,
        sizes,
        control=bool(control_key),
        count=args.reads,
        rate_hz=args.rate,
        discard_bits=args.discard_bits,
        budget_ms=args.budget_ms,
        readers_per_card=args.readers_per_card,
        on_row=on_row,
    )
    print(f"record: {path}")
    return path


def run_streams(args: argparse.Namespace) -> Path:
    mixes = [Mix.parse(text) for text in args.mix]
    sizes = check_draw_sizes(args.draw_bytes, args.discard_bits)
    send = engine_send(
        args.engine,
        args.token_log_dir,
        model=args.model,
        prompts=args.prompt or PROMPTS,
        max_tokens=args.max_tokens,
        discard_bits=args.discard_bits,
        key=args.key,
        preset=args.preset,
        top_logprobs=args.top_logprobs,
        thinking=args.thinking,
    )
    now = datetime.datetime.now(datetime.UTC)
    path = record_path(args.out, "streams", now)
    replies_path = path.with_suffix(".replies.jsonl")
    try:
        engine_version = str(http_json(f"{args.engine}/version").get("version", "unknown"))
    except (OSError, ValueError):
        engine_version = "unknown"
    record = record_header(
        "streams",
        now,
        discard_bits=args.discard_bits,
        key=args.key,
        server_config=args.server_config,
        engine_version=engine_version,
        qr_sampler_version=args.qr_sampler_version,
        sources=SOURCE_TYPES,
        cards=list(args.cards),
        margin=args.margin,
        max_tokens=args.max_tokens,
        preset=args.preset,
        seconds_per_cell=args.seconds,
        min_card_tokens=args.min_card_tokens,
        replies_file=replies_path.name,
        cells=[],
        largest_passing_draw={},
        other_traffic="",
    )
    notes: list[str] = []
    print(f"streams ({record['conditioning']})", flush=True)
    for mix in mixes:
        for n in sizes:
            before, health_before = running_requests(args.engine), entropy_health(args.engine)
            with EngineWatch(args.engine) as watch:
                replies, start = run_cell(
                    send, mix, n, seconds=args.seconds, min_card_tokens=args.min_card_tokens
                )
            cell = summarise_cell(
                replies, mix, n, start, cards=args.cards, margin=args.margin, window_s=args.window_s
            )
            cell["engine_before"], cell["engine_after"] = health_before, entropy_health(args.engine)
            cell["engine_during"] = watch.health
            note = other_traffic_note(before, watch.running, mix.cards + mix.control)
            if note:
                notes.append(f"{mix} at {n}: {note}")
            record["cells"].append(cell)
            compare_with_smallest_draw(record["cells"], margin=args.margin)
            record["largest_passing_draw"] = largest_passing(record["cells"])
            record["other_traffic"] = "; ".join(notes)
            write_record(record, path)
            with replies_path.open("a", encoding="utf-8") as handle:
                for reply in replies:
                    handle.write(json.dumps({"mix": str(mix), **reply.as_json()}) + "\n")
            print(cell_line(cell), flush=True)
            time.sleep(args.pause_s)
    for mix, n in record["largest_passing_draw"].items():
        print(f"largest passing draw at {mix}: {n}")
    if record["other_traffic"]:
        print(f"NOTE: {record['other_traffic']}")
    print(f"record: {path}")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--draw-bytes", type=int, nargs="+", default=[STANDARD_DRAW])
        sub.add_argument("--discard-bits", type=int, default=DEFAULT_DISCARD_BITS)
        sub.add_argument("--key", default=DEFAULT_KEY, help="the conditioning key, 32 hex digits")
        sub.add_argument("--cards", nargs="+", default=list(DEFAULT_CARDS))
        sub.add_argument(
            "--server-config",
            type=Path,
            default=None,
            help="the daemon's config file; its SHA-256 goes into the record",
        )
        sub.add_argument("--out", type=Path, default=Path("."))

    reads = commands.add_parser("reads", help="draw latency directly against the daemon")
    common(reads)
    reads.add_argument("--address", default="unix:///run/qbert0g/qbert0g.sock")
    reads.add_argument("--header", default="api-key")
    reads.add_argument("--reads", type=int, default=300, help="draws per reader and figure")
    reads.add_argument(
        "--rate",
        type=float,
        default=15.0,
        help="draws per second and reader; 0 sends as fast as it is answered",
    )
    reads.add_argument(
        "--budget-ms",
        type=float,
        default=None,
        help="mark the rows whose slowest 99th percentile is within this",
    )
    reads.add_argument(
        "--readers-per-card",
        type=int,
        nargs="+",
        default=[1],
        help="also read with this many readers on every card at once (for example 2 3 4)",
    )
    reads.add_argument("--engine", default="", help="the engine's base URL, to note its traffic")
    reads.set_defaults(run=run_reads)

    streams = commands.add_parser("streams", help="mixes of card and control replies")
    common(streams)
    streams.add_argument("--engine", required=True, help="the engine's base URL")
    streams.add_argument("--model", required=True)
    streams.add_argument("--mix", nargs="+", required=True, help="q+c, for example 2+3 or 0+4")
    streams.add_argument("--seconds", type=float, default=300.0, help="length of a cell")
    streams.add_argument(
        "--min-card-tokens",
        type=int,
        default=0,
        help="keep a cell open until every card stream has this many tokens",
    )
    streams.add_argument("--max-tokens", type=int, default=700)
    streams.add_argument("--thinking", action="store_true")
    streams.add_argument("--preset", default="creative_sampling")
    streams.add_argument("--top-logprobs", type=int, default=20)
    streams.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    streams.add_argument(
        "--window-s",
        type=float,
        default=0.0,
        help="also report each cell in windows of this many seconds",
    )
    streams.add_argument("--pause-s", type=float, default=6.0, help="between two cells")
    streams.add_argument(
        "--token-log-dir",
        type=Path,
        default=None,
        help="the engine's QR_TOKEN_LOG_DIR; without it no cell can pass",
    )
    streams.add_argument(
        "--qr-sampler-version",
        default="unknown",
        help="the engine's qr-sampler version, for the record",
    )
    streams.add_argument("--prompt", action="append", default=None)
    streams.set_defaults(run=run_streams)
    return parser


def main(argv: list[str] | None = None) -> Path:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    main()
