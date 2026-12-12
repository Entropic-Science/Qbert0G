#!/usr/bin/env python
"""Do the cards limit the engine? The throughput check (spec 11, R42-R45).

NOT part of the server import graph: a standalone operator tool. It talks
to the daemon over gRPC and to the engine's OpenAI endpoint with the
standard library's HTTP client, so Qbert0G gains no dependency.

It measures:

1. directly against the daemon, per card and for the pool: the latency of
   one standard read (median, 95th and 99th percentile), raw and
   conditioned, and the bytes per second;
2. through the engine: the same prompts with a fixed token limit, generated
   at concurrency 1, 2, ... up to ``--max-concurrency``, once with entropy
   from the cards (``qr_entropy_source_type: quantum_grpc``) and once from
   the server's uniform PRNG control over the same route
   (``qbert_prng_uniform`` with a seed). Everything else in the two
   envelopes is equal. The cards pass at a concurrency when their tokens per
   second are within the margin (default 5%) of the control's;
3. at the concurrency a study will use (``--study-concurrency``), the same
   comparison over a grid of draw sizes that are whole numbers of AES blocks.
   The largest that passes is reported: it says whether the amplification
   could be higher or must be lower.

It reads the engine's ``/metrics`` before and during the run and says so in
the record if requests other than its own were running: the check is meant
to run while nothing else is generating.

Its record is ``throughput_<UTC>.json`` (see :func:`build_record`). The
measuring functions take the "generate at concurrency c" callables of the
two sources as arguments, so they are tested with doubles.

Usage:
    QBERT0G_API_KEY=... python scripts/throughput_check.py \\
        --engine http://127.0.0.1:8000 --model qwen \\
        --server-config /etc/qthought/qbert0g.config.yaml \\
        --cards dragonfly-0 dragonfly-1 --pool dragonfly \\
        --max-concurrency 16 --study-concurrency 4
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
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

STANDARD_DRAW = 4_800
DEFAULT_KEY = "0" * 32
DEFAULT_DISCARD_BITS = 80
AES_BLOCK_BYTES = 16
DEFAULT_MARGIN = 0.05

#: The two sources of the engine comparison (qr-sampler entropy source types).
CARDS = "quantum_grpc"
CONTROL = "qbert_prng_uniform"


@dataclass(frozen=True)
class Generation:
    """What one "generate at concurrency c" call produced."""

    tokens: int
    seconds: float

    @property
    def tokens_per_s(self) -> float:
        return self.tokens / self.seconds if self.seconds > 0 else 0.0


#: ``generate(concurrency, draw_bytes) -> Generation`` for one source.
Generate = Callable[[int, int], Generation]


def kept_bytes(discard_bits: int = DEFAULT_DISCARD_BITS) -> int:
    return (AES_BLOCK_BYTES * 8 - discard_bits) // 8


def raw_bytes(draw_bytes: int, discard_bits: int = DEFAULT_DISCARD_BITS) -> int:
    kept = kept_bytes(discard_bits)
    return -(-draw_bytes // kept) * AES_BLOCK_BYTES


def passes(cards: Generation, control: Generation, margin: float) -> bool:
    """The cards are not the bottleneck: within *margin* of the control's tokens per second."""
    return cards.tokens_per_s >= (1.0 - margin) * control.tokens_per_s


def compare_concurrency(
    generate_cards: Generate,
    generate_control: Generate,
    concurrencies: Sequence[int],
    *,
    draw_bytes: int = STANDARD_DRAW,
    margin: float = DEFAULT_MARGIN,
) -> dict[str, object]:
    """Tokens per second on both sources at each concurrency, and the highest that passes.

    The highest passing concurrency is the last of an unbroken run of passes
    from the lowest concurrency up.
    """
    rows: list[dict[str, object]] = []
    highest: int | None = None
    broken = False
    for c in concurrencies:
        cards = generate_cards(c, draw_bytes)
        control = generate_control(c, draw_bytes)
        ok = passes(cards, control, margin)
        rows.append(
            {
                "concurrency": c,
                "cards_tokens_per_s": cards.tokens_per_s,
                "control_tokens_per_s": control.tokens_per_s,
                "ratio": cards.tokens_per_s / control.tokens_per_s
                if control.tokens_per_s
                else None,
                "passed": ok,
            }
        )
        if ok and not broken:
            highest = c
        elif not ok:
            broken = True
    return {
        "draw_bytes": draw_bytes,
        "margin": margin,
        "rows": rows,
        "highest_passing_concurrency": highest,
    }


def draw_size_grid(
    smallest: int, largest: int, *, steps: int = 8, discard_bits: int = DEFAULT_DISCARD_BITS
) -> list[int]:
    """Draw sizes from *smallest* to *largest*, each a whole number of AES blocks."""
    kept = kept_bytes(discard_bits)
    lo, hi = -(-smallest // kept), largest // kept
    if hi < lo:
        raise ValueError("the grid holds no whole number of blocks")
    if steps < 2 or hi == lo:
        return [lo * kept]
    ratio = (hi / lo) ** (1.0 / (steps - 1))
    blocks = sorted({max(lo, min(hi, round(lo * ratio**i))) for i in range(steps)})
    return [b * kept for b in blocks]


def largest_passing_draw(
    generate_cards: Generate,
    generate_control: Generate,
    concurrency: int,
    draw_sizes: Sequence[int],
    *,
    margin: float = DEFAULT_MARGIN,
) -> dict[str, object]:
    """At the study's concurrency, the comparison over *draw_sizes*; the largest that passes."""
    rows: list[dict[str, object]] = []
    for n in sorted(draw_sizes):
        cards = generate_cards(concurrency, n)
        control = generate_control(concurrency, n)
        rows.append(
            {
                "draw_bytes": n,
                "raw_bytes": raw_bytes(n),
                "cards_tokens_per_s": cards.tokens_per_s,
                "control_tokens_per_s": control.tokens_per_s,
                "passed": passes(cards, control, margin),
            }
        )
    passing = [r["draw_bytes"] for r in rows if r["passed"]]
    return {
        "concurrency": concurrency,
        "margin": margin,
        "rows": rows,
        "largest_passing_draw": max(passing) if passing else None,
    }


# ── direct reads against the daemon ──────────────────────────────────────────


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]



def measure_reads(
    read: Callable[[int], int], count: int, *, concurrency: int = 1
) -> dict[str, object]:
    """Latency of *count* reads and the bytes per second; ``read(i)`` returns bytes read."""
    latencies: list[float] = []
    lock = threading.Lock()
    total = 0

    def one(i: int) -> None:
        nonlocal total
        t0 = time.perf_counter()
        got = read(i)
        elapsed = time.perf_counter() - t0
        with lock:
            latencies.append(elapsed)
            total += got

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, range(count)))
    wall = time.perf_counter() - start
    return {
        "reads": count,
        "concurrency": concurrency,
        "latency_s": {
            "median": statistics.median(latencies),
            "p95": percentile(latencies, 0.95),
            "p99": percentile(latencies, 0.99),
        },
        "bytes": total,
        "bytes_per_s": total / wall if wall > 0 else 0.0,
    }


def grpc_read(address: str, api_key: str, *, header: str = "api-key") -> Callable[..., int]:
    """``read(n, device="", conditioned=False, reply_id="") -> bytes served``."""
    import grpc

    from qbert0g.proto import entropy_service_pb2, entropy_service_pb2_grpc

    channel = grpc.insecure_channel(address)
    stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)

    def read(n: int, device: str = "", conditioned: bool = False, reply_id: str = "") -> int:
        metadata = [(header, api_key)]
        if conditioned:
            metadata += [
                ("qr-conditioning", "aes128"),
                ("qr-conditioning-key", DEFAULT_KEY),
                ("qr-conditioning-discard-bits", str(DEFAULT_DISCARD_BITS)),
            ]
        response = stub.GetEntropy(
            entropy_service_pb2.EntropyRequest(bytes_needed=n, device=device, reply_id=reply_id),
            metadata=tuple(metadata),
        )
        return len(response.data)

    return read


def daemon_figures(
    read: Callable[..., int], cards: Sequence[str], *, count: int, draw_bytes: int
) -> dict[str, object]:
    """Per card (pinned) and for the pool (one new reply per read, one read per card at once)."""
    figures: dict[str, object] = {}
    for card in cards:
        figures[card] = {
            "raw": measure_reads(lambda i, c=card: read(draw_bytes, device=c), count),
            "conditioned": measure_reads(
                lambda i, c=card: read(draw_bytes, device=c, conditioned=True), count
            ),
        }
    if len(cards) > 1:
        figures["pool"] = {
            mode: measure_reads(
                lambda i, cond=(mode == "conditioned"): read(
                    draw_bytes, conditioned=cond, reply_id=f"throughput-{uuid.uuid4()}"
                ),
                count,
                concurrency=len(cards),
            )
            for mode in ("raw", "conditioned")
        }
    return figures


# ── the engine ───────────────────────────────────────────────────────────────


def http_json(url: str, body: dict | None = None, *, timeout: float = 600.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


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


def engine_generate(
    engine: str,
    model: str,
    prompts: Sequence[str],
    source: str,
    *,
    max_tokens: int,
    seed: int = 1,
) -> Generate:
    """A :data:`Generate` over the engine's OpenAI completions endpoint."""

    def generate(concurrency: int, draw_bytes: int) -> Generation:
        def one(i: int) -> int:
            xargs = {
                "qr_entropy_source_type": source,
                "qr_sample_count": draw_bytes,
                "qr_conditioning_mode": "aes128",
                "qr_conditioning_key": DEFAULT_KEY,
                "qr_conditioning_discard_bits": DEFAULT_DISCARD_BITS,
                "qr_request_id": f"throughput-{uuid.uuid4()}",
            }
            if source == CONTROL:
                xargs["qr_seed"] = seed + i
            body = {
                "model": model,
                "prompt": prompts[i % len(prompts)],
                "max_tokens": max_tokens,
                "temperature": 1.0,
                "ignore_eos": True,
                "vllm_xargs": xargs,
            }
            response = http_json(f"{engine}/v1/completions", body)
            return int(response["usage"]["completion_tokens"])

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            tokens = sum(pool.map(one, range(concurrency)))
        return Generation(tokens=tokens, seconds=time.perf_counter() - start)

    return generate


class MetricsWatch:
    """Samples the engine's running requests while the check runs."""

    def __init__(self, engine: str, interval_s: float = 1.0) -> None:
        self.engine = engine
        self.interval_s = interval_s
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            value = running_requests(self.engine)
            if value is not None:
                self.samples.append(value)

    def __enter__(self) -> MetricsWatch:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def other_traffic_note(before: float | None, during: list[float], own_max: int) -> str:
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


# ── the record ───────────────────────────────────────────────────────────────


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


def build_record(
    *,
    concurrency: dict,
    draw_sizes: dict,
    daemon: dict | None,
    server_config_sha256: str,
    qr_sampler_version: str,
    engine_version: str,
    other_traffic: str,
    now: datetime.datetime,
    draw_bytes: int = STANDARD_DRAW,
) -> dict[str, object]:
    return {
        "utc": now.isoformat(timespec="seconds"),
        "qbert0g_commit": git_commit(),
        "qr_sampler_version": qr_sampler_version,
        "engine_version": engine_version,
        "server_config_sha256": server_config_sha256,
        "conditioning": f"aes128;{DEFAULT_KEY};{DEFAULT_DISCARD_BITS}",
        "draw_bytes": draw_bytes,
        "raw_bytes": raw_bytes(draw_bytes),
        "sources": {"cards": CARDS, "control": CONTROL},
        "daemon_reads": daemon,
        "concurrency": concurrency,
        "highest_passing_concurrency": concurrency["highest_passing_concurrency"],
        "draw_sizes": draw_sizes,
        "largest_passing_draw": draw_sizes["largest_passing_draw"],
        "other_traffic": other_traffic,
    }


def write_record(record: dict, out_dir: Path, now: datetime.datetime) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"throughput_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def summary(record: dict) -> str:
    lines = [f"throughput check {record['utc']} ({record['conditioning']}, "
             f"{record['draw_bytes']} bytes per draw)"]
    for row in record["concurrency"]["rows"]:
        lines.append(
            f"  c={row['concurrency']:>3}: cards {row['cards_tokens_per_s']:.1f} tok/s, "
            f"control {row['control_tokens_per_s']:.1f} tok/s "
            f"{'pass' if row['passed'] else 'FAIL'}"
        )
    lines.append(f"highest passing concurrency: {record['highest_passing_concurrency']}")
    lines.append(
        f"largest passing draw at c={record['draw_sizes']['concurrency']}: "
        f"{record['largest_passing_draw']}"
    )
    if record["other_traffic"]:
        lines.append(f"NOTE: {record['other_traffic']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--engine", required=True, help="the engine's base URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--address", default="unix:///run/qbert0g/qbert0g.sock")
    parser.add_argument("--header", default="api-key")
    parser.add_argument("--server-config", type=Path, required=True)
    parser.add_argument("--cards", nargs="*", default=["dragonfly-0", "dragonfly-1"])
    parser.add_argument("--reads", type=int, default=200, help="direct reads per figure")
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--study-concurrency", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--smallest-draw", type=int, default=1_200)
    parser.add_argument("--largest-draw", type=int, default=19_200)
    parser.add_argument("--qr-sampler-version", default="unknown",
                        help="the engine's qr-sampler version (the engine does not report it)")
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)

    prompts = args.prompt or ["Write a short story about a lighthouse keeper."]
    now = datetime.datetime.now(datetime.UTC)
    before = running_requests(args.engine)
    try:
        engine_version = str(http_json(f"{args.engine}/version").get("version", "unknown"))
    except OSError:
        engine_version = "unknown"

    daemon = None
    api_key = os.environ.get("QBERT0G_API_KEY", "")
    if api_key:
        read = grpc_read(args.address, api_key, header=args.header)
        daemon = daemon_figures(read, args.cards, count=args.reads, draw_bytes=STANDARD_DRAW)

    cards = engine_generate(args.engine, args.model, prompts, CARDS, max_tokens=args.max_tokens)
    control = engine_generate(args.engine, args.model, prompts, CONTROL, max_tokens=args.max_tokens)
    concurrencies = list(range(1, args.max_concurrency + 1))
    with MetricsWatch(args.engine) as watch:
        conc = compare_concurrency(cards, control, concurrencies, margin=args.margin)
        sizes = largest_passing_draw(
            cards,
            control,
            args.study_concurrency,
            draw_size_grid(args.smallest_draw, args.largest_draw),
            margin=args.margin,
        )
    record = build_record(
        concurrency=conc,
        draw_sizes=sizes,
        daemon=daemon,
        server_config_sha256=hashlib.sha256(args.server_config.read_bytes()).hexdigest(),
        qr_sampler_version=args.qr_sampler_version,
        engine_version=engine_version,
        other_traffic=other_traffic_note(before, watch.samples, args.max_concurrency),
        now=now,
    )
    path = write_record(record, args.out, now)
    print(summary(record))
    print(f"record: {path}")
    return path


if __name__ == "__main__":
    main()
