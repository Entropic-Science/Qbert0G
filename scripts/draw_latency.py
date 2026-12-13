#!/usr/bin/env python
"""Does the latency of a draw stay flat under sustained load?

NOT part of the server import graph: a standalone operator tool. It sends
standard AES-conditioned draws to a running daemon at a fixed total rate,
from one process per client, for a fixed time, and reports the latency per
minute for the cards and for a keyed control.

Why it exists: an engine waits a bounded time for the bytes of a token and
labels the token a fallback when they come late. A server that is fast for a
hundred draws and slow after a quarter of an hour of load is found only by a
run of this kind (the first such run found a database commit on every
request).

The load is open: every client sends on a clock, whether or not its earlier
draws have returned, so a slow server shows as latency and is not hidden by
a client that slows down with it. A client holds at most ``--max-in-flight``
draws; a draw that would exceed it is not sent and is counted as skipped.

Clients: one per card named in ``--cards`` (pinned to that card of the
pool the key is bound to, so every card serves a stream of its own) and as
many on the control as ``--control-clients`` says. The keys are read from
the environment, never from the command line.

Its record is ``draw_latency_<UTC>.json``: the settings, one row per client
kind and minute (draws, median, 95th and 99th percentile, largest, errors,
skipped), the same over the whole run, and the first minutes against the
later ones. The run counts as flat when the 95th percentile of every later
minute is at most ``--tolerance`` times that of the first minutes, or within
one millisecond of it, and no draw failed or was skipped.

Usage:
    QBERT0G_CARD_KEY=... QBERT0G_CONTROL_KEY=... python scripts/draw_latency.py \\
        --cards dragonfly-0 dragonfly-1 --control-clients 2 --rate 160 --minutes 30
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime
import json
import math
import multiprocessing
import os
import queue
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

STANDARD_DRAW = 4_800
DEFAULT_DISCARD_BITS = 80
#: Draws of one reply before the client ends it and starts the next.
REPLY_TOKENS = 512
WINDOW_S = 60.0
COMPARE_WINDOWS = 5


@dataclass(frozen=True)
class ClientSpec:
    """One client: which key it uses and what it asks for."""

    name: str
    kind: str  # "card" | "control"
    key_env: str
    device: str = ""  # the card pin of a card client
    seed: int | None = None  # the seed of a control client


@dataclass(frozen=True)
class Sample:
    """One draw: when it was sent (seconds into the run) and how it went."""

    sent_s: float
    latency_s: float
    error: str = ""  # "" for a served draw, else the status code or the fault


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def figures(samples: Sequence[Sample], skipped: int = 0) -> dict[str, object]:
    """Draws, latency in milliseconds and errors of *samples*."""
    served = [s.latency_s * 1000.0 for s in samples if not s.error]
    errors = Counter(s.error for s in samples if s.error)
    row: dict[str, object] = {
        "draws": len(served),
        "errors": dict(sorted(errors.items())),
        "skipped": skipped,
    }
    if served:
        row.update(
            median_ms=round(statistics.median(served), 3),
            p95_ms=round(percentile(served, 0.95), 3),
            p99_ms=round(percentile(served, 0.99), 3),
            max_ms=round(max(served), 3),
        )
    return row


def windows(
    samples: Sequence[Sample], *, window_s: float = WINDOW_S, skipped_at: Sequence[float] = ()
) -> list[dict[str, object]]:
    """One row of :func:`figures` per window of the run, in order."""
    by_window: dict[int, list[Sample]] = {}
    for sample in samples:
        by_window.setdefault(int(sample.sent_s // window_s), []).append(sample)
    skipped = Counter(int(t // window_s) for t in skipped_at)
    return [
        {"window": index, **figures(by_window.get(index, []), skipped.get(index, 0))}
        for index in sorted(set(by_window) | set(skipped))
    ]


def flatness(
    rows: Sequence[dict[str, object]],
    *,
    compare: int = COMPARE_WINDOWS,
    tolerance: float = 1.5,
) -> dict[str, object]:
    """Did the latency stay where it began? The first windows against every later one.

    The baseline is the median of the 95th percentiles of the first
    *compare* windows (of the first half of the run when it is shorter
    than ``2 * compare`` windows). Flat means that the 95th percentile of
    EVERY later window is at most *tolerance* times the baseline, or within
    one millisecond of it, and that no draw failed or was skipped. One slow
    minute late in a run is what a degrading disk looks like, so the worst
    later window decides, not their average.
    """
    measured = [r for r in rows if "p95_ms" in r]
    if len(measured) < 2:
        return {"flat": None, "reason": "fewer than two windows with served draws"}
    k = min(compare, len(measured) // 2)
    first, later = measured[:k], measured[k:]
    baseline = statistics.median(float(r["p95_ms"]) for r in first)  # type: ignore[arg-type]
    worst = max(later, key=lambda r: float(r["p95_ms"]))  # type: ignore[arg-type]
    failed = sum(sum(r["errors"].values()) + int(r["skipped"]) for r in rows)  # type: ignore[union-attr,call-overload]
    limit = max(tolerance * baseline, baseline + 1.0)
    return {
        "baseline_windows": k,
        "baseline_p95_ms": baseline,
        "limit_p95_ms": round(limit, 3),
        "worst_later_window": {key: worst[key] for key in ("window", "p95_ms", "p99_ms")},
        "largest_p99_ms": max(float(r["p99_ms"]) for r in measured),  # type: ignore[arg-type]
        "failed_or_skipped": failed,
        "flat": failed == 0 and float(worst["p95_ms"]) <= limit,  # type: ignore[arg-type]
    }


# ── one client ───────────────────────────────────────────────────────────────


async def drive(
    spec: ClientSpec,
    *,
    address: str,
    api_key: str,
    header: str,
    rate: float,
    seconds: float,
    draw_bytes: int = STANDARD_DRAW,
    discard_bits: int = DEFAULT_DISCARD_BITS,
    max_in_flight: int = 64,
    report=None,
) -> tuple[list[Sample], list[float]]:
    """Send draws on a clock for *seconds*: ``(samples, times of skipped draws)``.

    *report*, when given, is called once per window with the samples and
    skip times gathered since the last call, so a long run shows progress.
    """
    import grpc

    from qbert0g.proto import entropy_service_pb2 as pb
    from qbert0g.proto import entropy_service_pb2_grpc

    metadata = (
        (header, api_key),
        ("qr-conditioning", "aes128"),
        ("qr-conditioning-discard-bits", str(discard_bits)),
    )
    samples: list[Sample] = []
    skipped: list[float] = []
    reported = [0, 0]
    in_flight: set[asyncio.Task] = set()

    async with grpc.aio.insecure_channel(address) as channel:
        stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
        start = time.perf_counter()

        async def one(n: int) -> None:
            request = pb.EntropyRequest(
                bytes_needed=draw_bytes,
                sequence_id=n + 1,
                reply_id=f"draw-latency-{spec.name}-{n // REPLY_TOKENS}",
                token_index=n % REPLY_TOKENS,
                request_class="research",
                device=spec.device,
            )
            if spec.seed is not None:
                request.seed, request.has_seed = spec.seed, True
            sent = time.perf_counter()
            error = ""
            try:
                response = await stub.GetEntropy(request, metadata=metadata, timeout=10.0)
                if len(response.data) != draw_bytes:
                    error = "SHORT_READ"
                elif spec.device and response.device_id != spec.device:
                    error = "WRONG_CARD"
            except grpc.aio.AioRpcError as exc:
                error = exc.code().name
            samples.append(Sample(sent - start, time.perf_counter() - sent, error))

        async def end_reply(reply: int) -> None:
            # Ends the card binding of a finished reply, as the engine does.
            request = pb.EntropyRequest(
                reply_id=f"draw-latency-{spec.name}-{reply}", end_of_reply=True
            )
            # A refused message is no loss: the binding ends by itself in time.
            with contextlib.suppress(grpc.aio.AioRpcError):
                await stub.GetEntropy(request, metadata=metadata[:1], timeout=10.0)

        def launch(coro) -> None:
            task = asyncio.ensure_future(coro)
            in_flight.add(task)
            task.add_done_callback(in_flight.discard)

        def flush_report() -> None:
            if report is not None:
                report(samples[reported[0] :], skipped[reported[1] :])
                reported[:] = [len(samples), len(skipped)]

        n = 0
        next_report = WINDOW_S
        while n / rate < seconds:
            due = start + n / rate
            wait = due - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
            if len(in_flight) >= max_in_flight:
                skipped.append(n / rate)
            else:
                launch(one(n))
            n += 1
            if n % REPLY_TOKENS == 0 and spec.kind == "card":
                launch(end_reply(n // REPLY_TOKENS - 1))
            if n / rate >= next_report:
                flush_report()
                next_report += WINDOW_S
        if in_flight:
            await asyncio.wait(in_flight)
        flush_report()
    return samples, skipped


def _client_process(spec: ClientSpec, settings: dict, out: multiprocessing.Queue) -> None:
    """Entry point of one client process: windows go to *out* as they finish."""

    def report(new_samples: list[Sample], new_skipped: list[float]) -> None:
        out.put((spec.name, [asdict(s) for s in new_samples], list(new_skipped)))

    try:
        asyncio.run(drive(spec, api_key=os.environ[spec.key_env], report=report, **settings))
    finally:
        out.put((spec.name, None, None))  # this client is done


# ── the run ──────────────────────────────────────────────────────────────────


def client_specs(
    cards: Sequence[str], control_clients: int, *, card_key_env: str, control_key_env: str
) -> list[ClientSpec]:
    specs = [ClientSpec(f"card-{c}", "card", card_key_env, device=c) for c in cards]
    specs += [
        ClientSpec(f"control-{i}", "control", control_key_env, seed=i + 1)
        for i in range(control_clients)
    ]
    return specs


def build_record(
    settings: dict,
    specs: Sequence[ClientSpec],
    samples: dict[str, list[Sample]],
    skipped: dict[str, list[float]],
    *,
    tolerance: float,
    now: datetime.datetime,
) -> dict:
    kinds: dict[str, dict] = {}
    for kind in dict.fromkeys(spec.kind for spec in specs):
        names = [spec.name for spec in specs if spec.kind == kind]
        kind_samples = [s for name in names for s in samples[name]]
        kind_skipped = [t for name in names for t in skipped[name]]
        rows = windows(kind_samples, skipped_at=kind_skipped)
        kinds[kind] = {
            "clients": names,
            "whole_run": figures(kind_samples, len(kind_skipped)),
            "flatness": flatness(rows, tolerance=tolerance),
            "per_minute": rows,
        }
    return {
        "check": "draw_latency",
        "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "settings": {**settings, "tolerance": tolerance},
        "kinds": kinds,
        "flat": all(k["flatness"]["flat"] is True for k in kinds.values()),
    }


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--address", default="unix:///run/qbert0g/qbert0g.sock")
    parser.add_argument("--header", default="api-key")
    parser.add_argument("--cards", nargs="*", default=["dragonfly-0", "dragonfly-1"])
    parser.add_argument("--control-clients", type=int, default=2)
    parser.add_argument("--card-key-env", default="QBERT0G_CARD_KEY",
                        help="environment variable holding the key bound to the pool")
    parser.add_argument("--control-key-env", default="QBERT0G_CONTROL_KEY",
                        help="environment variable holding the key bound to the control")
    parser.add_argument("--rate", type=float, default=160.0,
                        help="draws per second of all clients together")
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--draw-bytes", type=int, default=STANDARD_DRAW)
    parser.add_argument("--discard-bits", type=int, default=DEFAULT_DISCARD_BITS)
    parser.add_argument("--max-in-flight", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=1.5)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)

    specs = client_specs(
        args.cards,
        args.control_clients,
        card_key_env=args.card_key_env,
        control_key_env=args.control_key_env,
    )
    if not specs:
        parser.error("no client: name a card or ask for a control client")
    for env in sorted({spec.key_env for spec in specs}):
        if not os.environ.get(env):
            parser.error(f"the environment variable {env} is not set")
    settings = {
        "address": args.address,
        "header": args.header,
        "rate": args.rate / len(specs),
        "seconds": args.minutes * 60.0,
        "draw_bytes": args.draw_bytes,
        "discard_bits": args.discard_bits,
        "max_in_flight": args.max_in_flight,
    }

    context = multiprocessing.get_context("spawn")
    out: multiprocessing.Queue = context.Queue()
    processes = [
        context.Process(target=_client_process, args=(spec, settings, out), daemon=True)
        for spec in specs
    ]
    for process in processes:
        process.start()

    samples: dict[str, list[Sample]] = {spec.name: [] for spec in specs}
    skipped: dict[str, list[float]] = {spec.name: [] for spec in specs}
    reports = {spec.name: 0 for spec in specs}  # windows each client has sent in
    printed = {spec.kind: 0 for spec in specs}  # windows printed per kind
    running = len(specs)
    while running:
        try:
            name, new_samples, new_skipped = out.get(timeout=5.0)
        except queue.Empty:
            if not any(process.is_alive() for process in processes):
                break  # a client died without its end marker
            continue
        if new_samples is None:
            running -= 1
            continue
        samples[name].extend(Sample(**s) for s in new_samples)
        skipped[name].extend(new_skipped)
        reports[name] += 1
        # Progress: one line per kind and minute, once every client of the kind sent it in.
        for kind in printed:
            names = [spec.name for spec in specs if spec.kind == kind]
            done = min(reports[n] for n in names)
            if done <= printed[kind]:
                continue
            rows = windows(
                [s for n in names for s in samples[n]],
                skipped_at=[t for n in names for t in skipped[n]],
            )
            for row in rows:
                if printed[kind] <= int(row["window"]) < done:  # type: ignore[call-overload]
                    print(f"{kind:<8} minute {row['window']:>3}: {json.dumps(row)}", flush=True)
            printed[kind] = done
    for process in processes:
        process.join(timeout=10.0)
    died = [spec.name for spec, process in zip(specs, processes, strict=True) if process.exitcode]
    if died:
        raise SystemExit(f"client process(es) failed: {', '.join(died)}; no record written")

    now = datetime.datetime.now(datetime.UTC)
    record = build_record(
        {**settings, "rate": args.rate, "clients": len(specs)},
        specs, samples, skipped, tolerance=args.tolerance, now=now,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"draw_latency_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for kind, block in record["kinds"].items():
        print(f"{kind}: whole run {json.dumps(block['whole_run'])}")
        print(f"{kind}: flatness {json.dumps(block['flatness'])}")
    print(f"flat: {record['flat']}  ->  {path}")
    return path


if __name__ == "__main__":
    main()
