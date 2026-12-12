#!/usr/bin/env python
"""Record raw dumps of one card through the running daemon, with a manifest.

NOT part of the server import graph: a standalone operator tool (spec 5.7).

The daemon stays the ONLY reader of the device nodes, so dumps are taken
THROUGH it (``qr_entropy.EntropyService/GetEntropy``, raw, no conditioning
header, the card pinned with ``EntropyRequest.device``), as
``record_pool.py`` records a pool. Use a key bound to the card or to its
pool.

Every ``--every`` seconds, for ``--duration`` seconds, one segment of
``--bytes`` is read (one request: it must fit the key's per-request cap).
Segments are appended to one ``.bin`` file; the manifest
(``<out>.manifest.jsonl``) gets one line per segment, written as soon as the
segment is on disk:

    {"utc": "...", "file": "<bin name>", "offset": ..., "length": ...,
     "sha256": "...", "device_id": "...", "generation_timestamp_ns": ...}

Back-to-back segments (``--every 0``) serve the fingerprint; segments spread
over a day serve the drift. Each segment is one fresh measurement: nothing is
computed across a segment boundary by ``characterise.py``. These reads are
ordinary raw reads of the card, so they feed its sliding window like any
other.

Usage:
    QBERT0G_API_KEY=... python scripts/record_dump.py --device-id dragonfly-0 \\
        --bytes 1048576 --every 60 --duration 86400 --out dumps/dragonfly-0_day.bin
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

#: ``read(n) -> (data, device_id, generation_timestamp_ns)``
ReadSegment = Callable[[int], tuple[bytes, str, int]]


def manifest_path(out: Path) -> Path:
    return out.with_name(out.name + ".manifest.jsonl")


def record(
    read: ReadSegment,
    out: Path,
    *,
    segment_bytes: int,
    every_s: float,
    duration_s: float,
    max_segments: int | None = None,
    expect_device: str | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    utc_now: Callable[[], datetime.datetime] = lambda: datetime.datetime.now(datetime.UTC),
) -> list[dict]:
    """Take segments until *duration_s* has passed; returns the manifest lines."""
    if segment_bytes < 1:
        raise ValueError("segment_bytes must be >= 1")
    if every_s < 0 or duration_s < 0:
        raise ValueError("every and duration must be >= 0")
    manifest = manifest_path(out)
    lines: list[dict] = []
    start = clock()
    offset = 0
    with open(out, "xb") as bin_file, open(manifest, "x", encoding="utf-8") as man_file:
        while True:
            utc = utc_now()
            data, device_id, generated_ns = read(segment_bytes)
            if len(data) != segment_bytes:
                raise RuntimeError(f"short read: asked {segment_bytes}, got {len(data)}")
            if expect_device is not None and device_id != expect_device:
                raise RuntimeError(
                    f"segment served by {device_id!r}, expected {expect_device!r}: "
                    "a dump must come from one card"
                )
            bin_file.write(data)
            bin_file.flush()
            line = {
                "utc": utc.isoformat(timespec="microseconds"),
                "file": out.name,
                "offset": offset,
                "length": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "device_id": device_id,
                "generation_timestamp_ns": generated_ns,
            }
            man_file.write(json.dumps(line) + "\n")
            man_file.flush()
            lines.append(line)
            offset += len(data)
            if max_segments is not None and len(lines) >= max_segments:
                break
            if every_s == 0:
                if clock() - start >= duration_s:
                    break
                continue
            if len(lines) * every_s > duration_s:
                break
            wait = start + len(lines) * every_s - clock()
            if wait > 0:
                sleep(wait)
    return lines


def grpc_reader(
    address: str, api_key: str, device_id: str, *, header: str = "api-key",
    request_class: str = "research", max_bytes: int = 16 * 1024 * 1024,
) -> ReadSegment:
    """A :data:`ReadSegment` over the daemon's EntropyService, the card pinned."""
    import grpc

    from qbert0g.proto import entropy_service_pb2, entropy_service_pb2_grpc

    channel = grpc.insecure_channel(
        address, options=[("grpc.max_receive_message_length", max_bytes + 65_536)]
    )
    stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
    sequence = 0

    def read(n: int) -> tuple[bytes, str, int]:
        nonlocal sequence
        sequence += 1
        response = stub.GetEntropy(
            entropy_service_pb2.EntropyRequest(
                bytes_needed=n,
                sequence_id=sequence,
                device=device_id,
                request_class=request_class,
            ),
            metadata=((header, api_key),),
        )
        return response.data, response.device_id, response.generation_timestamp_ns

    return read


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--address", default="unix:///run/qbert0g/qbert0g.sock")
    parser.add_argument(
        "--device-id", required=True, help="the card; segments from any other are refused"
    )
    parser.add_argument("--bytes", type=int, default=1_048_576, help="bytes per segment")
    parser.add_argument("--every", type=float, default=0.0, help="seconds between segments")
    parser.add_argument("--duration", type=float, default=0.0, help="seconds to keep recording")
    parser.add_argument("--segments", type=int, default=None, help="stop after this many")
    parser.add_argument("--out", type=Path, required=True, help="the .bin file")
    parser.add_argument("--header", default="api-key")
    parser.add_argument("--request-class", default="research", choices=("interactive", "research"))
    args = parser.parse_args(argv)

    api_key = os.environ.get("QBERT0G_API_KEY", "")
    if not api_key:
        sys.exit("set QBERT0G_API_KEY (a key bound to the card or to its pool)")
    if args.out.exists() or manifest_path(args.out).exists():
        sys.exit(f"{args.out} or its manifest exists: record under a new name")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    read = grpc_reader(
        args.address, api_key, args.device_id, header=args.header,
        request_class=args.request_class, max_bytes=args.bytes,
    )
    lines = record(
        read,
        args.out,
        segment_bytes=args.bytes,
        every_s=args.every,
        duration_s=args.duration,
        max_segments=args.segments,
        expect_device=args.device_id,
    )
    print(f"dump:     {args.out}")
    print(f"manifest: {manifest_path(args.out)}")
    print(f"segments: {len(lines)} of {args.bytes} bytes")
    return lines


if __name__ == "__main__":
    main()
