#!/usr/bin/env python
"""Offline: replay a conditioned read from its provenance record, or look at a dump.

NOT part of the server import graph — a standalone analysis tool.

``replay`` — the proof that a served AES read is what the record says it is
(acceptance 2). It takes one provenance record (a line of the provenance
JSONL), rebuilds the raw block the server read, checks its sha256 against
``conditioning.raw_sha256``, applies the normative ``aes128_truncate`` with
the recorded (public) key and bits discarded, and compares the sha256 of the
result with ``conditioning.served_sha256``.

- a PRNG control's raw block is regenerated from the record alone with the
  server's own functions (``qbert0g.controls.regenerate``: the keying, the
  seed or control seed, the reply id or nonce, the position), plus
  ``--model`` (``prng_markov``) or ``--pool`` (``prng_resample``);
- a card's raw block comes from a recorded dump of that read (``--dump``,
  optionally at ``--offset``).

``stats`` — what a raw dump looks like to a byte-mean z-score consumer
(``z = (mean - 127.5) / (sd_uniform / sqrt(n))``, ``u = Phi(z)``), raw and
through ``aes128`` with the given key and bits discarded, and optionally
through the ``prng_resample`` control's windows. A diagnostic for humans;
NOT a pass criterion for served output (AGENTS.md invariant 8).

Usage:
    python scripts/conditioning_check.py replay provenance.jsonl --line -1
    python scripts/conditioning_check.py replay provenance.jsonl --sequence-id 42 --dump read.bin
    python scripts/conditioning_check.py stats dump.bin --discard-bits 80
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from qbert0g.config import DEFAULT_DISCARD_BITS, DEFAULT_KEY, normalize_key
from qbert0g.controls import regenerate, resample_window_offset
from qbert0g.profiles import aes128_raw_bytes_needed, aes128_truncate

FAIR_MEAN = 127.5
FAIR_SD = math.sqrt((256**2 - 1) / 12)  # discrete uniform on 0..255


class ReplayError(ValueError):
    """The record cannot be replayed with what was given."""


# ── replay ───────────────────────────────────────────────────────────────


def load_record(path: Path, line: int | None = None, sequence_id: int | None = None) -> dict:
    """One provenance record: by line index (default the last) or by sequence id."""
    records = [
        json.loads(text)
        for text in path.read_text(encoding="utf-8").splitlines()
        if text.strip()
    ]
    if not records:
        raise ReplayError(f"{path}: no records")
    if sequence_id is not None:
        matches = [r for r in records if r.get("sequence_id") == sequence_id]
        if not matches:
            raise ReplayError(f"{path}: no record with sequence_id {sequence_id}")
        return matches[-1]
    return records[-1 if line is None else line]


def raw_block(
    record: dict,
    *,
    dump: bytes | None = None,
    offset: int = 0,
    pool: str | None = None,
    model: str | None = None,
) -> bytes:
    """The raw block the server read for *record*, rebuilt or taken from a dump."""
    inputs = record.get("inputs") or []
    if len(inputs) != 1:
        raise ReplayError("only single-input reads (a card or a control) can be replayed")
    fact = inputs[0]
    n = int(fact["raw_bytes"])
    if fact.get("kind") == "prng":
        if "keying" not in fact:
            raise ReplayError(
                "this control record predates keyed controls (no `keying`); "
                "it cannot be replayed by this version"
            )
        if "pool_sha256" in fact and pool is None:
            raise ReplayError("a prng_resample record needs --pool")
        if "model_sha256" in fact and model is None:
            raise ReplayError("a prng_markov record needs --model")
        try:
            return regenerate(fact, pool=pool, model=model)
        except (KeyError, ValueError, OSError) as exc:
            raise ReplayError(f"cannot regenerate the control block: {exc}") from exc
    if dump is None:
        raise ReplayError(f"a card read ({fact.get('id')!r}) needs --dump of the raw block")
    block = dump[offset : offset + n]
    if len(block) != n:
        raise ReplayError(f"dump holds {len(block)} bytes at offset {offset}, record needs {n}")
    return block


def replay(record: dict, raw: bytes) -> dict:
    """Re-apply the recorded conditioning to *raw*; report what matches.

    Returns ``{"canonical", "raw_ok", "served_ok", "served"}``. Raises
    :class:`ReplayError` for a record that carries no AES conditioning.
    """
    cond = record.get("conditioning")
    if not cond:
        raise ReplayError("the record carries no conditioning (a raw read serves the raw block)")
    if cond.get("mode") != "aes128":
        raise ReplayError(f"cannot replay conditioning mode {cond.get('mode')!r}")
    key = normalize_key(cond["key"])
    discard_bits = int(cond["discard_bits"])
    served_bytes = int(record["served_bytes"])
    need = aes128_raw_bytes_needed(served_bytes, discard_bits)
    if need != len(raw):
        raise ReplayError(
            f"raw block is {len(raw)} bytes; aes128 at {discard_bits} bits discarded "
            f"reads {need} for {served_bytes} served"
        )
    served = aes128_truncate(raw, served_bytes, bytes.fromhex(key), discard_bits)
    return {
        "canonical": f"aes128;{key};{discard_bits}",
        "raw_ok": hashlib.sha256(raw).hexdigest() == cond["raw_sha256"],
        "served_ok": hashlib.sha256(served).hexdigest() == cond["served_sha256"],
        "served": served,
    }


# ── stats ────────────────────────────────────────────────────────────────


def block_draws(data: bytes, block_bytes: int) -> tuple[np.ndarray, np.ndarray]:
    """``(z, u)`` per consecutive *block_bytes* block of *data*."""
    arr = np.frombuffer(data, dtype=np.uint8)
    blocks = len(arr) // block_bytes
    means = arr[: blocks * block_bytes].reshape(blocks, block_bytes).mean(axis=1)
    z = (means - FAIR_MEAN) / (FAIR_SD / math.sqrt(block_bytes))
    u = np.array([0.5 * (1.0 + math.erf(v / math.sqrt(2.0))) for v in z])
    return z, u


def ks_uniform(u: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance of *u* from Uniform(0, 1)."""
    s = np.sort(u)
    n = len(s)
    if n == 0:
        return float("nan")
    grid = np.arange(1, n + 1) / n
    return float(max(np.max(grid - s), np.max(s - (grid - 1.0 / n))))


def summarize(label: str, data: bytes, block_bytes: int) -> dict[str, float | str]:
    arr = np.frombuffer(data, dtype=np.uint8)
    z, u = block_draws(data, block_bytes)
    return {
        "mode": label,
        "bytes": len(arr),
        "byte_mean": float(arr.mean()),
        "byte_sd": float(arr.std()),
        "blocks": len(z),
        "z_mean": float(z.mean()) if len(z) else float("nan"),
        "z_sd": float(z.std(ddof=1)) if len(z) > 1 else float("nan"),
        "u_mean": float(u.mean()) if len(u) else float("nan"),
        "u_low_decile": float((u < 0.1).mean()) if len(u) else float("nan"),
        "u_high_decile": float((u > 0.9).mean()) if len(u) else float("nan"),
        "ks": ks_uniform(u),
    }


def resampled(data: bytes, seed: int, block_bytes: int, draws: int) -> bytes:
    """*draws* PRNG-chosen windows of *block_bytes*, concatenated (key *seed*, positions 0..)."""
    out = bytearray()
    for i in range(draws):
        offset = resample_window_offset(seed, i, len(data), block_bytes)
        out += data[offset : offset + block_bytes]
    return bytes(out)


# ── cli ──────────────────────────────────────────────────────────────────


def _replay_main(args: argparse.Namespace) -> int:
    record = load_record(args.provenance, line=args.line, sequence_id=args.sequence_id)
    dump = args.dump.read_bytes() if args.dump else None
    raw = raw_block(record, dump=dump, offset=args.offset, pool=args.pool, model=args.model)
    result = replay(record, raw)
    raw_verdict = "MATCH" if result["raw_ok"] else "MISMATCH"
    served_verdict = "MATCH" if result["served_ok"] else "MISMATCH"
    print(f"conditioning   {result['canonical']}")
    print(f"raw block      {len(raw)} bytes, sha256 {raw_verdict}")
    print(f"served bytes   {len(result['served'])} bytes, sha256 {served_verdict}")
    return 0 if result["raw_ok"] and result["served_ok"] else 1


def _stats_main(args: argparse.Namespace) -> int:
    raw = args.dump.read_bytes()
    key = normalize_key(args.key)
    kept = (128 - args.discard_bits) // 8
    out_bytes = (len(raw) // 16) * kept
    conditioned = aes128_truncate(raw, out_bytes, bytes.fromhex(key), args.discard_bits)
    rows = [
        summarize("raw", raw, args.block_bytes),
        summarize(f"aes128;{key};{args.discard_bits}", conditioned, args.block_bytes),
    ]
    if args.resample_seed:
        draws = len(raw) // args.block_bytes
        rows.append(
            summarize(
                "resample",
                resampled(raw, int(args.resample_seed, 16), args.block_bytes, draws),
                args.block_bytes,
            )
        )
    for name in rows[0]:
        cells = [f"{r[name]:.4f}" if isinstance(r[name], float) else str(r[name]) for r in rows]
        print(f"{name:>14}  " + "  ".join(f"{c:>48}" for c in cells))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    rp = sub.add_parser("replay", help="replay one conditioned read from provenance")
    rp.add_argument("provenance", type=Path, help="provenance JSONL file")
    which = rp.add_mutually_exclusive_group()
    which.add_argument("--line", type=int, help="record index (default: the last)")
    which.add_argument("--sequence-id", type=int)
    rp.add_argument("--dump", type=Path, help="raw bytes of a card read")
    rp.add_argument("--offset", type=int, default=0, help="offset of the read in --dump")
    rp.add_argument("--pool", help="pool file of a prng_resample control")
    rp.add_argument("--model", help="npz model of a prng_markov control")

    st = sub.add_parser("stats", help="z/u statistics of a dump, raw and through aes128")
    st.add_argument("dump", type=Path)
    st.add_argument("--block-bytes", type=int, default=4_800, help="bytes per draw")
    st.add_argument("--key", default=DEFAULT_KEY)
    st.add_argument("--discard-bits", type=int, default=DEFAULT_DISCARD_BITS)
    st.add_argument("--resample-seed", help="128-bit hex seed; adds the resample row")

    args = parser.parse_args(argv)
    try:
        return _replay_main(args) if args.command == "replay" else _stats_main(args)
    except ValueError as exc:  # ReplayError, a bad key or discard
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
