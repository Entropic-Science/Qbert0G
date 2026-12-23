#!/usr/bin/env python
"""fleet_audit.py — offline structure audit of recorded dumps (operator tool).

NOT part of the server import graph: a standalone tool beside
``record_dump.py`` and ``conditioning_check.py``. It consumes exactly what
``record_dump.py`` writes: one ``.bin`` segment file per dump plus
``<out>.manifest.jsonl`` (one line per segment: ``utc``, ``file``,
``offset``, ``length``, ``sha256``, ``device_id``,
``generation_timestamp_ns``). Segment SHAs are re-verified before any
statistic is computed on a segment. A manifest line without a ``sha256``
claim is an input error: unauditable bytes never produce a clean report.

What it adds over ``characterise.py`` / the live ``CoherenceMonitor``:

  L1  autocorrelation z battery over ALL lags to ``--max-lag`` (default
      2048), threshold Bonferroni-corrected over the whole run (segments ×
      lags). The instrument computes byte autocorrelation at lags 1–16 only,
      and uses it as a scale factor — a lag-600 refresh artifact, a UART
      cadence, or a buffer-flush pattern has no detector today.
  L2  periodogram spectral flatness per segment, against the white-theory
      constant exp(−γ) ≈ 0.5615 (finite white sequence), not against another
      random sample. A stuck-bit or clock-harmonic modulation shows here even
      when the byte mean is perfect.
  L3  all-pairs Gram cross-correlation of bit blocks POOLED ACROSS EVERY DUMP
      passed on the command line, with the same Bonferroni threshold — the
      offline analogue of the live CoherenceMonitor, able to see rare and
      constant shared-fate failures (two cards fed the same source, a dead
      channel replaying) that a 1 read/s live pairwise sampler can miss.

Motivation is a real failure mode: a CipherStone QBERT-family source in an
external archive was caught dead two independent ways — all-pairs Gram
correlation (z = 15.4 after multiplicity control) and within-stream serial
structure (lag-1 z = 6.9, spectral flatness 0.49 against the 0.5615 white
value). Byte-mean statistics alone served it happily.

Exit code: 0 clean, 1 if any lane flags (fits a CI / pre-study gate), 2 on
bad input.

Usage:
    python scripts/fleet_audit.py \
        --manifest dumps/dragonfly-0_day.bin.manifest.jsonl \
        --manifest dumps/qcicada-0_day.bin.manifest.jsonl \
        --max-lag 2048 --block 4096 --out fleet_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

import numpy as np

GAMMA = 0.5772156649015329
#: Spectral flatness of a finite white sequence (Haccou & Butler; the mean of
#: the exponential periodogram over m bins converges to exp(-gamma)).
SF_IDEAL = math.exp(-GAMMA)


def load_manifest(manifest_path: str, bin_path: str) -> list[dict]:
    """Manifest lines -> segment dicts (offset, length, claimed sha, time, device)."""
    segs = []
    with open(manifest_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            sha_claim = m.get("sha256")
            if not sha_claim:
                raise ValueError(
                    f"{manifest_path}: manifest line without a sha256 claim; "
                    "refusing to audit bytes whose digest was never recorded"
                )
            segs.append(
                {
                    "time": m.get("utc"),
                    "device": m.get("device_id"),
                    "off": int(m.get("offset", 0)),
                    "len": int(m.get("length", 0)),
                    "sha_claim": sha_claim,
                    "bin": m.get("file") or bin_path,
                }
            )
    if not segs:
        raise ValueError(f"{manifest_path}: no segments in manifest")
    return segs


def segment_bytes(manifest_path: str, seg: dict) -> bytes:
    """Read one segment, re-verifying its manifest SHA before use."""
    from pathlib import Path

    bin_path = Path(manifest_path).with_name(seg["bin"])
    with open(bin_path, "rb") as fh:
        fh.seek(seg["off"])
        data = fh.read(seg["len"])
    if len(data) != seg["len"]:
        raise ValueError(
            f"{bin_path}: manifest claims {seg['len']} bytes at {seg['off']}, found {len(data)}"
        )
    got = hashlib.sha256(data).hexdigest()
    if got != seg["sha_claim"]:
        raise ValueError(
            f"{bin_path}@{seg['off']}: sha mismatch, manifest {seg['sha_claim']} != {got}"
        )
    return data


def spacing_stats(x: np.ndarray, max_lag: int) -> dict:
    """L1+L2 on one segment: full-lag ACF z battery + spectral flatness.

    ``x`` is the byte value as a float series (the instrument's byte domain).
    ACF is FFT-computed and normalised by the total sum of squares; under the
    white null each ACF(tau) has SD 1/sqrt(L), so z = ACF(tau) * sqrt(L).
    A constant segment has no variance: verdict CONSTANT/DEAD, no z.
    """
    length = x.size
    if length < 16:
        return {"verdict": "TOO_SHORT"}
    x = x - x.mean()
    q = float(x @ x)
    if q <= 0.0:
        return {"verdict": "CONSTANT/DEAD"}
    n_fft = 1 << (2 * length - 1).bit_length()
    power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
    acf = np.fft.irfft(power, n=n_fft)[:length] / q
    tau_max = min(length // 4, max_lag)
    z = acf[1 : tau_max + 1] * math.sqrt(length)
    i = int(np.argmax(np.abs(z)))
    # L2 uses a separate UNPADDED periodogram: the zero-padded FFT above is
    # only for the ACF, and slicing it to the unpadded length would silently
    # drop every frequency above 0.25 cycles/byte. Exclude DC and Nyquist.
    p_un = np.abs(np.fft.rfft(x)) ** 2
    pb = p_un[1 : length // 2]
    flat = float(np.exp(np.log(np.maximum(pb, 1e-300)).mean()) / pb.mean())
    return {
        "verdict": "ok",
        "max_abs_z": float(abs(z)[i]),
        "lag": i + 1,
        "spec_flat": flat,
        "n_lags": int(tau_max),
    }


def bonferroni_z(n_tests: int, alpha: float = 0.05) -> float:
    """Two-sided z threshold with Bonferroni over ``n_tests``.

    The lanes compare *absolute* z scores, i.e. each test is two-tailed, so
    the Bonferroni budget per tail is ``alpha / (2 * n_tests)``; using
    ``alpha / n_tests`` here would silently double the false-positive rate.
    """
    target = 1.0 - alpha / (2.0 * max(1, n_tests))
    lo, hi = 1.0, 12.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def bit_blocks(data: bytes, block: int) -> list[np.ndarray]:
    """Contiguous *block*-byte windows of *data*, each unpacked to +-1 bits.

    Stored as int8: +-1 fits exactly, and the Gram lane casts only bounded
    tiles to float on the fly (float64 for every bit of every dump would
    expand a 100 MiB capture ~64x and OOM before any report is written).
    """
    byte_view = np.frombuffer(data, dtype=np.uint8)
    shifts = np.arange(8)[None, :]
    lut = np.array([-1, 1], dtype=np.int8)
    out = []
    for start in range(0, len(byte_view) - block + 1, block):
        bits = (byte_view[start : start + block, None] >> shifts) & 1
        out.append(lut[bits.ravel()])
    return out


def gram_flags(x: np.ndarray, n_bits: int, z_threshold: float,
               tile: int = 256) -> list[dict]:
    """L3: |corr| * sqrt(n_bits) for every pair of pooled blocks (off-diagonal).

    Blocks are +-1 vectors, so each self-dot is exactly ``n_bits`` and the
    correlation of a pair is just their dot product over ``n_bits``. Row
    tiles are processed against later row tiles with only the tile pair in
    float form, so peak memory is O(tile x n_bits), not O(n^2).
    """
    n = x.shape[0]
    corr_thr = z_threshold / math.sqrt(n_bits)
    dot_thr = corr_thr * n_bits
    flags: list[dict] = []
    for a0 in range(0, n, tile):
        a1 = min(a0 + tile, n)
        xa = x[a0:a1].astype(np.float32)
        for b0 in range(a0, n, tile):
            b1 = min(b0 + tile, n)
            g = xa @ x[b0:b1].astype(np.float32).T
            ii, jj = np.where(np.abs(g) > dot_thr)
            for i, j in zip(ii.tolist(), jj.tolist()):
                gi, gj = a0 + i, b0 + j
                if gi >= gj:
                    continue
                corr = float(g[i, j]) / n_bits
                flags.append({"i": gi, "j": gj, "corr": corr,
                              "z": abs(corr) * math.sqrt(n_bits)})
    return flags


def audit(manifests: list[str], *, max_lag: int, block: int) -> dict:
    """Run all three lanes over every dump; returns the report dict."""
    rows: list[dict] = []
    blocks: list[np.ndarray] = []
    block_origin: list[int] = []
    for mi, manifest in enumerate(manifests):
        suffix = ".manifest.jsonl"
        bin_hint = manifest[: -len(suffix)] if manifest.endswith(suffix) else manifest
        segs = load_manifest(manifest, bin_hint)
        for si, seg in enumerate(segs):
            data = segment_bytes(manifest, seg)
            vals = np.frombuffer(data, dtype=np.uint8).astype(np.float64)
            stats = spacing_stats(vals, max_lag)
            stats.update({"dump": mi, "segment": si, "time": seg["time"],
                          "device": seg["device"], "bytes": seg["len"]})
            rows.append(stats)
            for blk in bit_blocks(data, block):
                blocks.append(blk)
                block_origin.append(mi)

    n_lags = sum(r["n_lags"] for r in rows if r.get("verdict") == "ok")
    z_thr = bonferroni_z(n_lags)
    autocorr_fails = sorted(
        (r for r in rows if r.get("verdict") == "ok" and r["max_abs_z"] > z_thr),
        key=lambda r: -r["max_abs_z"],
    )
    dead = [r for r in rows if r.get("verdict") not in ("ok",)]

    x = np.stack(blocks) if len(blocks) >= 2 else np.zeros((0, block * 8), dtype=np.int8)
    # Bonferroni over the pair count for the Gram lane.
    n_pairs = x.shape[0] * (x.shape[0] - 1) // 2 if x.shape[0] >= 2 else 0
    gram_thr = bonferroni_z(n_pairs)
    flags = gram_flags(x, block * 8, max(gram_thr, 6.0)) if n_pairs else []

    return {
        "summary": {
            "dumps": len(manifests),
            "segments": len(rows),
            "blocks": int(x.shape[0]),
            "autocorr_z_threshold": round(z_thr, 3),
            "autocorr_fails": autocorr_fails[:20],
            "n_autocorr_fails": len(autocorr_fails),
            "dead_or_constant": dead,
            "gram_z_threshold": round(max(gram_thr, 6.0), 3),
            "gram_flags": flags[:20],
            "n_gram_flags": len(flags),
            "sf_white": round(SF_IDEAL, 4),
            "n_sf_outliers": sum(
                1 for r in rows
                if r.get("verdict") == "ok" and abs(r["spec_flat"] - SF_IDEAL) > 0.05
            ),
            "sf_outliers": [
                r for r in rows
                if r.get("verdict") == "ok" and abs(r["spec_flat"] - SF_IDEAL) > 0.05
            ],
        },
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline structure audit of record_dump.py dumps.")
    ap.add_argument("--manifest", action="append", required=True, dest="manifests",
                    help="a <out>.manifest.jsonl from record_dump.py (repeatable; "
                         "the Gram lane pools across all dumps given)")
    ap.add_argument("--max-lag", type=int, default=2048,
                    help="autocorrelation battery: largest lag per segment")
    ap.add_argument("--block", type=int, default=4096, help="bytes per Gram-lane block")
    ap.add_argument("--out", default="fleet_audit.json", help="report path")
    args = ap.parse_args(argv)

    try:
        report = audit(args.manifests, max_lag=args.max_lag, block=args.block)
    except (OSError, ValueError) as exc:
        print(f"fleet_audit: input error: {exc}", file=sys.stderr)
        return 2

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=str)
    print(json.dumps(report["summary"], indent=1, default=str))
    s = report["summary"]
    flagged = (s["n_autocorr_fails"] or s["n_gram_flags"]
               or s["dead_or_constant"] or s["sf_outliers"])
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
