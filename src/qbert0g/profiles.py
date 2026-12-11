"""Profile transform library — pure, deterministic functions over bytes.

A profile is a named source defined as ``transform(inputs...)`` over
devices and/or PRNG controls (never other profiles). This module holds
the NORMATIVE transform semantics; reading the inputs, pairing, locks
and provenance belong to the SourceRouter (sources.py, upcoming).

Bit order (NORMATIVE): numpy ``unpackbits`` / ``packbits`` default —
**MSB first within each byte**. Bit 0 of a stream is the most
significant bit of byte 0. Pinned by tests/test_profiles.py.

Transforms:

- ``identity(a)`` — passthrough; exists so a profile id (with its
  provenance logging) can front a plain device.
- ``xnor(a, b)`` — agreement: output bit = 1 where the input bits
  agree; byte i = ``~(a[i] ^ b[i]) & 0xFF``. Consumes n bytes from
  EACH input per n output bytes.
- ``parity(a; taps, stride)`` — over the input bitstream r, output
  bit i = XOR of ``r[stride*i + t]`` for each tap t. Producing M output
  bits consumes ``stride*(M-1) + max(taps) + 1`` input bits.

- ``aes128_truncate(a; key, discard_bits)`` — request-selected
  conditioning (not a ``profiles:`` transform), as in the ANU QRNG
  extractor without its chaining, key renewal or secret: the input is
  cut into consecutive 16-byte blocks, each block is encrypted on its
  own with AES-128 under one public key, and only the FIRST
  ``(128 - discard_bits) / 8`` bytes of each result are kept and
  concatenated. At least 64 bits of every block are discarded. No
  chaining, no counter, no key renewal: the output is a pure function
  of the raw block and the key, which is what provenance replay
  re-checks.

Layering: imports nothing internal except :mod:`.config`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from .config import (
    AES_BLOCK_BYTES,
    CONDITIONING_MODES,
    DEFAULT_DISCARD_BITS,
    DEFAULT_KEY,
    DISCARD_BITS_ALLOWED,
    HALF_RULE_MESSAGE,
    RETIRED_CONDITIONING_MODE,
    RETIREMENT_MESSAGE,
    TRANSFORM_ARITY,
    ConditioningConfig,
    ProfileConfig,
    normalize_key,
)


def unpack_msb_first(data: bytes) -> np.ndarray:
    """Bytes → bit array in the NORMATIVE order (MSB first within each byte).

    The single unpack seam shared by the transforms and the CLI bitstream
    viewer, so every bit-level view of a stream agrees on bit order.
    """
    return np.unpackbits(np.frombuffer(data, np.uint8))


def identity(a: bytes) -> bytes:
    """Passthrough of one input."""
    return a


def xnor(a: bytes, b: bytes) -> bytes:
    """Agreement of two equal-length streams: output bit = 1 where they agree."""
    if len(a) != len(b):
        raise ValueError(f"xnor inputs must be equal length, got {len(a)} and {len(b)}")
    arr_a = np.frombuffer(a, dtype=np.uint8)
    arr_b = np.frombuffer(b, dtype=np.uint8)
    return np.bitwise_not(arr_a ^ arr_b).tobytes()


def parity_bits_needed(out_bytes: int, taps: Sequence[int], stride: int) -> int:
    """Input bits consumed to produce ``out_bytes`` of parity output."""
    m = out_bytes * 8
    return stride * (m - 1) + max(taps) + 1


def parity_bytes_needed(out_bytes: int, taps: Sequence[int], stride: int) -> int:
    """Input bytes consumed to produce ``out_bytes`` of parity output."""
    return (parity_bits_needed(out_bytes, taps, stride) + 7) // 8


def parity(raw: bytes, out_bytes: int, taps: Sequence[int], stride: int) -> bytes:
    """Tapped XOR decimation of the input bitstream (normative reference).

    Output bit i = XOR of input bits ``stride*i + t`` for each tap t,
    packed MSB-first. *raw* must hold at least
    :func:`parity_bits_needed` bits.
    """
    m = out_bytes * 8
    need = stride * (m - 1) + max(taps) + 1
    if len(raw) * 8 < need:
        raise ValueError(
            f"parity needs {need} input bits ({(need + 7) // 8} bytes) for "
            f"{out_bytes} output bytes, got {len(raw)} bytes"
        )
    bits = unpack_msb_first(raw)[:need]
    idx = stride * np.arange(m)
    out = np.zeros(m, np.uint8)
    for t in taps:
        out ^= bits[idx + t]
    return np.packbits(out).tobytes()


# ── request-selected conditioning ────────────────────────────────────────

#: gRPC request metadata keys selecting the conditioning of ONE call
#: (lower-case, as gRPC delivers them). Absent ``qr-conditioning`` means
#: ``raw`` — the daemon's behaviour is unchanged for callers that send
#: nothing.
CONDITIONING_HEADER = "qr-conditioning"
CONDITIONING_KEY_HEADER = "qr-conditioning-key"
CONDITIONING_DISCARD_BITS_HEADER = "qr-conditioning-discard-bits"
#: Initial-metadata key the daemon answers with: the canonical string of
#: the conditioning it APPLIED. A client that asked for a mode and does
#: not see it echoed must not use the bytes.
CONDITIONING_APPLIED_HEADER = "qr-conditioning-applied"
#: Headers of the retired hash conditioning: refused with the retirement
#: message, never ignored.
RETIRED_CONDITIONING_HEADERS = (
    "qr-conditioning-hash",
    "qr-conditioning-in-bytes",
    "qr-conditioning-keep-bytes",
)


class ConditioningError(ValueError):
    """An invalid or refused per-request conditioning selection."""


def kept_bytes_for(discard_bits: int) -> int:
    """Bytes served per 16-byte block when *discard_bits* are discarded."""
    return (AES_BLOCK_BYTES * 8 - discard_bits) // 8


def aes128_raw_bytes_needed(out_bytes: int, discard_bits: int) -> int:
    """Raw bytes consumed to produce *out_bytes* of aes128 output."""
    kept = kept_bytes_for(discard_bits)
    blocks = -(-out_bytes // kept)  # ceil
    return blocks * AES_BLOCK_BYTES


def aes128_truncate(raw: bytes, out_bytes: int, key: bytes, discard_bits: int) -> bytes:
    """Encrypt each block on its own, keep the head of each result (normative reference).

    Block i is ``raw[16*i : 16*(i+1)]``; its contribution is
    ``AES-128_key(block_i)[:kept]`` with ``kept = (128 - discard_bits) / 8``.
    Contributions are joined in block order and the result is cut to
    *out_bytes*. One ECB call over consecutive blocks is exactly "every
    block on its own under one key": no chaining, no counter, no key
    renewal. Raw bytes beyond the blocks needed are not read.
    """
    if discard_bits not in DISCARD_BITS_ALLOWED:
        raise ValueError(HALF_RULE_MESSAGE)
    if len(key) != AES_BLOCK_BYTES:
        raise ValueError(f"aes128 needs a 16-byte key, got {len(key)} bytes")
    need = aes128_raw_bytes_needed(out_bytes, discard_bits)
    if len(raw) < need:
        raise ValueError(
            f"aes128_truncate needs {need} input bytes for {out_bytes} output bytes, "
            f"got {len(raw)}"
        )
    encryptor = Cipher(algorithms.AES(key), modes.ECB()).encryptor()  # noqa: S305 - per-block by design
    encrypted = encryptor.update(bytes(raw[:need])) + encryptor.finalize()
    rows = np.frombuffer(encrypted, dtype=np.uint8).reshape(-1, AES_BLOCK_BYTES)
    kept = rows[:, : kept_bytes_for(discard_bits)]
    return kept.tobytes()[:out_bytes]


@dataclass(frozen=True)
class Conditioning:
    """The validated conditioning of one request.

    ``raw`` carries no parameters. ``aes128`` carries the key (16 bytes,
    public) and the bits discarded per block; see the module docstring
    for the normative definition.
    """

    mode: str = "raw"
    key: bytes = b""
    discard_bits: int = 0

    @property
    def is_raw(self) -> bool:
        return self.mode == "raw"

    @property
    def key_hex(self) -> str:
        return self.key.hex()

    @property
    def kept_bytes(self) -> int:
        """Bytes served per 16-byte block (0 for raw)."""
        return 0 if self.is_raw else kept_bytes_for(self.discard_bits)

    def canonical(self) -> str:
        """The echo / provenance string, e.g. ``aes128;0000...0000;80``."""
        if self.is_raw:
            return "raw"
        return f"{self.mode};{self.key_hex};{self.discard_bits}"

    def raw_bytes_needed(self, out_bytes: int) -> int:
        """Raw bytes to read from the source to serve *out_bytes*."""
        if self.is_raw:
            return out_bytes
        return aes128_raw_bytes_needed(out_bytes, self.discard_bits)

    def apply(self, raw: bytes, out_bytes: int) -> bytes:
        """Condition *raw* down to exactly *out_bytes* bytes."""
        if self.is_raw:
            return raw
        return aes128_truncate(raw, out_bytes, self.key, self.discard_bits)

    def provenance(self, raw: bytes, served: bytes) -> dict:
        """The provenance fact: the parameters, the raw block's and the served bytes' sha256.

        Replay: re-apply the transform to the raw block (regenerated for
        a PRNG control, recorded for a card dump) and compare its sha256
        with ``served_sha256``. The key is public and recorded in full.
        """
        return {
            "mode": self.mode,
            "key": self.key_hex,
            "discard_bits": self.discard_bits,
            "raw_bytes": len(raw),
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "served_sha256": hashlib.sha256(served).hexdigest(),
        }


RAW = Conditioning()

#: The default conditioning every surface starts with: AES-128 under the
#: zero key, 80 bits discarded (48 served) per block.
AES128_DEFAULT = Conditioning("aes128", bytes.fromhex(DEFAULT_KEY), DEFAULT_DISCARD_BITS)


def validate_conditioning(conditioning: Conditioning, config: ConditioningConfig) -> None:
    """Check a selection against the normative rules and the operator's bounds."""
    if conditioning.mode == RETIRED_CONDITIONING_MODE:
        raise ConditioningError(RETIREMENT_MESSAGE)
    if conditioning.mode not in CONDITIONING_MODES:
        raise ConditioningError(
            f"conditioning mode must be one of {sorted(CONDITIONING_MODES)}, "
            f"got {conditioning.mode!r}"
        )
    if conditioning.is_raw:
        return
    if not config.allow_request:
        raise ConditioningError(
            "per-request conditioning is disabled on this server "
            "(conditioning.allow_request: false)"
        )
    if conditioning.mode not in config.modes:
        raise ConditioningError(
            f"conditioning mode {conditioning.mode!r} is not enabled on this server "
            f"(conditioning.modes: {list(config.modes)})"
        )
    if len(conditioning.key) != AES_BLOCK_BYTES:
        raise ConditioningError(
            "conditioning key must be exactly 128 bits (32 hexadecimal characters), "
            f"got {len(conditioning.key) * 8} bits"
        )
    if not config.key_permitted(conditioning.key_hex):
        raise ConditioningError(
            f"conditioning key {conditioning.key_hex} is not permitted on this server "
            "(conditioning.keys)"
        )
    if conditioning.discard_bits not in DISCARD_BITS_ALLOWED:
        raise ConditioningError(HALF_RULE_MESSAGE)
    if conditioning.discard_bits not in config.discard_bits:
        raise ConditioningError(
            f"discard_bits {conditioning.discard_bits} is not permitted on this server "
            f"(conditioning.discard_bits: {list(config.discard_bits)})"
        )


def conditioning_from_metadata(
    metadata: Mapping[str, str | bytes], config: ConditioningConfig
) -> Conditioning:
    """Parse + validate the conditioning headers of one request.

    No header at all is ``raw``. Parameter headers without the mode
    header, or parameters on a ``raw`` request, are refused: a selection
    is either complete or absent, never half-applied. The retired mode
    and its headers are refused with the retirement message.
    """

    def text(key: str) -> str | None:
        value = metadata.get(key)
        if value is None:
            return None
        return value.decode("ascii", "replace") if isinstance(value, bytes) else str(value)

    retired = sorted(k for k in RETIRED_CONDITIONING_HEADERS if text(k) is not None)
    mode = text(CONDITIONING_HEADER)
    if retired or mode == RETIRED_CONDITIONING_MODE:
        raise ConditioningError(RETIREMENT_MESSAGE)
    params = {
        key: text(key) for key in (CONDITIONING_KEY_HEADER, CONDITIONING_DISCARD_BITS_HEADER)
    }
    given = sorted(k for k, v in params.items() if v is not None)
    if mode is None or mode == "raw":
        if given:
            raise ConditioningError(
                f"conditioning parameter(s) {given} sent without {CONDITIONING_HEADER}: aes128"
            )
        return RAW
    if mode not in CONDITIONING_MODES:
        raise ConditioningError(
            f"conditioning mode must be one of {sorted(CONDITIONING_MODES)}, got {mode!r}"
        )

    key_text = params[CONDITIONING_KEY_HEADER]
    try:
        key_hex = normalize_key(config.default_key if key_text is None else key_text)
    except ValueError as exc:
        raise ConditioningError(str(exc)) from None

    bits_text = params[CONDITIONING_DISCARD_BITS_HEADER]
    if bits_text is None:
        discard_bits = config.default_discard_bits
    else:
        try:
            discard_bits = int(bits_text.strip())
        except ValueError:
            raise ConditioningError(HALF_RULE_MESSAGE) from None

    conditioning = Conditioning(mode=mode, key=bytes.fromhex(key_hex), discard_bits=discard_bits)
    validate_conditioning(conditioning, config)
    return conditioning


@dataclass(frozen=True)
class Profile:
    """A validated profile bound to its transform.

    Thin descriptor over a :class:`~qbert0g.config.ProfileConfig`:
    knows how many raw bytes each input must contribute for a given
    output size and applies the transform. Input *reading* (locks,
    pairing, chunk timestamps) is the SourceRouter's job.
    """

    config: ProfileConfig

    @property
    def id(self) -> str:
        return self.config.id

    @property
    def transform(self) -> str:
        return self.config.transform

    @property
    def inputs(self) -> list[str]:
        return self.config.inputs

    @property
    def arity(self) -> int:
        return TRANSFORM_ARITY[self.config.transform]

    def raw_bytes_needed(self, out_bytes: int) -> int:
        """Raw bytes required from EACH input to serve *out_bytes*."""
        if self.config.transform == "parity":
            return parity_bytes_needed(out_bytes, self.config.taps, self.config.stride)
        return out_bytes

    def apply(self, inputs: Sequence[bytes], out_bytes: int) -> bytes:
        """Apply the transform to raw input blocks; returns *out_bytes* bytes."""
        if len(inputs) != self.arity:
            raise ValueError(
                f"profile {self.id!r} ({self.config.transform}) takes "
                f"{self.arity} input(s), got {len(inputs)}"
            )
        if self.config.transform == "identity":
            return identity(inputs[0])
        if self.config.transform == "xnor":
            return xnor(inputs[0], inputs[1])
        return parity(inputs[0], out_bytes, self.config.taps, self.config.stride)
