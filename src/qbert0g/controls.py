"""PRNG control sources — keyed, reproducible, loudly NOT quantum.

These exist as matched statistical controls for the quantum devices in
experiment arms (never as an entropy substitute). A control holds no
state between draws: the bytes of one draw are a pure function of a key,
a position and the number of raw bytes the draw needs, so they do not
depend on concurrency, on the order requests arrive in, or on a restart.

The keyed generator (spec 2.6, the same definition as qr-sampler's
``entropy/seeded.py``)::

    G(key, position) = numpy.random.Generator(
        numpy.random.Philox(key=key, counter=[0, 0, 0, position]))

How the key and the position are chosen from a request (spec 8.2) is
:func:`keying_for`:

============  ==========  ==================================================  ==============
request       ``keying``  key                                                 position
============  ==========  ==================================================  ==============
a seed        ``seed``    the seed, as it is                                  ``token_index``
a reply id    ``reply``   ``sha256(control_seed ‖ 0x00 ‖ reply_id)[:16]``     ``token_index``
neither       ``nonce``   ``sha256(control_seed ‖ 0x00 ‖ nonce)[:16]``        0
============  ==========  ==================================================  ==============

``control_seed`` is the config's 128-bit seed as 16 big-endian bytes,
``reply_id`` is UTF-8, the nonce is 16 bytes the server draws for that
one request, and the 16-byte digest prefix is read as a big-endian
integer. Every value is written to the provenance record.

The three controls (spec 8.1), with ``raw_n`` the raw bytes of the draw:

- ``prng_uniform`` — ``G(key, position).bytes(raw_n)``.
- ``prng_resample`` — a matched control for a NON-uniform raw device
  stream: one contiguous window of ``raw_n`` bytes of a frozen recorded
  pool (``scripts/record_pool.py``), at offset
  ``int.from_bytes(G(key, position).bytes(8), "little") % (pool_bytes - raw_n + 1)``.
  A window is a real device read, so it carries the device's byte
  distribution AND its within-block correlation.
- ``prng_markov`` — the order-1 byte chain fitted to a card's
  fingerprint (npz model from ``scripts/fit_markov.py``), started from
  the model's initial distribution and stepped ``raw_n`` times with
  ``Philox(key=key, counter=[0, 0, 0, position]).random_raw(raw_n)``,
  one 64-bit draw per byte through the inverse CDF.

Conditioning, when asked, is applied to these bytes as to a card's.

Layering: imports nothing internal except :mod:`.config`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.random import Generator, Philox

from .config import ConfigError, ControlConfig

logger = logging.getLogger(__name__)

#: Transition/initial rows must sum to 1 within this tolerance.
_ROW_SUM_TOLERANCE = 1e-9

#: The ``keying`` values, in the order of the table above.
KEYINGS = ("seed", "reply", "nonce")

#: The generator named in every control's provenance fact.
GENERATOR = "philox;counter=[0,0,0,token_index]"

#: Philox keys and counter words are 128-bit / 64-bit unsigned.
_KEY_LIMIT = 1 << 128
_POSITION_LIMIT = 1 << 64

#: Bytes of the nonce of the third keying row.
NONCE_BYTES = 16


def _warn_not_quantum(config: ControlConfig) -> None:
    """Startup warning mirroring the MockDevice convention in devices.py."""
    logger.warning(
        "Control %s is a PRNG (%s) — pseudorandom, NOT quantum, NOT freshly "
        "measured. Keyed control source for experiment arms only.",
        config.id,
        config.type,
    )


# ── the keyed generator ──────────────────────────────────────────────────


def keyed_philox(key: int, position: int) -> Philox:
    """``Philox(key=key, counter=[0, 0, 0, position])`` — the bit generator of ``G``.

    ``key=`` is passed by name on purpose: Philox's first positional
    argument is a *seed*, which numpy hashes through SeedSequence.
    """
    if not 0 <= key < _KEY_LIMIT:
        raise ValueError(f"a Philox key is a 128-bit unsigned integer, got {key}")
    if not 0 <= position < _POSITION_LIMIT:
        raise ValueError(f"a position is a 64-bit unsigned integer, got {position}")
    return Philox(key=key, counter=[0, 0, 0, position])


def keyed_bytes(key: int, position: int, n: int) -> bytes:
    """``G(key, position).bytes(n)``: the uniform control's bytes."""
    if n <= 0:
        return b""
    return Generator(keyed_philox(key, position)).bytes(n)


def derive_key(control_seed: int, identity: bytes) -> int:
    """``sha256(control_seed ‖ 0x00 ‖ identity)[:16]`` as a big-endian integer."""
    digest = hashlib.sha256(control_seed.to_bytes(16, "big") + b"\x00" + identity).digest()
    return int.from_bytes(digest[:16], "big")


@dataclass(frozen=True)
class Keying:
    """The key and position of one control draw, and the facts that rebuild them."""

    keying: str  # "seed" | "reply" | "nonce"
    key: int
    position: int
    facts: dict = field(default_factory=dict)  # JSON-ready, merged into the provenance fact


def keying_for(
    control_seed: int,
    *,
    seed: int | None = None,
    reply_id: str = "",
    token_index: int = 0,
    nonce: bytes | None = None,
) -> Keying:
    """Choose key and position for one draw (the table of the module docstring).

    *nonce* is used only in the third row; the caller draws it (16 random
    bytes) once per request. It is required there.
    """
    if seed is not None:
        return Keying("seed", seed, token_index, {"seed": seed})
    control = {"control_seed": f"0x{control_seed:032x}"}
    if reply_id:
        key = derive_key(control_seed, reply_id.encode("utf-8"))
        return Keying("reply", key, token_index, control)
    if nonce is None or len(nonce) != NONCE_BYTES:
        raise ValueError(f"the nonce row needs a {NONCE_BYTES}-byte nonce")
    key = derive_key(control_seed, nonce)
    return Keying("nonce", key, 0, {**control, "nonce": nonce.hex()})


def key_from_fact(fact: dict) -> tuple[int, int]:
    """``(key, position)`` rebuilt from a control's provenance fact (offline replay)."""
    keying = fact.get("keying")
    position = int(fact["position"])
    if keying == "seed":
        return int(fact["seed"]), position
    control_seed = int(str(fact["control_seed"]), 16)
    if keying == "reply":
        return derive_key(control_seed, str(fact["reply_id"]).encode("utf-8")), position
    if keying == "nonce":
        return derive_key(control_seed, bytes.fromhex(str(fact["nonce"]))), position
    raise ValueError(f"unknown control keying {keying!r}")


# ── uniform ──────────────────────────────────────────────────────────────


def uniform_bytes(key: int, position: int, n: int) -> bytes:
    """The ``prng_uniform`` draw: ``G(key, position).bytes(n)``."""
    return keyed_bytes(key, position, n)


# ── markov ───────────────────────────────────────────────────────────────


def load_markov_model(path: str) -> tuple[np.ndarray, np.ndarray, dict, str]:
    """Load + validate an npz Markov model.

    Returns ``(initial, transition, meta, model_sha256)``. Raises
    :class:`ConfigError` on a missing file or an invalid model — the
    server must never start on a silently broken control.
    """
    model_path = Path(path)
    if not model_path.is_file():
        raise ConfigError(f"prng_markov model file not found: {path}")
    model_bytes = model_path.read_bytes()
    sha256 = hashlib.sha256(model_bytes).hexdigest()
    with np.load(model_path) as npz:
        missing = {"initial", "transition", "meta"} - set(npz.files)
        if missing:
            raise ConfigError(f"prng_markov model {path}: missing array(s) {sorted(missing)}")
        initial = np.asarray(npz["initial"], dtype=np.float64)
        transition = np.asarray(npz["transition"], dtype=np.float64)
        meta_raw = str(npz["meta"])
    if initial.shape != (256,):
        raise ConfigError(f"prng_markov model {path}: `initial` must be float64[256]")
    if transition.shape != (256, 256):
        raise ConfigError(f"prng_markov model {path}: `transition` must be float64[256,256]")
    if abs(float(initial.sum()) - 1.0) > _ROW_SUM_TOLERANCE:
        raise ConfigError(f"prng_markov model {path}: `initial` does not sum to 1")
    row_err = float(np.max(np.abs(transition.sum(axis=1) - 1.0)))
    if row_err > _ROW_SUM_TOLERANCE:
        raise ConfigError(
            f"prng_markov model {path}: `transition` rows must sum to 1 "
            f"(max deviation {row_err:.3e} > {_ROW_SUM_TOLERANCE})"
        )
    try:
        meta = json.loads(meta_raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"prng_markov model {path}: `meta` is not valid JSON") from exc
    return initial, transition, meta, sha256


def markov_bytes(
    cum_initial: np.ndarray, cum_transition: np.ndarray, key: int, position: int, n: int
) -> bytes:
    """The ``prng_markov`` draw: a fresh chain of *n* bytes for ``(key, position)``.

    The chain starts from the initial distribution on every draw (no
    state carries over) and takes one 64-bit raw draw per byte through
    the inverse CDF of the current row.
    """
    if n <= 0:
        return b""
    raws = keyed_philox(key, position).random_raw(n)
    out = bytearray()
    prev: int | None = None
    for raw in raws:
        u = float(raw) / 2**64
        row = cum_initial if prev is None else cum_transition[prev]
        byte = int(np.searchsorted(row, u, side="right"))
        if byte > 255:  # float rounding at the top of the CDF
            byte = 255
        out.append(byte)
        prev = byte
    return bytes(out)


def markov_model_bytes(model_path: str, key: int, position: int, n: int) -> bytes:
    """Offline regeneration of a ``prng_markov`` draw from the model file."""
    initial, transition, _, _ = load_markov_model(model_path)
    return markov_bytes(np.cumsum(initial), np.cumsum(transition, axis=1), key, position, n)


# ── resample ─────────────────────────────────────────────────────────────

#: A pool smaller than this cannot give a study meaningfully distinct
#: windows; refused at startup.
MIN_POOL_BYTES = 1_048_576


def resample_window_offset(key: int, position: int, pool_bytes: int, n: int) -> int:
    """Start offset of the window of *n* bytes for ``(key, position)``.

    ``int.from_bytes(G(key, position).bytes(8), "little")`` reduced modulo
    the number of valid start positions ``pool_bytes - n + 1``. The
    modulo bias is below 2**-30 for any pool this daemon accepts.
    """
    if n < 1 or n > pool_bytes:
        raise ValueError(
            f"prng_resample: a request must be between 1 and the pool size "
            f"({pool_bytes} bytes), got {n}"
        )
    word = int.from_bytes(keyed_bytes(key, position, 8), "little")
    return word % (pool_bytes - n + 1)


def resample_bytes(pool_path: str, key: int, position: int, n: int) -> tuple[bytes, int]:
    """``(window, offset)``: the ``prng_resample`` draw read from the pool file."""
    pool_bytes = Path(pool_path).stat().st_size
    offset = resample_window_offset(key, position, pool_bytes, n)
    with open(pool_path, "rb") as f:
        f.seek(offset)
        data = f.read(n)
    if len(data) != n:
        raise OSError(
            f"prng_resample pool {pool_path} is shorter than expected "
            f"(read {len(data)} of {n} bytes at offset {offset})"
        )
    return data, offset


def pool_sha256(path: str) -> tuple[int, str]:
    """``(size_bytes, sha256)`` of a recorded pool, streamed in 1 MiB chunks."""
    pool_path = Path(path)
    if not pool_path.is_file():
        raise ConfigError(f"prng_resample pool file not found: {path}")
    digest = hashlib.sha256()
    size = 0
    with open(pool_path, "rb") as f:
        while chunk := f.read(1_048_576):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


# ── the control ──────────────────────────────────────────────────────────


class Control:
    """One configured control: validated at startup, no state between draws.

    What it holds is fixed when the server starts (the config, a pool's
    size and sha256, a model's CDFs and sha256); :meth:`draw` changes
    none of it, so concurrent draws need no lock. ``kind`` is ``"prng"``
    — a control is never labelled quantum, the resampled one included
    (its bytes were once measured on a card, but which bytes are served
    is decided by a PRNG over a frozen pool).
    """

    kind = "prng"

    def __init__(self, config: ControlConfig) -> None:
        _warn_not_quantum(config)
        self.config = config
        self.control_seed = config.seed_int
        self.pool_bytes: int | None = None
        self.pool_sha256: str | None = None
        self.model_sha256: str | None = None
        self.meta: dict = {}
        self._cum_initial: np.ndarray | None = None
        self._cum_transition: np.ndarray | None = None
        if config.type == "prng_resample":
            self.pool_bytes, self.pool_sha256 = pool_sha256(config.pool)
            if self.pool_bytes < MIN_POOL_BYTES:
                raise ConfigError(
                    f"prng_resample pool {config.pool}: {self.pool_bytes} bytes is below "
                    f"the {MIN_POOL_BYTES}-byte minimum"
                )
        elif config.type == "prng_markov":
            initial, transition, self.meta, self.model_sha256 = load_markov_model(config.model)
            self._cum_initial = np.cumsum(initial)
            self._cum_transition = np.cumsum(transition, axis=1)

    @property
    def id(self) -> str:
        return self.config.id

    @property
    def type(self) -> str:
        return self.config.type

    def draw(self, key: int, position: int, n: int) -> tuple[bytes, dict]:
        """``(bytes, facts)`` of one draw of *n* raw bytes; *facts* are type-specific."""
        if self.config.type == "prng_uniform":
            return uniform_bytes(key, position, n), {}
        if self.config.type == "prng_resample":
            if Path(self.config.pool).stat().st_size != self.pool_bytes:
                raise OSError(f"prng_resample pool {self.config.pool} changed size since startup")
            data, offset = resample_bytes(self.config.pool, key, position, n)
            return data, {
                "pool_sha256": self.pool_sha256,
                "pool_bytes": self.pool_bytes,
                "window_offset": offset,
            }
        if self._cum_initial is None or self._cum_transition is None:
            raise RuntimeError(f"control {self.config.id!r}: no Markov model loaded")
        data = markov_bytes(self._cum_initial, self._cum_transition, key, position, n)
        return data, {"model_sha256": self.model_sha256}


def make_control(config: ControlConfig) -> Control:
    """Construct the control for a validated :class:`ControlConfig`."""
    return Control(config)


def regenerate(fact: dict, *, pool: str | None = None, model: str | None = None) -> bytes:
    """Offline: the raw block a control served, from its provenance fact alone.

    ``prng_resample`` needs the *pool* file and ``prng_markov`` the
    *model* file; their sha256 in the fact says which file was used.
    """
    key, position = key_from_fact(fact)
    n = int(fact["raw_bytes"])
    if "pool_sha256" in fact:
        if pool is None:
            raise ValueError("a prng_resample record needs the pool file")
        data, offset = resample_bytes(pool, key, position, n)
        if offset != int(fact["window_offset"]):
            raise ValueError(
                f"window offset {offset} differs from the recorded {fact['window_offset']} "
                "(a different pool?)"
            )
        return data
    if "model_sha256" in fact:
        if model is None:
            raise ValueError("a prng_markov record needs the model file")
        return markov_model_bytes(model, key, position, n)
    return uniform_bytes(key, position, n)
