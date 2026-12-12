"""Per-source statistical fingerprints for the QPI integration layer.

A fingerprint is a small JSON file, fitted OFFLINE from raw device
dumps by ``scripts/fit_fingerprint.py``, that freezes a source's
baseline statistics: ones-fraction, byte mean/std, bit autocorrelation
at a fixed lag set, and the precomputed effective-sample-size factor

    ``neff_factor = 1 / (1 + 2 * sum(rho_k))``

used by the integrators to correct standard errors for serial
correlation. Baselines are **frozen at load** â€” there is no runtime
adaptation (a drifting baseline absorbs exactly the sustained signal
the integrators exist to see). Re-characterization is an operator
action between runs.

Validation is loud (:class:`~qbert0g.config.ConfigError`), including a
cross-check that the stored ``neff_factor`` matches the stored ACF
within ``1e-6`` â€” a silently hand-edited file is refused. The file's
SHA-256 is returned alongside the fingerprint so every draw's
provenance record can pin exactly which baseline was in force.

Two schemas. A file without ``schema`` (version 1) holds the keys above
and serves PurityService draws only. Version 2 (``"schema": 2``) adds
what a referenced raw draw of the byte path needs (spec 5.2):

- ``byte_acf``               byte autocorrelation at lags 1 to 16
- ``byte_neff_factor``       ``1 / (1 + 2 * sum(byte_acf))``, cross-checked
  on load like ``neff_factor``
- ``draw_sd``                measured standard deviation of the draw mean
  at characterised draw sizes: ``{"4800": {"sd": ..., "blocks": ...}}``
- ``block_min_entropy_bits`` min-entropy estimate of a 16-byte block
- ``device_mode``            the device's post-processing mode at the dumps

``neff_factor`` (bit lags) keeps serving ``bit_z``; ``byte_neff_factor``
and ``draw_sd`` serve :meth:`Fingerprint.sd`, the scale of a draw mean.

Layering: this module imports ``config`` only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import QF_TIERS, Config, ConfigError

#: Stored-vs-recomputed neff_factor tolerance (refuse edited files).
NEFF_TOLERANCE = 1e-6

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

#: Lags of ``byte_acf`` in a version 2 file (spec 5.2).
BYTE_ACF_LAGS = tuple(range(1, 17))

#: Schema versions this module reads; a file without ``schema`` is 1.
SCHEMAS = (1, 2)

_V2_KEYS = {
    "schema",
    "byte_acf",
    "byte_neff_factor",
    "draw_sd",
    "block_min_entropy_bits",
    "device_mode",
}

_REQUIRED_KEYS = {
    "device_id",
    "firmware",
    "ones_fraction",
    "byte_mean",
    "byte_std",
    "bit_acf",
    "neff_factor",
    "quantum_fraction_tier",
    "source_dumps_sha256",
    "fitted_utc",
    "session_ref",
}


@dataclass(frozen=True)
class Fingerprint:
    """A frozen statistical baseline for one entropy source."""

    device_id: str
    firmware: str
    ones_fraction: float  # P(bit = 1), in (0, 1)
    byte_mean: float  # uint8 mean, in [0, 255]
    byte_std: float  # uint8 population std, > 0
    bit_acf: dict[int, float]  # lag -> rho
    neff_factor: float  # 1 / (1 + 2*sum(rho_k)), precomputed by the fit script
    quantum_fraction_tier: str  # in QF_TIERS
    source_dumps_sha256: tuple[str, ...]
    fitted_utc: str
    session_ref: str
    # ── version 2 (spec 5.2); defaults describe a version 1 file ─────────
    schema: int = 1
    byte_acf: dict[int, float] = field(default_factory=dict)  # lag 1..16 -> rho
    byte_neff_factor: float | None = None  # 1 / (1 + 2*sum(byte_acf))
    draw_sd: dict[int, DrawSd] = field(default_factory=dict)  # draw size -> measured sd
    block_min_entropy_bits: float | None = None
    device_mode: str | None = None

    @property
    def serves_reference(self) -> bool:
        """True for a version 2 file: it can serve a referenced raw draw."""
        return self.schema >= 2

    def sd(self, n: int) -> float:
        """Standard deviation of the mean of *n* raw bytes (spec 5.2).

        The measured ``draw_sd[n]`` when the source was characterised at
        that size, else the model ``byte_std / sqrt(n * byte_neff_factor)``.
        Only a version 2 fingerprint has either.
        """
        if not self.serves_reference or self.byte_neff_factor is None:
            raise ValueError(
                f"fingerprint of {self.device_id!r} is version {self.schema}; "
                "the scale of a draw mean needs version 2"
            )
        if n < 1:
            raise ValueError(f"draw size must be >= 1, got {n}")
        measured = self.draw_sd.get(n)
        if measured is not None:
            return measured.sd
        return self.byte_std / math.sqrt(n * self.byte_neff_factor)


@dataclass(frozen=True)
class DrawSd:
    """A measured standard deviation of the draw mean at one draw size."""

    sd: float
    blocks: int  # number of draws of that size it was measured on


def neff_factor_from_acf(bit_acf: dict[int, float], *, name: str = "bit_acf") -> float:
    """``1 / (1 + 2*sum(rho_k))`` â€” the fit script's exact arithmetic.

    Raises :class:`ConfigError` when the ACF sum leaves no positive
    effective sample size (``1 + 2*sum <= 0``): such a fingerprint
    cannot correct any standard error and must be refused. *name* is
    the key the ACF came from, for the message.
    """
    denominator = 1.0 + 2.0 * sum(bit_acf.values())
    if denominator <= 0.0:
        raise ConfigError(
            f"fingerprint: {name} sum {sum(bit_acf.values()):.6f} leaves no positive "
            "effective sample size (1 + 2*sum(rho) <= 0)"
        )
    return 1.0 / denominator


def load_fingerprint(path: str) -> tuple[Fingerprint, str]:
    """Load and validate one fingerprint JSON.

    Returns ``(fingerprint, file_sha256)``; the hash is attached to
    every draw's provenance record. Any missing/unknown/invalid field
    â€” including a ``neff_factor`` inconsistent with the stored ACF â€”
    raises :class:`ConfigError`.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigError(f"fingerprint: file not found: {path}")
    raw = file_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"fingerprint {path}: not valid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"fingerprint {path}: top level must be a JSON object")
    schema = data.get("schema", 1)
    if isinstance(schema, bool) or schema not in SCHEMAS:
        raise ConfigError(
            f"fingerprint {path}: schema must be one of {list(SCHEMAS)}, got {schema!r}"
        )
    required = _REQUIRED_KEYS | _V2_KEYS if schema == 2 else _REQUIRED_KEYS
    missing = required - set(data)
    if missing:
        raise ConfigError(f"fingerprint {path}: missing key(s) {sorted(missing)}")
    allowed = required | {"schema"}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"fingerprint {path}: unknown key(s) {sorted(unknown)}")

    ones_fraction = _as_float(path, "ones_fraction", data["ones_fraction"])
    if not 0.0 < ones_fraction < 1.0:
        raise ConfigError(
            f"fingerprint {path}: ones_fraction must be in (0, 1), got {ones_fraction}"
        )
    byte_mean = _as_float(path, "byte_mean", data["byte_mean"])
    if not 0.0 <= byte_mean <= 255.0:
        raise ConfigError(f"fingerprint {path}: byte_mean must be in [0, 255], got {byte_mean}")
    byte_std = _as_float(path, "byte_std", data["byte_std"])
    if byte_std <= 0.0:
        raise ConfigError(f"fingerprint {path}: byte_std must be > 0, got {byte_std}")

    bit_acf = _parse_acf(path, "bit_acf", data["bit_acf"])
    neff_factor = _as_float(path, "neff_factor", data["neff_factor"])
    if neff_factor <= 0.0:
        raise ConfigError(f"fingerprint {path}: neff_factor must be > 0, got {neff_factor}")
    expected_neff = neff_factor_from_acf(bit_acf)
    if abs(neff_factor - expected_neff) > NEFF_TOLERANCE:
        raise ConfigError(
            f"fingerprint {path}: stored neff_factor {neff_factor!r} does not match the "
            f"stored bit_acf (expected {expected_neff:.9f} within {NEFF_TOLERANCE}) â€” "
            "refusing a silently edited file; re-fit with scripts/fit_fingerprint.py"
        )

    tier = str(data["quantum_fraction_tier"])
    if tier not in QF_TIERS:
        raise ConfigError(
            f"fingerprint {path}: quantum_fraction_tier must be one of {sorted(QF_TIERS)}, "
            f"got {tier!r}"
        )

    dumps = data["source_dumps_sha256"]
    if not isinstance(dumps, list) or not all(
        isinstance(h, str) and _SHA256_RE.match(h) for h in dumps
    ):
        raise ConfigError(
            f"fingerprint {path}: source_dumps_sha256 must be a list of sha256 hex digests"
        )

    fingerprint = Fingerprint(
        device_id=str(data["device_id"]),
        firmware=str(data["firmware"]),
        ones_fraction=ones_fraction,
        byte_mean=byte_mean,
        byte_std=byte_std,
        bit_acf=bit_acf,
        neff_factor=neff_factor,
        quantum_fraction_tier=tier,
        source_dumps_sha256=tuple(dumps),
        fitted_utc=str(data["fitted_utc"]),
        session_ref=str(data["session_ref"]),
        **(_parse_v2(path, data) if schema == 2 else {}),
    )
    return fingerprint, sha256


def _parse_v2(path: str, data: dict) -> dict:
    """The version 2 fields, validated; keyword arguments of :class:`Fingerprint`."""
    byte_acf = _parse_acf(path, "byte_acf", data["byte_acf"])
    if tuple(sorted(byte_acf)) != BYTE_ACF_LAGS:
        raise ConfigError(
            f"fingerprint {path}: byte_acf must hold lags 1 to 16 exactly, "
            f"got {sorted(byte_acf)}"
        )
    byte_neff = _as_float(path, "byte_neff_factor", data["byte_neff_factor"])
    if byte_neff <= 0.0:
        raise ConfigError(f"fingerprint {path}: byte_neff_factor must be > 0, got {byte_neff}")
    expected = neff_factor_from_acf(byte_acf, name="byte_acf")
    if abs(byte_neff - expected) > NEFF_TOLERANCE:
        raise ConfigError(
            f"fingerprint {path}: stored byte_neff_factor {byte_neff!r} does not match the "
            f"stored byte_acf (expected {expected:.9f} within {NEFF_TOLERANCE}): "
            "refusing a silently edited file; re-fit the fingerprint"
        )

    raw_sd = data["draw_sd"]
    if not isinstance(raw_sd, dict):
        raise ConfigError(f"fingerprint {path}: draw_sd must be an object of draw size -> entry")
    draw_sd: dict[int, DrawSd] = {}
    for key, entry in raw_sd.items():
        try:
            size = int(key)
        except (TypeError, ValueError):
            raise ConfigError(
                f"fingerprint {path}: draw_sd size {key!r} is not an integer"
            ) from None
        if size < 1:
            raise ConfigError(f"fingerprint {path}: draw_sd size {size} must be >= 1")
        if not isinstance(entry, dict) or set(entry) != {"sd", "blocks"}:
            raise ConfigError(
                f'fingerprint {path}: draw_sd["{size}"] must be {{"sd": ..., "blocks": ...}}'
            )
        sd = _as_float(path, f"draw_sd[{size}].sd", entry["sd"])
        if sd <= 0.0:
            raise ConfigError(f"fingerprint {path}: draw_sd[{size}].sd must be > 0, got {sd}")
        blocks = entry["blocks"]
        if isinstance(blocks, bool) or not isinstance(blocks, int) or blocks < 2:
            raise ConfigError(
                f"fingerprint {path}: draw_sd[{size}].blocks must be an integer >= 2, "
                f"got {blocks!r}"
            )
        draw_sd[size] = DrawSd(sd=sd, blocks=blocks)

    min_entropy = _as_float(path, "block_min_entropy_bits", data["block_min_entropy_bits"])
    if not 0.0 < min_entropy <= 128.0:
        raise ConfigError(
            f"fingerprint {path}: block_min_entropy_bits must be in (0, 128], got {min_entropy}"
        )
    device_mode = data["device_mode"]
    if not isinstance(device_mode, str) or not device_mode:
        raise ConfigError(f"fingerprint {path}: device_mode must be a non-empty string")
    return {
        "schema": 2,
        "byte_acf": byte_acf,
        "byte_neff_factor": byte_neff,
        "draw_sd": draw_sd,
        "block_min_entropy_bits": min_entropy,
        "device_mode": device_mode,
    }


def load_config_fingerprints(config: Config) -> dict[str, tuple[Fingerprint, str]]:
    """Load the fingerprint of every ``integration.sources`` id.

    The startup half of FR-Q3: config parsing already guaranteed each
    source id declares a ``fingerprint:`` path; here the files must
    exist, load, and validate â€” otherwise :class:`ConfigError` and the
    server does not start. Returns ``{source_id: (fingerprint, sha256)}``.
    """
    path_by_id = {d.id: d.fingerprint for d in config.devices}
    path_by_id.update({c.id: c.fingerprint for c in config.controls})
    loaded: dict[str, tuple[Fingerprint, str]] = {}
    for source_id in config.integration.sources:
        path = path_by_id.get(source_id, "")
        if not path:  # unreachable after config validation; fail loud anyway
            raise ConfigError(
                f"integration: sources entry {source_id!r} has no `fingerprint:` path"
            )
        try:
            loaded[source_id] = load_fingerprint(path)
        except ConfigError as exc:
            raise ConfigError(f"integration: sources entry {source_id!r}: {exc}") from exc
    return loaded


def load_reference_fingerprints(config: Config) -> dict[str, tuple[Fingerprint, str]]:
    """Load the fingerprint of every ``reference.sources`` id (spec 5.4).

    Each must be a version 2 file, or :class:`ConfigError` and the
    server does not start: a referenced raw draw needs the scale of a
    draw mean, which a version 1 file does not have.
    """
    path_by_id = {d.id: d.fingerprint for d in config.devices}
    path_by_id.update({c.id: c.fingerprint for c in config.controls})
    loaded: dict[str, tuple[Fingerprint, str]] = {}
    for source_id in config.reference.sources:
        path = path_by_id.get(source_id, "")
        if not path:  # unreachable after config validation; fail loud anyway
            raise ConfigError(f"reference: sources entry {source_id!r} has no `fingerprint:` path")
        try:
            fingerprint, sha256 = load_fingerprint(path)
        except ConfigError as exc:
            raise ConfigError(f"reference: sources entry {source_id!r}: {exc}") from exc
        if not fingerprint.serves_reference:
            raise ConfigError(
                f"reference: sources entry {source_id!r}: fingerprint {path} is version "
                f"{fingerprint.schema}; a tracked source needs a version 2 fingerprint "
                "(byte_acf, byte_neff_factor, draw_sd, block_min_entropy_bits, device_mode)"
            )
        loaded[source_id] = (fingerprint, sha256)
    return loaded


def _as_float(path: str, key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"fingerprint {path}: {key} must be a number, got {value!r}")
    return float(value)


def _parse_acf(path: str, name: str, raw: object) -> dict[int, float]:
    """JSON object keys are strings; lags must parse to positive ints."""
    if not isinstance(raw, dict) or not raw:
        raise ConfigError(f"fingerprint {path}: {name} must be a non-empty lag->rho object")
    acf: dict[int, float] = {}
    for key, value in raw.items():
        try:
            lag = int(key)
        except (TypeError, ValueError):
            raise ConfigError(
                f"fingerprint {path}: {name} lag {key!r} is not an integer"
            ) from None
        if lag < 1:
            raise ConfigError(f"fingerprint {path}: {name} lag {lag} must be >= 1")
        rho = _as_float(path, f"{name}[{lag}]", value)
        if not -1.0 < rho < 1.0:
            raise ConfigError(
                f"fingerprint {path}: {name}[{lag}] must be in (-1, 1), got {rho}"
            )
        acf[lag] = rho
    return acf
