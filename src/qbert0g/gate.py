"""Shared request pipeline: authenticate, enforce limits, measure.

Both gRPC services (``qrng.QuantumRNG`` and ``qr_entropy.EntropyService``)
funnel every request through :meth:`RequestGate.measure`, so auth, rate
limiting, byte caps, source routing (devices, PRNG controls, profiles —
via the :class:`~qbert0g.sources.SourceRouter`), provenance logging and
usage accounting behave identically regardless of which protocol a
client speaks.

No step of it waits for the database: keys and usage are asked of the
in-memory :class:`~qbert0g.accounting.Accounting`. The only disk write of
a request is its provenance record, an append without a sync.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import grpc

from .accounting import Accounting
from .affinity import PinError
from .baseline import Observation
from .config import RAW_REFERENCES, Config
from .profiles import (
    CONDITIONING_HEADER,
    ConditioningError,
    conditioning_from_metadata,
)
from .sources import (
    NO_CONTEXT,
    REQUEST_CLASSES,
    DrawContext,
    ProvenanceWriteError,
    SourceRead,
    SourceRouter,
    SourceUnavailableError,
)

logger = logging.getLogger(__name__)


class RateLimiter:
    """In-memory sliding-window rate limiter (per key, per minute).

    The window of a key is a queue of its request times, oldest first:
    a request drops the times that have left the window from the front
    and adds its own at the back, so its cost does not grow with the
    rate. Single event loop, no await inside: no lock is needed.
    """

    WINDOW_S = 60.0

    def __init__(self) -> None:
        self._request_times: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key_id: str, limit: int) -> bool:
        now = time.monotonic()
        window = self._request_times[key_id]
        while window and window[0] <= now - self.WINDOW_S:
            window.popleft()
        if len(window) >= limit:
            return False
        window.append(now)
        return True


@dataclass(frozen=True)
class Measurement:
    """One completed entropy measurement."""

    data: bytes
    device_id: str  # the SERVING source id: device, control, or profile
    timestamp_ns: int  # last contributing measurement (epoch ns); 0 when emission is off
    #: Canonical string of the conditioning APPLIED, set only when the
    #: request carried the conditioning header (the servicer echoes it in
    #: initial metadata); None for callers that sent nothing.
    conditioning_echo: str | None = None
    #: How a control keyed the draw ("seed" | "reply" | "nonce"); "" when
    #: a card or a profile served (a seed sent to either is ignored).
    keying: str = ""
    #: The raw draw's observation (statistic, both references) when a
    #: tracked source served a RAW request; None otherwise. A conditioned
    #: draw is observed too, but its statistic describes the raw bytes,
    #: not the served ones, so it does not travel in the response.
    observation: Observation | None = None
    #: ``(applied, mean, se)`` when the request asked frozen or sliding.
    reference: tuple[str, float, float] | None = None


class RequestGate:
    """Auth + limits + source read, shared by all gRPC services.

    The read step goes through the :class:`SourceRouter`, so API keys
    bind to ANY source id — device, PRNG control, or profile — with one
    unchanged validation pipeline. Byte caps, rate limits, and usage
    accounting apply to SERVED bytes; raw input consumption of profiles
    is a provenance fact, not a limits fact.

    A key bound to a pool (spec 6.2) is served one card per reply: the
    request's ``reply_id`` keeps it on its card, ``device`` pins a card of
    the pool (any other pin is ``INVALID_ARGUMENT``), and ``end_of_reply``
    ends the binding. The provenance record names the pool and how the
    card was chosen.

    Per-request conditioning (``aes128``, selected in request metadata —
    see profiles.py) is resolved HERE, in the same single path: the gate
    reads the raw bytes the transform needs, applies it, and records the
    parameters (the public key included) plus the sha256 of the raw block
    and of the served bytes in the one provenance record. The per-request
    byte cap is then checked against the RAW bytes read (it bounds what one
    request may pull off a device); daily usage still counts served bytes.
    """

    def __init__(self, config: Config, accounting: Accounting, router: SourceRouter) -> None:
        self._config = config
        self._accounting = accounting
        self._router = router
        self._rate_limiter = RateLimiter()

    async def measure(
        self,
        context: grpc.aio.ServicerContext,
        num_bytes: int,
        *,
        protocol: str,
        sequence_id: int | None = None,
        requested_source_id: str | None = None,
        provenance_extras: dict | Callable[[SourceRead], Awaitable[dict]] | None = None,
        draw: DrawContext | None = None,
    ) -> Measurement:
        """Validate the request end-to-end and read fresh bytes.

        Aborts the RPC (raising) with the appropriate status code on any
        failure; on success writes the provenance record, counts the usage
        (in memory) and returns a :class:`Measurement`. *protocol* / *sequence_id*
        exist solely for the provenance record.

        *requested_source_id* overrides the API key's source binding —
        honored ONLY for ``protocol="qr_purity"`` (the PurityService
        draw path) and only for ids in ``integration.sources``; any
        other combination aborts ``INVALID_ARGUMENT``. Defaults preserve
        the existing behavior exactly.

        *provenance_extras* is merged flat into the (single) provenance
        record. It may be a plain dict, or an async callable receiving
        the completed :class:`~qbert0g.sources.SourceRead` — the draw
        path needs extras (z, purity label, ...) that depend on the
        measured bytes, and "exactly one provenance record per request"
        forbids a second write. The callable runs after the read and
        before the record is written.

        *draw* is the request's per-token context (spec 2.3): it keys a
        PRNG control and is recorded in the provenance record. Callers
        that send none get the defaults (the nonce keying row).
        """
        config = self._config
        draw = draw or NO_CONTEXT

        # ── auth ────────────────────────────────────────────────────────
        metadata, key_info = await self._authenticate(context)

        # ── rate limit ──────────────────────────────────────────────────
        rate_limit = key_info.get("rate_limit")
        if rate_limit is None:
            rate_limit = config.limits.rate_limit_per_minute
        if not self._rate_limiter.allow(key_info["id"], rate_limit):
            await context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                f"Rate limit exceeded. Limit: {rate_limit} requests per minute.",
            )

        if draw.request_class not in REQUEST_CLASSES:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"request_class must be one of {', '.join(REQUEST_CLASSES)} "
                f"(empty means interactive), got {draw.request_class!r}",
            )

        # ── conditioning ────────────────────────────────────────────────
        try:
            conditioning = conditioning_from_metadata(metadata, config.conditioning)
        except ConditioningError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        if not conditioning.is_raw and protocol == "qr_purity":
            # Draw integrators are referenced to the RAW fingerprint of
            # the source; a conditioned block has a different baseline.
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "PurityService draws integrate raw blocks only — conditioning "
                "applies to the byte path (EntropyService / QuantumRNG)",
            )

        # ── raw reference (spec 5.5) ────────────────────────────────────
        if draw.reference and draw.reference not in RAW_REFERENCES:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"reference must be one of {', '.join(RAW_REFERENCES)} (empty means "
                f"ideal), got {draw.reference!r}",
            )
        # ``ideal`` does nothing on the server: the engine compares with
        # the fair byte, as before references existed.
        referenced = draw.reference in ("frozen", "sliding")
        if referenced and not conditioning.is_raw:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"reference {draw.reference!r} applies to raw draws only, and this "
                f"request asked conditioning {conditioning.canonical()}",
            )

        # ── byte caps ───────────────────────────────────────────────────
        if num_bytes < 1:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "requested byte count must be at least 1"
            )
        raw_bytes = conditioning.raw_bytes_needed(num_bytes)
        max_per_request = key_info.get("max_bytes_per_request")
        if max_per_request is None:
            max_per_request = config.limits.max_bytes_per_request
        if raw_bytes > max_per_request:
            detail = (
                ""
                if conditioning.is_raw
                else f" ({raw_bytes} raw bytes under {conditioning.canonical()})"
            )
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Request for {num_bytes} bytes{detail} exceeds the limit of "
                f"{max_per_request} bytes per request",
            )
        daily_limit = key_info.get("daily_byte_limit")
        if daily_limit is None:
            daily_limit = config.limits.max_bytes_per_day
        today_usage = self._accounting.usage_today(key_info["id"])
        if today_usage["bytes_served"] + num_bytes > daily_limit:
            await context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                f"Daily byte limit exceeded. Used: {today_usage['bytes_served']}, "
                f"Limit: {daily_limit}",
            )

        # ── source routing ──────────────────────────────────────────────
        if requested_source_id is not None:
            if protocol != "qr_purity":
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "per-request source selection is a PurityService draw feature",
                )
            if requested_source_id not in config.integration.sources:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"source {requested_source_id!r} is not drawable "
                    "(not in integration.sources)",
                )
            primary_source = requested_source_id
        else:
            primary_source = key_info["primary_device_id"]  # binds to ANY source id
            if primary_source == "*":
                primary_source = self._router.default_device_id()
                if primary_source is None:
                    await context.abort(grpc.StatusCode.UNAVAILABLE, "No devices available")

        # DRAW safety: a qr_purity draw must be served ONLY by a source in
        # integration.sources (fingerprint-loaded / drawable). Restricting
        # failover here means a busy draw card WAITS for itself rather than
        # mis-routing to a non-drawable sibling (e.g. the coherence-only
        # card) that would be rejected downstream with FAILED_PRECONDITION —
        # safe-by-default even when server.failover_enabled is true.
        allowed_devices = (
            set(config.integration.sources) if protocol == "qr_purity" else None
        )
        if referenced:
            # The reference belongs to the source that serves the draw
            # (R33): only a tracked source may serve it, and failover may
            # only reach another tracked source.
            if not self._router.tracks(primary_source):
                await context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    f"reference {draw.reference!r} needs a source with a baseline window "
                    f"(reference.sources); {primary_source!r} has none",
                )
            tracked = set(self._router.tracked_sources())
            allowed_devices = tracked if allowed_devices is None else allowed_devices & tracked
        try:
            read = await self._router.read(
                primary_source,
                raw_bytes,
                timeout=config.server.request_timeout,
                allowed_devices=allowed_devices,
                draw=draw,
            )
        except PinError as exc:
            # The request's ``device`` pin is not a card of the key's pool.
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except TimeoutError:
            await context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED, "Request timed out waiting for device"
            )
        except SourceUnavailableError as exc:
            logger.error("Source unavailable: %s", exc)
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except Exception as exc:
            logger.error("Source error: %s", exc)
            await context.abort(grpc.StatusCode.UNAVAILABLE, f"Source error: {exc}")

        reference: tuple[str, float, float] | None = None
        if referenced:
            if read.observation is None:
                await context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    f"reference {draw.reference!r} needs a source with a baseline window "
                    f"(reference.sources); {read.source_id!r} has none",
                )
            reference = read.observation.reference(draw.reference)

        timestamp_ns = read.timestamp_ns if self._config.freshness.emit_generation_timestamp else 0

        served = read.data
        if not conditioning.is_raw:
            served = conditioning.apply(read.data, num_bytes)

        extras = provenance_extras
        if callable(extras):
            # Draw-path extras depend on the measured bytes (integration
            # statistics); resolved here so the request still produces
            # exactly ONE provenance record. The callable aborts the RPC
            # itself on a draw-specific failure.
            extras = await extras(read)
        if not conditioning.is_raw:
            # Flat-merged like every other extra; absent on raw requests
            # so existing records keep their exact shape.
            extras = {
                **(extras or {}),
                "conditioning": conditioning.provenance(read.data, bytes(served)),
            }
        if reference is not None:
            applied, ref_mean, ref_se = reference
            extras = {
                **(extras or {}),
                "reference": {
                    "asked": draw.reference,
                    "applied": applied,
                    "mean": ref_mean,
                    "se": ref_se,
                },
            }

        try:
            self._router.record_provenance(
                read,
                protocol=protocol,
                served_bytes=num_bytes,
                sequence_id=sequence_id,
                api_key_id=key_info["id"],
                extras=extras,
                draw=draw,
            )
        except ProvenanceWriteError as exc:
            # provenance.strict: an unrecorded request must not be served.
            await context.abort(grpc.StatusCode.INTERNAL, str(exc))

        self._accounting.record(key_info["id"], num_bytes)
        return Measurement(
            data=bytes(served),
            device_id=read.source_id,
            timestamp_ns=timestamp_ns,
            conditioning_echo=(
                conditioning.canonical() if CONDITIONING_HEADER in metadata else None
            ),
            keying=read.keying,
            observation=read.observation if conditioning.is_raw else None,
            reference=reference,
        )

    async def end_of_reply(self, context: grpc.aio.ServicerContext, reply_id: str) -> bool:
        """Accept an ``end_of_reply`` message: authenticated, no read, no record.

        The message carries no bytes (``bytes_needed`` 0), so it touches
        neither the limits nor the usage ledger. When the key is bound to
        a pool, the reply's card binding ends, so the card counts one
        active reply less (spec 6.2). Returns whether a binding ended.
        """
        _metadata, key_info = await self._authenticate(context)
        released = self._router.release_reply(key_info["primary_device_id"], reply_id)
        logger.debug("end_of_reply for %r (binding released: %s)", reply_id, released)
        return released

    async def _authenticate(
        self, context: grpc.aio.ServicerContext
    ) -> tuple[dict[str, str], dict]:
        """``(metadata, key_info)`` of an authenticated call; aborts otherwise."""
        metadata = dict(context.invocation_metadata())
        api_key = metadata.get(self._config.auth.header, "")
        if not api_key:
            await context.abort(
                grpc.StatusCode.UNAUTHENTICATED,
                f"API key required (pass via metadata key {self._config.auth.header!r})",
            )
        key_info = await self._accounting.authenticate(api_key)
        if not key_info:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "Invalid API key")
        return metadata, key_info
