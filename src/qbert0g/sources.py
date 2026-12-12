"""SourceRouter — one id namespace over devices, PRNG controls, and profiles.

The router is the single read seam behind :class:`~qbert0g.gate.RequestGate`:

- **Plain device ids** delegate to :meth:`DeviceManager.read_bytes`
  unchanged — failover, locking and freshness behave exactly as before
  the router existed.
- **Control ids** serve keyed PRNG bytes (:mod:`.controls`). A control
  holds no state between draws: the key and the position come from the
  request's :class:`DrawContext` (seed, reply id, token index), or from a
  nonce drawn for the request when it carries neither, so the bytes of a
  draw never depend on concurrency, arrival order or a restart.
- **Pool ids** (spec 6.2) serve one card per reply: :class:`~qbert0g.affinity.
  ReplyAffinity` picks or recalls the reply's card, and the router reads
  that card alone, waiting on its lock in the request's rank. A pool never
  fails over: a failed card is ``UNAVAILABLE`` for the rest of its reply.
- **Profile ids** read their inputs and apply the transform
  (:mod:`.profiles`). Profiles NEVER fail over: an unavailable input
  fails the request (``SourceUnavailableError`` → gRPC ``UNAVAILABLE``)
  — an experiment arm must never silently change composition.

Paired quantum-quantum reads (xnor of two devices) acquire the two
device locks in lexicographic id order (fixed deadlock rule), flush each
device once at request start, then read alternating chunks of
``profiles_defaults.chunk_bytes`` with a monotonic-ns timestamp per
chunk. ``max_pair_skew_ns`` over ``profiles_defaults.max_skew_ns`` is
served anyway but logged at WARNING — the data is not wrong, the
simultaneity bound is just looser than intended.

Every served request also produces one provenance record
(:class:`ProvenanceLog`, append-only JSONL): per-input ``kind``
(``"quantum"`` / ``"prng"`` / ``"mock"``) makes any pseudorandom or mock
involvement explicit and greppable. A provenance write failure never
fails the request unless ``provenance.strict`` is set.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from .affinity import NoCardError, PinError, ReplyAffinity
from .baseline import BaselineTracker, Observation
from .config import Config
from .controls import GENERATOR, NONCE_BYTES, Control, keying_for, make_control
from .devices import (
    RANK_INTERACTIVE,
    DeviceManager,
    DeviceState,
    DeviceStatus,
    DeviceUnavailableError,
    rank_for,
)
from .profiles import Profile

logger = logging.getLogger(__name__)


#: Request classes (spec 2.1). An empty class on the wire means interactive.
REQUEST_CLASSES = ("interactive", "research")


@dataclass(frozen=True)
class DrawContext:
    """The per-token facts of one request (spec 2.3), as the router sees them.

    Callers that send no context (the public ``qrng`` service, ``profiles
    pull``, an older client) get the defaults, which select the nonce
    keying row for a control. ``reference`` is acted on by the gate (the
    raw instrument); ``device`` is the card pin of a pooled read.
    """

    reply_id: str = ""
    token_index: int = 0
    seed: int | None = None  # set only when the request had ``has_seed``
    request_class: str = "interactive"
    reference: str = ""
    device: str = ""

    def record(self) -> dict:
        """The context fields every provenance record carries."""
        return {
            "reply_id": self.reply_id or None,
            "token_index": self.token_index,
            "request_class": self.request_class,
        }


NO_CONTEXT = DrawContext()


class SourceUnavailableError(RuntimeError):
    """A profile input (or the source itself) is unavailable — no failover."""


class ProvenanceWriteError(RuntimeError):
    """Provenance write failed with ``provenance.strict: true`` set."""


@dataclass(frozen=True)
class SourceRead:
    """One completed read through the router, with its provenance facts."""

    data: bytes
    source_id: str  # serving id: profile/control id, or actual device after failover
    timestamp_ns: int  # epoch ns of the last contributing measurement
    transform: str | None  # profile transform name; None for plain devices/controls
    inputs: list[dict]  # per-input provenance facts (JSON-ready)
    max_pair_skew_ns: int | None  # paired device reads only
    #: "seed" | "reply" | "nonce" when a control served the read; "" for
    #: a card or a profile (a seed sent to either is ignored).
    keying: str = ""
    #: The serving source's observation when it is tracked (spec 5.4);
    #: None for an untracked source and for a profile, whose tracked
    #: inputs carry theirs in their input facts.
    observation: Observation | None = None
    #: The pool id and how its card was chosen ("new" | "bound" |
    #: "pinned") on a pooled read; None otherwise.
    pool: str | None = None
    affinity: str | None = None


@dataclass(frozen=True)
class WatchSample:
    """One raw sample for the CLI bitstream viewer (``sources watch``).

    Produced by :meth:`SourceRouter.watch_read` through the exact
    paired/locked read choreography the serving path uses — the viewer
    observes real serving behavior, not a parallel implementation.
    """

    chunks: list[bytes]  # one raw chunk per requested source id, in id order
    capture_ns: list[int]  # monotonic-ns capture timestamp per chunk
    skew_ns: int | None  # |t_A - t_B| for paired reads; None for single


class ProvenanceLog:
    """Append-only JSONL, one record per served request.

    Writes are small and synchronous (open-append-close per record) so a
    crashed server never holds a half-written buffer. A write failure
    logs ERROR and the request proceeds — unless ``strict``, which
    raises :class:`ProvenanceWriteError` so the gate fails the request
    (study runs must not serve unrecorded bytes).

    The log is bounded: ``max_bytes`` per file and ``keep_files`` archives,
    ``<path>.1`` the newest. ``max_bytes=0`` never rotates. A failed
    rotation is a failed write.

    Deferred (spec §12): a rolling statistics monitor (per-source
    bit-position / ACF windows) would hook here; the JSONL already
    carries enough to compute those offline.
    """

    def __init__(self, path: str, strict: bool, max_bytes: int = 0, keep_files: int = 0) -> None:
        self._path = path
        self._strict = strict
        self._max_bytes = max_bytes
        self._keep_files = keep_files

    def _rotate_if_full(self, incoming: int) -> None:
        """Make room for *incoming* bytes: shift the archives, drop the oldest."""
        if not self._max_bytes:
            return
        try:
            if os.path.getsize(self._path) + incoming <= self._max_bytes:
                return
        except FileNotFoundError:
            return
        if not self._keep_files:
            os.remove(self._path)
            return
        for index in range(self._keep_files, 0, -1):
            source = self._path if index == 1 else f"{self._path}.{index - 1}"
            if os.path.exists(source):
                os.replace(source, f"{self._path}.{index}")

    def write(self, record: dict) -> None:
        line = json.dumps(record, separators=(",", ":")) + "\n"
        try:
            self._rotate_if_full(len(line))
            with open(self._path, "a", encoding="utf-8", newline="\n") as f:
                f.write(line)
        except OSError as exc:
            if self._strict:
                raise ProvenanceWriteError(
                    f"provenance write to {self._path} failed (strict mode): {exc}"
                ) from exc
            logger.error(
                "Provenance write to %s failed (request served anyway): %s", self._path, exc
            )


class SourceRouter:
    """Resolve any source id — device, control, or profile — to bytes.

    Constructed at server startup AFTER ``DeviceManager.initialize()``;
    control construction fails loudly here (missing/invalid Markov
    model), consistent with the never-start-on-silent-defaults stance.
    """

    def __init__(
        self,
        config: Config,
        devices: DeviceManager,
        *,
        baseline: BaselineTracker | None = None,
    ) -> None:
        self._config = config
        self._devices = devices
        # The raw instrument: every raw read of a tracked source is
        # observed, devices through the manager's callback (under the
        # device lock), controls here, right after generation.
        self.baseline = baseline
        if baseline is not None:
            devices.set_observer(self._observe)
        self._controls: dict[str, Control] = {
            ctl.id: make_control(ctl) for ctl in config.controls
        }
        self._profiles = {prof.id: Profile(prof) for prof in config.profiles}
        self._pools: dict[str, ReplyAffinity] = {
            pool.id: ReplyAffinity(pool) for pool in config.pools
        }
        self._chunk_bytes = config.profiles_defaults.chunk_bytes
        self._max_skew_ns = config.profiles_defaults.max_skew_ns
        prov = config.provenance
        self.provenance = ProvenanceLog(prov.path, prov.strict, prov.max_bytes, prov.keep_files)

    # ── resolution ─────────────────────────────────────────────────────

    def tracks(self, source_id: str) -> bool:
        """Does *source_id* have a baseline window (a frozen/sliding reference)?

        A pool does when every card of it does: whichever card serves, the
        reference is that card's own (R27).
        """
        if self.baseline is None:
            return False
        if source_id in self._pools:
            return all(self.baseline.tracks(d) for d in self._pools[source_id].pool.devices)
        return self.baseline.tracks(source_id)

    def is_pool(self, source_id: str) -> bool:
        return source_id in self._pools

    def affinity(self, pool_id: str) -> ReplyAffinity:
        """The reply bindings of *pool_id* (KeyError for an unknown pool)."""
        return self._pools[pool_id]

    def release_reply(self, source_id: str, reply_id: str) -> bool:
        """``end_of_reply``: end the reply's card binding in pool *source_id*.

        True when a binding ended; False for a non-pool source, an empty
        reply id or a reply that held no binding.
        """
        if not reply_id or source_id not in self._pools:
            return False
        return self._pools[source_id].release(reply_id)

    def tracked_sources(self) -> frozenset[str]:
        """Every source id with a baseline window."""
        return self.baseline.sources if self.baseline is not None else frozenset()

    def _observe(self, source_id: str, data: bytes) -> Observation | None:
        """Observe one raw read of *source_id*; None when it is not tracked."""
        if not self.tracks(source_id):
            return None
        assert self.baseline is not None
        return self.baseline.observe(source_id, data, time.monotonic())

    def default_device_id(self) -> str | None:
        """First initialized device — the ``*`` key binding target."""
        return next(iter(self._devices.devices), None)

    async def read(
        self,
        source_id: str,
        num_bytes: int,
        timeout: float | None = None,
        *,
        allowed_devices: set[str] | None = None,
        draw: DrawContext | None = None,
    ) -> SourceRead:
        """Read *num_bytes* (the RAW bytes the request needs) from any source id.

        ``allowed_devices`` (when given) restricts device-level failover to
        that set — the draw path passes ``integration.sources`` so a draw is
        never mis-routed to a non-drawable device. Ignored for profile /
        control ids (draws never route through those).

        *draw* is the request's context. It keys a control (seed, reply
        id, token index); a card ignores it. A control input of a profile
        is keyed by the reply id (or a nonce) and never by the seed: two
        inputs keyed by one seed would be the same block.

        Deferred (spec §12): blinded arm aliases (opaque ids mapping to
        profiles, sealed mapping) would resolve here, before the lookup.
        """
        draw = draw or NO_CONTEXT
        # One nonce per request, used only where the nonce row applies.
        nonce = secrets.token_bytes(NONCE_BYTES)
        if draw.device and source_id not in self._pools and draw.device != source_id:
            # A pin names a card of the key's pool; a key bound to anything
            # else may only "pin" the one source it is bound to.
            raise PinError(
                f"device {draw.device!r} is not a card of this key's source {source_id!r} "
                "(a pin needs a key bound to a pool)"
            )
        if source_id in self._profiles:
            coro = self._read_profile(self._profiles[source_id], num_bytes, draw, nonce)
            if timeout is None:
                return await coro
            return await asyncio.wait_for(coro, timeout)
        if source_id in self._controls:
            return await self._read_control(source_id, num_bytes, draw, nonce)
        if source_id in self._pools:
            return await self._read_pool(source_id, num_bytes, timeout, allowed_devices, draw)
        return await self._read_device(source_id, num_bytes, timeout, allowed_devices)

    async def watch_read(self, ids: Sequence[str], num_bytes: int) -> WatchSample:
        """One raw sample for the CLI bitstream viewer (``sources watch``).

        Views RAW DEVICE streams only (the inputs feeding an xnor gate),
        through the exact serving choreography: two ids take the paired
        read path (lexicographic lock order, request-start flush,
        per-chunk monotonic-ns timestamps); one id takes the locked
        single-device profile-input path. No failover, no provenance —
        this is an operator's eyeball tool, not a serving endpoint.
        """
        for source_id in ids:
            if source_id not in self._devices.devices:
                raise SourceUnavailableError(
                    f"sources watch views raw device streams; {source_id!r} is not a device"
                )
        if len(ids) == 1:
            data, fact, _epoch_ns = await self._device_input_read(ids[0], num_bytes)
            return WatchSample(chunks=[data], capture_ns=[fact["first_chunk_ns"]], skew_ns=None)
        if len(ids) == 2:
            owner = f"watch({ids[0]},{ids[1]})"
            raw, facts, _epoch_ns, skew = await self._paired_device_read(owner, ids, num_bytes)
            return WatchSample(
                chunks=raw, capture_ns=[f["first_chunk_ns"] for f in facts], skew_ns=skew
            )
        raise ValueError(f"sources watch takes one or two device ids, got {len(ids)}")

    async def coherence_pair_read(
        self, input_ids: Sequence[str], num_bytes: int
    ) -> tuple[list[bytes], SourceRead]:
        """One coherence evaluation's raw pair read (CoherenceMonitor seam).

        Private entry point for the background coherence monitor — NOT a
        serving endpoint. Reuses the exact paired-read choreography
        (:meth:`_paired_device_read`: sorted-id lock order, one
        freshness flush per device per evaluation, per-chunk monotonic
        timestamps). Returns the two raw sides UNTRANSFORMED plus a
        :class:`SourceRead` carrying the provenance facts (``data`` is
        empty — nothing is served).
        """
        if len(input_ids) != 2:
            raise ValueError(
                f"coherence pair read takes exactly two device ids, got {len(input_ids)}"
            )
        owner = f"coherence({input_ids[0]},{input_ids[1]})"
        # Rank 0 on each card, in the sorted lock order: draws cannot starve it.
        raw, facts, epoch_ns, skew = await self._paired_device_read(
            owner, input_ids, num_bytes, rank=RANK_INTERACTIVE
        )
        read = SourceRead(
            data=b"",
            source_id=owner,
            timestamp_ns=epoch_ns,
            transform=None,
            inputs=facts,
            max_pair_skew_ns=skew,
        )
        return raw, read

    # ── plain devices (delegation — behavior unchanged) ────────────────

    async def _read_device(
        self,
        device_id: str,
        num_bytes: int,
        timeout: float | None,
        allowed_devices: set[str] | None = None,
    ) -> SourceRead:
        if timeout is None:
            timeout = self._config.server.request_timeout
        data, serving_id, observation = await self._devices.read_bytes_observed(
            device_id, num_bytes, timeout=timeout, allowed_devices=allowed_devices
        )
        timestamp_ns = time.time_ns()
        state = self._devices.devices.get(serving_id)
        fact = {"id": serving_id, "kind": self._device_kind(serving_id), "raw_bytes": num_bytes}
        if state is not None:
            _attach_chardev_health(fact, state)
        return SourceRead(
            data=data,
            source_id=serving_id,
            timestamp_ns=timestamp_ns,
            transform=None,
            inputs=[fact],
            max_pair_skew_ns=None,
            observation=observation,
        )

    # ── pools (one card per reply, spec 6.2) ────────────────────────────

    async def _read_pool(
        self,
        pool_id: str,
        num_bytes: int,
        timeout: float | None,
        allowed_devices: set[str] | None,
        draw: DrawContext,
    ) -> SourceRead:
        """Read the reply's card: chosen or recalled, never failed over.

        A new reply is given only a card that is online (and in
        *allowed_devices* when given). A bound or pinned reply gets its
        card whatever its state; if that card has failed, or is not in
        *allowed_devices*, the read is unavailable and the reply stays
        where it is (R26).
        """
        if timeout is None:
            timeout = self._config.server.request_timeout
        affinity = self._pools[pool_id]

        def eligible(device_id: str) -> bool:
            state = self._devices.devices.get(device_id)
            return (
                state is not None
                and state.status in (DeviceStatus.ONLINE, DeviceStatus.BUSY)
                and (allowed_devices is None or device_id in allowed_devices)
            )

        try:
            device_id, how = affinity.choose(draw.reply_id, draw.device, eligible=eligible)
        except NoCardError as exc:
            raise SourceUnavailableError(str(exc)) from exc
        if allowed_devices is not None and device_id not in allowed_devices:
            raise SourceUnavailableError(
                f"pool {pool_id!r}: card {device_id!r} may not serve this request "
                "(not in the drawable or tracked set) and a pool never fails over"
            )
        try:
            data, observation = await self._devices.read_waiting(
                device_id, num_bytes, rank=rank_for(draw.request_class), timeout=timeout
            )
        except TimeoutError:
            raise  # an OSError, but a wait, not a failure: DEADLINE_EXCEEDED
        except (DeviceUnavailableError, OSError, RuntimeError) as exc:
            raise SourceUnavailableError(
                f"pool {pool_id!r}: card {device_id!r} failed ({exc}); a pool never fails over"
            ) from exc
        timestamp_ns = time.time_ns()
        state = self._devices.devices[device_id]
        fact = {"id": device_id, "kind": self._device_kind(device_id), "raw_bytes": num_bytes}
        _attach_chardev_health(fact, state)
        return SourceRead(
            data=data,
            source_id=device_id,
            timestamp_ns=timestamp_ns,
            transform=None,
            inputs=[fact],
            max_pair_skew_ns=None,
            observation=observation,
            pool=pool_id,
            affinity=how,
        )

    def _device_kind(self, device_id: str) -> str:
        state = self._devices.devices.get(device_id)
        if state is not None and state.config.type == "mock":
            return "mock"  # the mock decision is recorded, never laundered
        return "quantum"

    # ── controls ────────────────────────────────────────────────────────

    async def _read_control(
        self, control_id: str, num_bytes: int, draw: DrawContext, nonce: bytes
    ) -> SourceRead:
        data, fact = await self._control_bytes(control_id, num_bytes, draw, nonce, seed=draw.seed)
        # A control's window is over its own draws, in the order they arrive.
        observation = self._observe(control_id, data)
        return SourceRead(
            data=data,
            source_id=control_id,
            timestamp_ns=time.time_ns(),
            transform=None,
            inputs=[fact],
            max_pair_skew_ns=None,
            keying=fact["keying"],
            observation=observation,
        )

    async def _control_bytes(
        self,
        control_id: str,
        num_bytes: int,
        draw: DrawContext,
        nonce: bytes,
        *,
        seed: int | None = None,
    ) -> tuple[bytes, dict]:
        """Generate one keyed control block + the provenance fact that regenerates it.

        Pure: no lock, no state; the fact holds every value the bytes
        depend on (spec 8.4).
        """
        control = self._controls[control_id]
        keyed = keying_for(
            control.control_seed,
            seed=seed,
            reply_id=draw.reply_id,
            token_index=draw.token_index,
            nonce=nonce,
        )
        # Markov generation is one python-loop step per byte — keep the
        # event loop responsive for large requests.
        try:
            data, extra = await asyncio.to_thread(
                control.draw, keyed.key, keyed.position, num_bytes
            )
        except (ValueError, OSError) as exc:
            raise SourceUnavailableError(f"control {control_id!r}: {exc}") from exc
        fact = {
            "id": control_id,
            "kind": "prng",  # never "quantum"
            "raw_bytes": num_bytes,
            "keying": keyed.keying,
            **keyed.facts,
            "reply_id": draw.reply_id,
            "token_index": draw.token_index,
            "position": keyed.position,
            "generator": GENERATOR,
            **extra,
        }
        return data, fact

    # ── profiles ────────────────────────────────────────────────────────

    async def _read_profile(
        self, profile: Profile, num_bytes: int, draw: DrawContext, nonce: bytes
    ) -> SourceRead:
        need = profile.raw_bytes_needed(num_bytes)
        device_inputs = [i for i in profile.inputs if i not in self._controls]

        # Profiles never fail over: every device input must be usable NOW.
        for device_id in device_inputs:
            state = self._devices.devices.get(device_id)
            if state is None or state.status not in (DeviceStatus.ONLINE, DeviceStatus.BUSY):
                raise SourceUnavailableError(
                    f"profile {profile.id!r}: input device {device_id!r} is unavailable "
                    "(profiles never fail over — arm composition is fixed)"
                )

        rank = rank_for(draw.request_class)
        if len(device_inputs) == 2:
            raw, facts, timestamp_ns, max_skew = await self._paired_device_read(
                profile.id, profile.inputs, need, rank=rank
            )
        else:
            raw, facts, timestamp_ns = await self._sequential_read(profile, need, draw, nonce)
            max_skew = None

        data = profile.apply(raw, num_bytes)
        if not data:
            raise SourceUnavailableError(f"profile {profile.id!r} produced no data")
        return SourceRead(
            data=data,
            source_id=profile.id,
            timestamp_ns=timestamp_ns,
            transform=profile.transform,
            inputs=facts,
            max_pair_skew_ns=max_skew,
        )

    async def _sequential_read(
        self, profile: Profile, need: int, draw: DrawContext, nonce: bytes
    ) -> tuple[list[bytes], list[dict], int]:
        """Inputs with at most one device: quantum first, then controls.

        No pairing constraints apply (spec §7) — the device contributes
        the ``generation_timestamp_ns`` instant; pure-PRNG profiles are
        stamped at generation completion time.
        """
        raw: dict[str, bytes] = {}
        facts: dict[str, dict] = {}
        timestamp_ns = 0
        for input_id in profile.inputs:
            if input_id not in self._controls:  # the (single) device input, read first
                raw[input_id], facts[input_id], timestamp_ns = await self._device_input_read(
                    input_id, need, rank=rank_for(draw.request_class)
                )
        for input_id in profile.inputs:
            if input_id in self._controls:
                raw[input_id], facts[input_id] = await self._control_bytes(
                    input_id, need, draw, nonce
                )
                _attach_baseline(facts[input_id], self._observe(input_id, raw[input_id]))
        if timestamp_ns == 0:
            timestamp_ns = time.time_ns()  # pure-PRNG: generation completion time
        return (
            [raw[i] for i in profile.inputs],
            [facts[i] for i in profile.inputs],
            timestamp_ns,
        )

    async def _device_input_read(
        self, device_id: str, need: int, *, rank: int = 0
    ) -> tuple[bytes, dict, int]:
        """One full profile-input read from a single device (no failover)."""
        try:
            async with self._devices.acquire_for_profile(device_id, rank) as state:
                mono_ns = time.monotonic_ns()
                data = await self._devices.read_chunk_locked(device_id, need)
                mono_end = time.monotonic_ns()
                epoch_ns = time.time_ns()
                observation = self._devices.observe(device_id, data)  # lock still held
                fact = self._device_fact(device_id, state, need, mono_ns, mono_end)
                _attach_baseline(fact, observation)
        except SourceUnavailableError:
            raise
        except Exception as exc:
            raise SourceUnavailableError(
                f"profile input device {device_id!r} failed: {exc}"
            ) from exc
        return data, fact, epoch_ns

    async def _paired_device_read(
        self, owner_id: str, input_ids: Sequence[str], need: int, *, rank: int = 0
    ) -> tuple[list[bytes], list[dict], int, int]:
        """Paired quantum-quantum read: locked, flushed once, chunk-alternated.

        *owner_id* names the caller (profile id, the watch viewer, the
        coherence monitor) in errors and the skew WARNING; the choreography
        is identical. Each lock is queued in *rank*: the coherence monitor
        uses rank 0, so research draws cannot starve it.
        """
        a_id, b_id = input_ids
        first_id, second_id = sorted((a_id, b_id))  # lexicographic lock order (deadlock rule)
        dm = self._devices
        chunks: dict[str, list[bytes]] = {a_id: [], b_id: []}
        stamps: dict[str, list[int]] = {a_id: [], b_id: []}
        try:
            async with (
                dm.acquire_for_profile(first_id, rank) as first_state,
                dm.acquire_for_profile(second_id, rank) as second_state,
            ):
                remaining = need
                while remaining:
                    n = min(self._chunk_bytes, remaining)
                    # Read order follows the TRANSFORM input order (A, B, A, B...);
                    # only lock ACQUISITION is lexicographic.
                    for input_id in (a_id, b_id):
                        chunks[input_id].append(await dm.read_chunk_locked(input_id, n))
                        stamps[input_id].append(time.monotonic_ns())
                    remaining -= n
                epoch_ns = time.time_ns()  # instant of the last contributing raw chunk
                states = {first_id: first_state, second_id: second_state}
                facts = [
                    self._device_fact(i, states[i], need, stamps[i][0], stamps[i][-1])
                    for i in (a_id, b_id)
                ]
                # Each side is one raw read of its card, observed while
                # both locks are still held.
                for input_id, fact in zip((a_id, b_id), facts, strict=True):
                    observation = dm.observe(input_id, b"".join(chunks[input_id]))
                    _attach_baseline(fact, observation)
        except SourceUnavailableError:
            raise
        except Exception as exc:
            raise SourceUnavailableError(f"{owner_id!r}: paired read failed: {exc}") from exc

        max_skew = max(abs(ta - tb) for ta, tb in zip(stamps[a_id], stamps[b_id], strict=True))
        if max_skew > self._max_skew_ns:
            logger.warning(
                "Profile %s: pair skew %d ns exceeds max_skew_ns=%d — serving anyway; "
                "the simultaneity bound is looser than intended",
                owner_id,
                max_skew,
                self._max_skew_ns,
            )
        return [b"".join(chunks[a_id]), b"".join(chunks[b_id])], facts, epoch_ns, max_skew

    def _device_fact(
        self, device_id: str, state: DeviceState, raw_bytes: int, first_ns: int, last_ns: int
    ) -> dict:
        fact = {
            "id": device_id,
            "kind": self._device_kind(device_id),
            "raw_bytes": raw_bytes,
            "first_chunk_ns": first_ns,  # monotonic ns (skew basis)
            "last_chunk_ns": last_ns,
        }
        _attach_chardev_health(fact, state)
        return fact

    # ── provenance ──────────────────────────────────────────────────────

    def record_provenance(
        self,
        read: SourceRead,
        *,
        protocol: str,
        served_bytes: int,
        sequence_id: int | None = None,
        api_key_id: str | None = None,
        extras: dict | None = None,
        draw: DrawContext | None = None,
    ) -> dict:
        """Compose and append the per-request provenance record.

        Raises :class:`ProvenanceWriteError` only in strict mode. Plain
        device requests get records too — they are sources like any other.
        *extras* (protocol-specific fields — coherence statistics, draw
        integration facts) are merged flat into the record.
        """
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "request_id": uuid.uuid4().hex,
            "source_id": read.source_id,
            "protocol": protocol,
            "sequence_id": sequence_id,
            "served_bytes": served_bytes,
            "transform": read.transform,
            "inputs": read.inputs,
            "max_pair_skew_ns": read.max_pair_skew_ns,
            "api_key_id": api_key_id,
            **(draw or NO_CONTEXT).record(),
        }
        if read.pool is not None:
            # Which pool, and how its card was chosen (spec 6.3); the card
            # itself is ``source_id`` and ``inputs[0].id``.
            record["pool"] = read.pool
            record["affinity"] = read.affinity
        if read.observation is not None:
            # Every read of a tracked source carries its statistic and
            # both references, whatever was asked (spec 5.5).
            record["baseline"] = read.observation.record()
        if extras:
            record.update(extras)
        self.provenance.write(record)
        return record

    # ── introspection (CLI `sources list --probe`) ───────────────────────

    def describe(self) -> list[dict]:
        """One row per source: id, kind, transform, inputs, availability.

        Availability is the state of the devices this router's manager has
        OPENED. A card allows one reader, so only a process that may open
        the cards asks this: the daemon, or the CLI while no daemon runs.
        :func:`describe_config` lists the same namespace without a device.
        """
        rows = []
        for device_id, state in self._devices.devices.items():
            rows.append(
                {
                    "id": device_id,
                    "kind": self._device_kind(device_id),
                    "transform": "",
                    "inputs": "",
                    "availability": state.status.value,
                }
            )
        for control_id, control in self._controls.items():
            rows.append(
                {
                    "id": control_id,
                    "kind": "prng",
                    "transform": control.config.type,
                    "inputs": "",
                    "availability": "ready",
                }
            )
        for affinity in self._pools.values():
            cards = affinity.pool.devices
            online = [
                d
                for d in cards
                if d in self._devices.devices
                and self._devices.devices[d].status in (DeviceStatus.ONLINE, DeviceStatus.BUSY)
            ]
            rows.append(
                {
                    "id": affinity.pool_id,
                    "kind": "pool",
                    "transform": "",
                    "inputs": ",".join(cards),
                    "availability": (
                        "ready"
                        if len(online) == len(cards)
                        else f"{len(online)}/{len(cards)} cards online"
                    ),
                }
            )
        for profile in self._profiles.values():
            unavailable = [
                i
                for i in profile.inputs
                if i not in self._controls
                and (
                    i not in self._devices.devices
                    or self._devices.devices[i].status
                    not in (DeviceStatus.ONLINE, DeviceStatus.BUSY)
                )
            ]
            rows.append(
                {
                    "id": profile.id,
                    "kind": "profile",
                    "transform": profile.transform,
                    "inputs": ",".join(profile.inputs),
                    "availability": (
                        "ready" if not unavailable else f"unavailable ({','.join(unavailable)})"
                    ),
                }
            )
        return rows


#: The availability column of :func:`describe_config`: nothing was opened.
NOT_PROBED = "configured (not probed)"


def describe_config(config: Config) -> list[dict]:
    """The source namespace from the config alone: no device is opened.

    The rows of :meth:`SourceRouter.describe` (id, kind, transform,
    inputs) for every enabled device, control, pool and profile. The
    availability column says only that the source is configured: whether
    a card answers is known to the process that holds it open.
    """
    rows = [
        {
            "id": dev.id,
            "kind": "mock" if dev.type == "mock" else "quantum",
            "transform": "",
            "inputs": "",
            "availability": NOT_PROBED,
        }
        for dev in config.devices
        if dev.enabled
    ]
    rows += [
        {
            "id": ctl.id,
            "kind": "prng",
            "transform": ctl.type,
            "inputs": "",
            "availability": NOT_PROBED,
        }
        for ctl in config.controls
    ]
    rows += [
        {
            "id": pool.id,
            "kind": "pool",
            "transform": "",
            "inputs": ",".join(pool.devices),
            "availability": NOT_PROBED,
        }
        for pool in config.pools
    ]
    rows += [
        {
            "id": prof.id,
            "kind": "profile",
            "transform": prof.transform,
            "inputs": ",".join(prof.inputs),
            "availability": NOT_PROBED,
        }
        for prof in config.profiles
    ]
    return rows


def _attach_baseline(fact: dict, observation: Observation | None) -> None:
    """A tracked input's statistic and references → its provenance fact."""
    if observation is not None:
        fact["baseline"] = observation.record()


def _attach_chardev_health(fact: dict, state: DeviceState) -> None:
    """Chardev pre-measurement snapshot (S8) → provenance fact fields."""
    if state.config.type != "chardev":
        return
    if state.last_flushed_bytes is not None:
        fact["flushed_bytes"] = state.last_flushed_bytes
    if state.last_error_present is not None:
        fact["error_present"] = state.last_error_present
    if state.last_error_bits is not None:
        fact["error_bits"] = state.last_error_bits
