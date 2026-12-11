"""Reply affinity: one card per reply, within a pool of cards (spec 6.2).

A pool (``pools:`` in the config) is a list of cards in order of
preference. API keys bind to the pool's id as they bind to a device.
:class:`ReplyAffinity` holds ``reply_id -> (device, last_seen)`` for one
pool and decides which card serves each draw:

- A reply that is bound gets its card. Always: also when the card is busy
  (the read waits on its lock) and also when the card has failed (the read
  is ``UNAVAILABLE``; a reply is never moved to the other card, R26).
- A new reply gets, among the pool's cards that are eligible (online), the
  one with the fewest active replies; a tie goes to the earlier card in
  the list. A reply is active when it is bound and drew within
  ``active_window_s``. With one reply at a time this is always the first
  card (R24), because the previous reply was released when it ended.
- A pin (the request's ``device``) must name a card of the pool, else
  :class:`PinError` (``INVALID_ARGUMENT``). A pinned reply is bound to it.
- A request without a reply id gets the pool's first card. It is never
  balanced and never bound.
- A binding ends on ``end_of_reply`` (:meth:`ReplyAffinity.release`) and
  ``affinity_ttl_s`` after its last draw.

How the card was chosen is recorded in provenance as ``affinity``:
``"new"`` (chosen now: a new reply, or a request without a reply id),
``"bound"`` (the reply's existing card) or ``"pinned"`` (the request's pin).

Layering: imports ``config`` only. Single event loop, so no lock.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from .config import PoolConfig

#: The values of the provenance field ``affinity``.
AFFINITY_NEW = "new"
AFFINITY_BOUND = "bound"
AFFINITY_PINNED = "pinned"


class PinError(ValueError):
    """A request pinned a card that is not in its key's pool."""


class NoCardError(RuntimeError):
    """A new reply found no eligible card in the pool."""


@dataclass
class Binding:
    """One reply's card and the monotonic time of its last draw."""

    device: str
    last_seen: float


class ReplyAffinity:
    """The bindings of one pool: which card serves which reply."""

    def __init__(self, pool: PoolConfig, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.pool = pool
        self._clock = clock
        self._bindings: dict[str, Binding] = {}

    @property
    def pool_id(self) -> str:
        return self.pool.id

    def binding(self, reply_id: str) -> Binding | None:
        """The reply's live binding, if any (expired bindings are dropped)."""
        self._expire(self._clock())
        return self._bindings.get(reply_id)

    def active_counts(self) -> dict[str, int]:
        """Active replies per card of the pool, in the pool's order."""
        now = self._clock()
        self._expire(now)
        return self._active_counts(now)

    def choose(
        self,
        reply_id: str,
        pin: str = "",
        *,
        eligible: Callable[[str], bool] = lambda _device: True,
    ) -> tuple[str, str]:
        """``(card, affinity)`` for one draw of *reply_id*, and record it.

        *eligible* says whether a card may be given to a NEW reply (the
        router passes "online, and drawable for this request"). It is not
        consulted for a bound reply, a pin or a request without a reply
        id: those get their card whatever its state, and a read of a
        failed card fails.
        """
        now = self._clock()
        self._expire(now)
        if pin:
            if pin not in self.pool.devices:
                raise PinError(
                    f"device {pin!r} is not a card of pool {self.pool.id!r} "
                    f"(cards: {', '.join(self.pool.devices)})"
                )
            if reply_id:
                self._bindings[reply_id] = Binding(pin, now)
            return pin, AFFINITY_PINNED
        if not reply_id:
            return self.pool.devices[0], AFFINITY_NEW
        bound = self._bindings.get(reply_id)
        if bound is not None:
            bound.last_seen = now
            return bound.device, AFFINITY_BOUND
        counts = self._active_counts(now)
        candidates = [d for d in self.pool.devices if eligible(d)]
        if not candidates:
            raise NoCardError(
                f"pool {self.pool.id!r}: no card is available for a new reply "
                f"(cards: {', '.join(self.pool.devices)})"
            )
        # min() keeps the first of equal counts: a tie goes to the earlier card.
        device = min(candidates, key=lambda d: counts[d])
        self._bindings[reply_id] = Binding(device, now)
        return device, AFFINITY_NEW

    def release(self, reply_id: str) -> bool:
        """End the reply's binding (``end_of_reply``); True when there was one."""
        self._expire(self._clock())
        return self._bindings.pop(reply_id, None) is not None

    # ── internals ──────────────────────────────────────────────────────

    def _expire(self, now: float) -> None:
        ttl = self.pool.affinity_ttl_s
        stale = [r for r, b in self._bindings.items() if now - b.last_seen > ttl]
        for reply_id in stale:
            del self._bindings[reply_id]

    def _active_counts(self, now: float) -> dict[str, int]:
        counts = dict.fromkeys(self.pool.devices, 0)
        window = self.pool.active_window_s
        for b in self._bindings.values():
            if now - b.last_seen <= window and b.device in counts:
                counts[b.device] += 1
        return counts
