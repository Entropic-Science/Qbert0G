"""The raw instrument's references: frozen and sliding (spec 5.3, 5.4).

One window per tracked source (a card, or a control with a version 2
fingerprint). :meth:`BaselineTracker.observe` is called for every raw
read of a tracked source, right after the read and in the order of the
reads, and in one step:

1. computes the statistic of the draw, the mean ``M`` of its ``n`` raw
   bytes (the number the engine's ``zscore_mean`` amplifier computes);
2. computes both references from the window **as it is**, so the
   current draw never enters its own reference (R31, causal);
3. only then pushes ``(now, n, sum of bytes)`` onto the window.

References, with ``sd(n)`` from the source's fingerprint
(:meth:`~qbert0g.fingerprint.Fingerprint.sd`):

- frozen:  ``z = (M - byte_mean) / sd(n)``
- sliding: ``z = (M - mu_w) / (sd(n) * sqrt(1 + n / N_w))``, where the
  window holds the last ``W`` reads not older than ``window_max_age_s``,
  ``N_w`` is the bytes in it and ``mu_w`` their mean.

Cold start: a ``sliding`` request is served with the frozen reference
until the window holds ``W`` reads; ``z_sliding`` is still reported once
the window holds one.

The window keeps integer running sums, so its mean is exact however long
the server runs. No I/O; used by the server and, offline, by the
characterisation scripts so their numbers are the server's numbers.

Layering: this module imports ``config`` and ``fingerprint`` only.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import ReferenceConfig
from .fingerprint import Fingerprint


@dataclass(frozen=True)
class Observation:
    """One raw read of a tracked source, with both references computed before it."""

    source_id: str
    n: int  # raw bytes in the draw
    stat: float  # M, the byte mean of the draw
    sd: float  # sd(n) from the fingerprint
    frozen_mean: float  # the fingerprint's byte_mean
    z_frozen: float
    window_fill: int  # reads in the window for this draw (before the push)
    window_bytes: int  # N_w
    window_mean: float | None  # mu_w; None while the window is empty
    se_sliding: float | None
    z_sliding: float | None
    window_draws: int  # the configured W
    fingerprint_sha256: str

    @property
    def has_sliding(self) -> bool:
        return self.window_fill > 0

    @property
    def window_full(self) -> bool:
        return self.window_fill >= self.window_draws

    def reference(self, asked: str) -> tuple[str, float, float]:
        """``(applied, mean, se)`` for a request that asked *asked*.

        ``frozen`` is always served; ``sliding`` is served once the
        window is full and falls back to ``frozen`` before (cold start).
        """
        if asked == "sliding" and self.window_full:
            assert self.window_mean is not None and self.se_sliding is not None
            return "sliding", self.window_mean, self.se_sliding
        if asked in ("frozen", "sliding"):
            return "frozen", self.frozen_mean, self.sd
        raise ValueError(f"reference must be frozen or sliding, got {asked!r}")

    def record(self) -> dict:
        """The ``baseline`` block of a provenance record (spec 5.5)."""
        return {
            "stat": self.stat,
            "n": self.n,
            "sd": self.sd,
            "z_frozen": self.z_frozen,
            "z_sliding": self.z_sliding,
            "window_fill": self.window_fill,
            "window_bytes": self.window_bytes,
            "window_mean": self.window_mean,
            "fingerprint_sha256": self.fingerprint_sha256,
        }


class _Window:
    """A deque of ``(time, n, byte_sum)`` with integer running sums."""

    __slots__ = ("entries", "total_bytes", "total_sum")

    def __init__(self) -> None:
        self.entries: deque[tuple[float, int, int]] = deque()
        self.total_bytes = 0
        self.total_sum = 0

    def evict_older_than(self, cutoff: float) -> None:
        while self.entries and self.entries[0][0] < cutoff:
            self._pop()

    def push(self, now: float, n: int, byte_sum: int, max_draws: int) -> None:
        self.entries.append((now, n, byte_sum))
        self.total_bytes += n
        self.total_sum += byte_sum
        while len(self.entries) > max_draws:
            self._pop()

    def _pop(self) -> None:
        _, n, byte_sum = self.entries.popleft()
        self.total_bytes -= n
        self.total_sum -= byte_sum


class BaselineTracker:
    """The windows of every tracked source, with their fingerprints.

    *fingerprints* maps each tracked source id to ``(fingerprint, file
    sha256)``; every fingerprint must be version 2.
    """

    def __init__(
        self,
        fingerprints: dict[str, tuple[Fingerprint, str]],
        *,
        window_draws: int,
        window_max_age_s: float,
    ) -> None:
        if window_draws < 1:
            raise ValueError(f"window_draws must be >= 1, got {window_draws}")
        if window_max_age_s <= 0:
            raise ValueError(f"window_max_age_s must be > 0, got {window_max_age_s}")
        for source_id, (fingerprint, _sha) in fingerprints.items():
            if not fingerprint.serves_reference:
                raise ValueError(
                    f"source {source_id!r}: a tracked source needs a version 2 fingerprint"
                )
        self._fingerprints = dict(fingerprints)
        self._windows = {source_id: _Window() for source_id in fingerprints}
        self.window_draws = window_draws
        self.window_max_age_s = float(window_max_age_s)

    @classmethod
    def from_config(
        cls, config: ReferenceConfig, fingerprints: dict[str, tuple[Fingerprint, str]]
    ) -> BaselineTracker:
        return cls(
            fingerprints,
            window_draws=config.window_draws,
            window_max_age_s=config.window_max_age_s,
        )

    @property
    def sources(self) -> frozenset[str]:
        return frozenset(self._windows)

    def tracks(self, source_id: str) -> bool:
        return source_id in self._windows

    def fill(self, source_id: str) -> int:
        """Reads currently in the source's window (no age eviction applied)."""
        return len(self._windows[source_id].entries)

    def observe(self, source_id: str, data: bytes, now: float) -> Observation:
        """Observe one raw read: references from the window as it is, then push."""
        window = self._windows.get(source_id)
        if window is None:
            raise KeyError(f"source {source_id!r} is not tracked")
        n = len(data)
        if n < 1:
            raise ValueError("an observed read must hold at least one byte")
        fingerprint, sha256 = self._fingerprints[source_id]
        byte_sum = int(np.frombuffer(data, dtype=np.uint8).sum(dtype=np.int64))
        stat = byte_sum / n
        sd = fingerprint.sd(n)

        window.evict_older_than(now - self.window_max_age_s)
        fill = len(window.entries)
        window_bytes = window.total_bytes
        if fill:
            window_mean: float | None = window.total_sum / window_bytes
            se_sliding: float | None = sd * math.sqrt(1.0 + n / window_bytes)
            z_sliding: float | None = (stat - window_mean) / se_sliding
        else:
            window_mean = se_sliding = z_sliding = None

        observation = Observation(
            source_id=source_id,
            n=n,
            stat=stat,
            sd=sd,
            frozen_mean=fingerprint.byte_mean,
            z_frozen=(stat - fingerprint.byte_mean) / sd,
            window_fill=fill,
            window_bytes=window_bytes,
            window_mean=window_mean,
            se_sliding=se_sliding,
            z_sliding=z_sliding,
            window_draws=self.window_draws,
            fingerprint_sha256=sha256,
        )
        window.push(now, n, byte_sum, self.window_draws)
        return observation
