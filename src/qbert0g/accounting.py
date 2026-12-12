"""Keys and usage as a request sees them: held in memory, written behind it.

A request must not wait for a disk. A commit of the SQLite database is a
synchronous write of milliseconds, and its one connection runs statements
one after the other, so a database call per request made every stream of
every key queue behind one disk (measured: two commits and 5 ms per
request, the whole cost of a draw).

So the daemon keeps two things in memory and the :class:`RequestGate`
asks only them:

- **the keys**, read from the database at start and again at every sync,
  so a change made with ``qbert0g keys`` (a new limit, a disabled or
  deleted key) reaches a running daemon within one ``database.sync_interval``;
- **today's usage per key**, read from the database at start and counted
  here from then on. The daily limit is checked against this count, never
  against the database, which is behind by up to one interval.

A sync writes what was counted since the last one in ONE transaction and
reads the keys again. It runs every ``database.sync_interval`` seconds and
once more when the daemon stops, so a clean stop loses nothing. A daemon
that is killed loses the usage counts of at most one interval; the
provenance log, which records every served request before its bytes leave,
is not written here and is not affected. A failed write is logged and its
counts are kept for the next sync.

The one request that does wait for the database is the first of a key the
daemon has not seen (created since the last sync, or not a key at all).

One daemon per database: the count in memory is the truth for the running
day only as long as nothing else adds usage to the same file.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, date, datetime, timedelta

from .database import Database

logger = logging.getLogger(__name__)


def _today() -> str:
    return date.today().isoformat()


def _utcnow() -> str:
    return datetime.now(UTC).replace(tzinfo=None).isoformat()


class Accounting:
    """The in-memory view of keys and usage, synced with a :class:`Database`."""

    def __init__(self, db: Database, sync_interval: float) -> None:
        self._db = db
        self._interval = sync_interval
        self._keys: dict[str, dict] = {}  # key hash -> key row, enabled or not
        #: ``(key id, day) -> [requests, bytes served]``. The totals are what
        #: limits are checked against; the unwritten part is what the
        #: database does not have yet.
        self._totals: dict[tuple[str, str], list[int]] = {}
        self._unwritten: dict[tuple[str, str], list[int]] = {}
        self._last_used: dict[str, str] = {}  # key id -> last use, not yet written
        self._sync_lock = asyncio.Lock()
        self._stopping = asyncio.Event()
        self._task: asyncio.Task | None = None

    # ── lifecycle ──────────────────────────────────────────────────────

    async def start(self) -> None:
        """Read the keys and today's usage, then sync in the background."""
        self._keys = await self._db.load_api_keys()
        day = _today()
        for key_id, (requests, served) in (await self._db.load_usage(day)).items():
            self._totals[(key_id, day)] = [requests, served]
        self._stopping.clear()
        self._task = asyncio.create_task(self._run(), name="qbert0g-accounting")

    async def stop(self) -> None:
        """Stop the background sync after one last write of what was counted."""
        if self._task is None:
            return
        self._stopping.set()
        await self._task
        self._task = None

    async def _run(self) -> None:
        # Not cancelled to stop it: a write cut off halfway could be
        # committed with the next one. The stop is seen between two syncs,
        # and the last sync runs after it.
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stopping.wait(), self._interval)
            stopping = self._stopping.is_set()
            try:
                await self.sync()
            except Exception as exc:
                requests = sum(entry[0] for entry in self._unwritten.values())
                logger.error(
                    "Usage sync with %s failed (%d request(s) counted in memory and kept "
                    "for the next sync%s): %s",
                    self._db.db_path,
                    requests,
                    "; the daemon is stopping, so they are LOST" if stopping else "",
                    exc,
                )
            if stopping:
                return

    # ── what a request asks ────────────────────────────────────────────

    async def authenticate(self, api_key: str) -> dict | None:
        """The key row of a valid, enabled key; else ``None``.

        Answered from memory. Only a key this daemon has not seen is
        looked up in the database: it may have been created a moment ago.
        """
        key_hash = Database.hash_key(api_key)
        row = self._keys.get(key_hash)
        if row is None:
            self._keys = await self._db.load_api_keys()
            row = self._keys.get(key_hash)
        if row is None or not row["enabled"]:
            return None
        self._last_used[row["id"]] = _utcnow()
        return row

    def usage_today(self, key_id: str) -> dict:
        """Requests and bytes served to *key_id* today, counted in memory."""
        requests, served = self._totals.get((key_id, _today()), (0, 0))
        return {"requests": requests, "bytes_served": served}

    def record(self, key_id: str, bytes_served: int) -> None:
        """Count one served request. No I/O: the next sync writes it."""
        slot = (key_id, _today())
        for book in (self._totals, self._unwritten):
            entry = book.setdefault(slot, [0, 0])
            entry[0] += 1
            entry[1] += bytes_served

    # ── the sync ───────────────────────────────────────────────────────

    async def sync(self) -> None:
        """Write what was counted since the last sync; read the keys again.

        Raises what the database raised. The counts of a failed write stay
        in memory and go out with the next sync.
        """
        async with self._sync_lock:
            await self._write()
            self._keys = await self._db.load_api_keys()
            oldest = (date.today() - timedelta(days=1)).isoformat()
            for slot in [slot for slot in self._totals if slot[1] < oldest]:
                del self._totals[slot]

    async def _write(self) -> None:
        if not self._unwritten and not self._last_used:
            return
        # Requests keep counting while the write runs: they fill new books.
        usage, self._unwritten = self._unwritten, {}
        last_used, self._last_used = self._last_used, {}
        try:
            await self._db.write_usage(
                {slot: (entry[0], entry[1]) for slot, entry in usage.items()}, last_used
            )
        except BaseException:
            for slot, (requests, served) in usage.items():
                entry = self._unwritten.setdefault(slot, [0, 0])
                entry[0] += requests
                entry[1] += served
            for key_id, when in last_used.items():
                self._last_used.setdefault(key_id, when)
            raise
