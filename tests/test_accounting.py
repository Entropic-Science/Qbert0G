"""Keys and usage off the request path (accounting.py).

A request asks the in-memory accounting and never the database: the
database is written behind the requests, in one transaction per sync. These
tests hold the three promises that come with it: a request does not wait
for the disk, the daily limit is still exact, and a clean stop loses
nothing. The last class holds what "streams do not wait for each other"
means for the devices: one card's read delays neither the other card nor a
control.
"""

from __future__ import annotations

import asyncio
import time
from datetime import date, timedelta
from pathlib import Path

import grpc
import pytest
from conftest import ADMIN_KEY, SEED_A, make_config

from qbert0g import accounting as accounting_module
from qbert0g.accounting import Accounting
from qbert0g.database import Database
from qbert0g.devices import MockDevice
from qbert0g.gate import RateLimiter
from qbert0g.proto import entropy_service_pb2, entropy_service_pb2_grpc
from qbert0g.server import QbertServer

TODAY = date.today().isoformat()


class SlowDatabase(Database):
    """A database on a slow disk: every call the daemon makes takes *delay* seconds.

    ``calls`` counts the calls by name, ``fail_writes`` makes that many
    usage writes fail first (a full or failing disk).
    """

    def __init__(self, db_path: str) -> None:
        super().__init__(db_path)
        self.delay = 0.0
        self.fail_writes = 0
        self.calls: dict[str, int] = {}

    async def _slow(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.delay:
            await asyncio.sleep(self.delay)

    async def load_api_keys(self):
        await self._slow("load_api_keys")
        return await super().load_api_keys()

    async def load_usage(self, day):
        await self._slow("load_usage")
        return await super().load_usage(day)

    async def get_usage_today(self, key_id):
        await self._slow("get_usage_today")
        return await super().get_usage_today(key_id)

    async def write_usage(self, usage, last_used=None):
        await self._slow("write_usage")
        if self.fail_writes:
            self.fail_writes -= 1
            raise OSError("disk I/O error")
        await super().write_usage(usage, last_used)


@pytest.fixture
async def db(tmp_path):
    database = SlowDatabase(str(tmp_path / "keys.db"))
    await database.connect()
    yield database
    await database.disconnect()


@pytest.fixture
async def ledger(db):
    """An accounting whose background sync never fires by itself in a test."""
    acc = Accounting(db, sync_interval=3600.0)
    await acc.start()
    yield acc
    db.delay = 0.0
    await acc.stop()


class TestInMemory:
    async def test_a_known_key_is_answered_without_the_database(self, db):
        raw, info = await db.create_api_key("client", "mock-0", daily_byte_limit=1000)
        acc = Accounting(db, sync_interval=3600.0)
        await acc.start()
        db.calls.clear()
        for _ in range(50):
            row = await acc.authenticate(raw)
            assert row["id"] == info["id"] and row["daily_byte_limit"] == 1000
            acc.record(info["id"], 10)
            assert acc.usage_today(info["id"])["requests"] > 0
        assert db.calls == {}  # not one database call for 50 requests
        assert acc.usage_today(info["id"]) == {"requests": 50, "bytes_served": 500}
        await acc.stop()

    async def test_a_sync_is_one_write_for_all_requests_and_keys(self, db, ledger):
        _, a = await db.create_api_key("a", "mock-0")
        _, b = await db.create_api_key("b", "mock-0")
        for _ in range(300):
            ledger.record(a["id"], 4800)
        ledger.record(b["id"], 7)
        db.calls.clear()
        await ledger.sync()
        assert db.calls["write_usage"] == 1
        assert await db.load_usage(TODAY) == {a["id"]: (300, 300 * 4800), b["id"]: (1, 7)}
        await ledger.sync()  # nothing new: nothing written
        assert db.calls["write_usage"] == 1

    async def test_a_new_key_works_at_once_and_an_unknown_one_is_refused(self, db, ledger):
        raw, info = await db.create_api_key("late", "mock-0")  # after the daemon started
        assert (await ledger.authenticate(raw))["id"] == info["id"]
        assert await ledger.authenticate("not-a-key") is None

    async def test_key_changes_reach_the_daemon_with_the_next_sync(self, db, ledger):
        raw, info = await db.create_api_key("client", "mock-0", daily_byte_limit=100)
        assert (await ledger.authenticate(raw))["daily_byte_limit"] == 100
        await db.update_api_key(info["id"], daily_byte_limit=5)
        await ledger.sync()
        assert (await ledger.authenticate(raw))["daily_byte_limit"] == 5
        await db.update_api_key(info["id"], enabled=False)
        await ledger.sync()
        assert await ledger.authenticate(raw) is None
        await db.update_api_key(info["id"], enabled=True)
        await ledger.sync()
        assert await ledger.authenticate(raw) is not None
        await db.delete_api_key(info["id"])
        await ledger.sync()
        assert await ledger.authenticate(raw) is None

    async def test_last_use_is_written_with_the_usage(self, db, ledger):
        raw, info = await db.create_api_key("client", "mock-0")
        await ledger.authenticate(raw)
        assert (await db.get_api_key_by_id(info["id"]))["last_used_at"] is None
        await ledger.sync()
        assert (await db.get_api_key_by_id(info["id"]))["last_used_at"] is not None


class TestNothingIsLost:
    async def test_a_failed_write_keeps_the_counts_for_the_next_sync(self, db, ledger):
        _, info = await db.create_api_key("client", "mock-0")
        ledger.record(info["id"], 100)
        db.fail_writes = 1
        with pytest.raises(OSError):
            await ledger.sync()
        assert await db.load_usage(TODAY) == {}
        ledger.record(info["id"], 50)  # counted while the disk was failing
        assert ledger.usage_today(info["id"]) == {"requests": 2, "bytes_served": 150}
        await ledger.sync()
        assert await db.load_usage(TODAY) == {info["id"]: (2, 150)}  # once, not twice
        await ledger.sync()
        assert await db.load_usage(TODAY) == {info["id"]: (2, 150)}

    async def test_requests_counted_during_a_slow_write_are_in_the_next_one(self, db, ledger):
        _, info = await db.create_api_key("client", "mock-0")
        ledger.record(info["id"], 1)
        db.delay = 0.2
        slow_sync = asyncio.create_task(ledger.sync())
        await asyncio.sleep(0.05)  # the write is on its way
        ledger.record(info["id"], 2)
        assert ledger.usage_today(info["id"]) == {"requests": 2, "bytes_served": 3}
        await slow_sync
        db.delay = 0.0
        assert await db.load_usage(TODAY) == {info["id"]: (1, 1)}
        await ledger.sync()
        assert await db.load_usage(TODAY) == {info["id"]: (2, 3)}

    async def test_stop_writes_what_was_counted_and_a_restart_continues(self, db):
        _, info = await db.create_api_key("client", "mock-0")
        first = Accounting(db, sync_interval=3600.0)
        await first.start()
        for _ in range(7):
            first.record(info["id"], 10)
        await first.stop()
        assert await db.load_usage(TODAY) == {info["id"]: (7, 70)}
        second = Accounting(db, sync_interval=3600.0)
        await second.start()
        assert second.usage_today(info["id"]) == {"requests": 7, "bytes_served": 70}
        second.record(info["id"], 5)
        await second.stop()
        assert await db.load_usage(TODAY) == {info["id"]: (8, 75)}

    async def test_the_background_sync_writes_by_itself_and_survives_a_failure(self, db):
        _, info = await db.create_api_key("client", "mock-0")
        acc = Accounting(db, sync_interval=0.05)
        await acc.start()
        db.fail_writes = 1  # the first write fails; the task must go on
        acc.record(info["id"], 9)
        for _ in range(100):
            if await db.load_usage(TODAY):
                break
            await asyncio.sleep(0.02)
        assert await db.load_usage(TODAY) == {info["id"]: (1, 9)}
        await acc.stop()

    async def test_a_new_day_starts_at_zero_and_both_days_are_written(
        self, db, ledger, monkeypatch
    ):
        _, info = await db.create_api_key("client", "mock-0")
        ledger.record(info["id"], 10)
        tomorrow = (date.today() + timedelta(days=1)).isoformat()
        monkeypatch.setattr(accounting_module, "_today", lambda: tomorrow)
        assert ledger.usage_today(info["id"]) == {"requests": 0, "bytes_served": 0}
        ledger.record(info["id"], 3)
        await ledger.sync()
        assert await db.load_usage(TODAY) == {info["id"]: (1, 10)}
        assert await db.load_usage(tomorrow) == {info["id"]: (1, 3)}


class TestRateLimiter:
    def test_limit_window_and_bounded_memory(self, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr(time, "monotonic", lambda: now[0])
        limiter = RateLimiter()
        assert [limiter.allow("k", 3) for _ in range(4)] == [True, True, True, False]
        assert limiter.allow("other", 3)  # per key
        now[0] += 59.0
        assert not limiter.allow("k", 3)
        now[0] += 1.0  # the first three have left the window
        assert [limiter.allow("k", 3) for _ in range(4)] == [True, True, True, False]
        assert len(limiter._request_times["k"]) == 3  # old times are dropped, not kept


# ── through the server ───────────────────────────────────────────────────────


def _config(tmp_path: Path, **overrides):
    data = {
        "devices": [{"id": "mock-0", "type": "mock"}, {"id": "mock-1", "type": "mock"}],
        "controls": [{"id": "prng-a", "type": "prng_uniform", "seed": SEED_A}],
        "pools": [{"id": "cards", "devices": ["mock-0", "mock-1"]}],
        # The longest interval the config allows: no sync falls due within a test.
        "database": {"path": str(tmp_path / "test.db"), "sync_interval": 60.0},
    }
    data.update(overrides)
    return make_config(tmp_path, **data)


async def _draw(
    address: str, key: str, n: int = 32, **fields
) -> entropy_service_pb2.EntropyResponse:
    async with grpc.aio.insecure_channel(address) as channel:
        stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
        return await stub.GetEntropy(
            entropy_service_pb2.EntropyRequest(bytes_needed=n, **fields),
            metadata=(("api-key", key),),
        )


class TestRequestPath:
    async def test_a_request_does_not_wait_for_a_slow_database(self, tmp_path):
        """The latency test: every database call takes a second, a draw does not."""
        config = _config(
            tmp_path, database={"path": str(tmp_path / "test.db"), "sync_interval": 0.05}
        )
        db = SlowDatabase(config.database_path)
        srv = QbertServer(config, db=db)
        await srv.start()
        try:
            address = f"127.0.0.1:{srv.port}"
            await _draw(address, ADMIN_KEY)  # the channel and the code paths are warm
            db.delay = 1.0
            db.calls.clear()
            async with grpc.aio.insecure_channel(address) as channel:
                stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
                latencies = []
                started = time.perf_counter()
                while time.perf_counter() - started < 0.6:  # several syncs fall due meanwhile
                    t0 = time.perf_counter()
                    await stub.GetEntropy(
                        entropy_service_pb2.EntropyRequest(bytes_needed=32),
                        metadata=(("api-key", ADMIN_KEY),),
                    )
                    latencies.append(time.perf_counter() - t0)
            # A sync began meanwhile and sat in a one-second database call.
            assert db.calls, "no sync fell due: the test did not test anything"
            assert len(latencies) >= 5
            assert max(latencies) < 0.5  # no draw waited for the one-second database
        finally:
            db.delay = 0.0
            await srv.stop(grace=0.5)

    async def test_the_daily_limit_is_enforced_from_memory(self, tmp_path):
        """The database is behind (no sync ran), the limit is exact all the same."""
        srv = QbertServer(_config(tmp_path))
        await srv.start()
        try:
            address = f"127.0.0.1:{srv.port}"
            raw, info = await srv.db.create_api_key("capped", "mock-0", daily_byte_limit=100)
            await _draw(address, raw, 40)
            await _draw(address, raw, 40)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await _draw(address, raw, 40)  # 120 would be over the limit
            assert exc_info.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            assert "Used: 80" in exc_info.value.details()
            await _draw(address, raw, 20)  # exactly up to the limit is served
            assert await srv.db.get_usage_today(info["id"]) == {"requests": 0, "bytes_served": 0}
            await srv.accounting.sync()
            assert await srv.db.get_usage_today(info["id"]) == {
                "requests": 3,
                "bytes_served": 100,
            }
        finally:
            await srv.stop(grace=0.5)

    async def test_a_clean_stop_loses_nothing_and_the_limit_survives_a_restart(self, tmp_path):
        config = _config(tmp_path)
        srv = QbertServer(config)
        await srv.start()
        raw, info = await srv.db.create_api_key("capped", "mock-0", daily_byte_limit=100)
        address = f"127.0.0.1:{srv.port}"
        for _ in range(3):
            await _draw(address, raw, 30)
        await srv.stop(grace=0.5)  # no sync ran before this (interval of a minute)

        check = Database(config.database_path)
        await check.connect()
        assert await check.get_usage_today(info["id"]) == {"requests": 3, "bytes_served": 90}
        assert (await check.get_api_key_by_id(info["id"]))["last_used_at"] is not None
        await check.disconnect()

        again = QbertServer(config)
        await again.start()
        try:
            address = f"127.0.0.1:{again.port}"
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await _draw(address, raw, 30)  # 90 of 100 are used: counted from the database
            assert exc_info.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            await _draw(address, raw, 10)
        finally:
            await again.stop(grace=0.5)

    async def test_a_disabled_key_is_refused_after_the_next_sync(self, tmp_path):
        srv = QbertServer(_config(tmp_path))
        await srv.start()
        try:
            address = f"127.0.0.1:{srv.port}"
            raw, info = await srv.db.create_api_key("client", "mock-0")
            await _draw(address, raw)
            await srv.db.update_api_key(info["id"], enabled=False)  # as `qbert0g keys disable`
            await srv.accounting.sync()
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await _draw(address, raw)
            assert exc_info.value.code() == grpc.StatusCode.UNAUTHENTICATED
        finally:
            await srv.stop(grace=0.5)


class TestStreamsDoNotWaitForEachOther:
    """One card's read holds that card only (per-device lock, own thread)."""

    READ_S = 0.4

    @pytest.fixture
    async def slow_cards(self, tmp_path, monkeypatch):
        read_s = self.READ_S

        def slow_read(self, num_bytes: int) -> bytes:
            time.sleep(read_s)  # a card that takes its time, in the device thread
            return bytes(num_bytes)

        monkeypatch.setattr(MockDevice, "start_one_shot", slow_read)
        srv = QbertServer(_config(tmp_path))
        await srv.start()
        try:
            yield srv
        finally:
            await srv.stop(grace=0.5)

    async def test_two_cards_serve_two_replies_at_once(self, slow_cards):
        address = f"127.0.0.1:{slow_cards.port}"
        pool_key, _ = await slow_cards.db.create_api_key("engine", "cards")
        started = time.perf_counter()
        first, second = await asyncio.gather(
            _draw(address, pool_key, reply_id="reply-a", device="mock-0"),
            _draw(address, pool_key, reply_id="reply-b", device="mock-1"),
        )
        elapsed = time.perf_counter() - started
        assert {first.device_id, second.device_id} == {"mock-0", "mock-1"}
        assert elapsed < 1.75 * self.READ_S  # one behind the other would be two reads

    async def test_a_control_does_not_queue_behind_a_card(self, slow_cards):
        address = f"127.0.0.1:{slow_cards.port}"
        pool_key, _ = await slow_cards.db.create_api_key("engine", "cards")
        control_key, _ = await slow_cards.db.create_api_key("control", "prng-a")
        await _draw(address, control_key, seed=1, has_seed=True)  # warm
        card = asyncio.create_task(_draw(address, pool_key, reply_id="r", device="mock-0"))
        await asyncio.sleep(0.05)  # the card read is under way
        response = await _draw(address, control_key, seed=1, has_seed=True, reply_id="c")
        assert response.device_id == "prng-a" and response.keying == "seed"
        # The control was answered while the card still reads: had it queued
        # behind the card, the card would be done by now. No wall-clock bound,
        # which a loaded machine breaks (a new gRPC channel alone can take 0.2 s).
        assert not card.done()
        assert (await card).device_id == "mock-0"
