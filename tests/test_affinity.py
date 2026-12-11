"""Two cards, one card per reply (spec 6.2, R23-R28; acceptance 8).

Two mock devices stand in for the Dragonfly cards. The rules are tested
on :class:`ReplyAffinity` alone (with a fake clock), then through the
router (pooled reads, failure, references) and the gRPC server (records,
``end_of_reply``, pins).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import grpc
import pytest
import pytest_asyncio
from conftest import ADMIN_KEY, make_config, write_fingerprint_v2

from qbert0g.affinity import (
    AFFINITY_BOUND,
    AFFINITY_NEW,
    AFFINITY_PINNED,
    NoCardError,
    PinError,
    ReplyAffinity,
)
from qbert0g.config import Config, ConfigError, PoolConfig
from qbert0g.devices import DeviceManager, DeviceStatus
from qbert0g.proto import entropy_service_pb2, entropy_service_pb2_grpc
from qbert0g.sources import DrawContext, SourceRouter, SourceUnavailableError

CARDS = ["dragonfly-0", "dragonfly-1"]
POOL = {"id": "dragonfly", "devices": CARDS}


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _affinity(**overrides) -> tuple[ReplyAffinity, FakeClock]:
    clock = FakeClock()
    pool = PoolConfig(id="dragonfly", devices=list(CARDS), **overrides)
    return ReplyAffinity(pool, clock=clock), clock


# ── the rules, on ReplyAffinity alone ────────────────────────────────────────


class TestRules:
    def test_one_reply_at_a_time_always_gets_the_first_card(self):
        # R24: each reply ends (and is released) before the next starts.
        affinity, clock = _affinity()
        for n in range(5):
            reply = f"r-{n}"
            for _token in range(3):
                assert affinity.choose(reply)[0] == "dragonfly-0"
                clock.now += 0.1
            assert affinity.release(reply)

    def test_a_bound_reply_keeps_its_card(self):
        affinity, _ = _affinity()
        assert affinity.choose("r-1") == ("dragonfly-0", AFFINITY_NEW)
        assert affinity.choose("r-2") == ("dragonfly-1", AFFINITY_NEW)
        for _ in range(4):
            assert affinity.choose("r-1") == ("dragonfly-0", AFFINITY_BOUND)
            assert affinity.choose("r-2") == ("dragonfly-1", AFFINITY_BOUND)

    def test_fewest_active_replies_tie_to_the_earlier_card(self):
        affinity, _ = _affinity()
        picks = [affinity.choose(f"r-{n}")[0] for n in range(4)]
        assert picks == ["dragonfly-0", "dragonfly-1", "dragonfly-0", "dragonfly-1"]
        assert affinity.active_counts() == {"dragonfly-0": 2, "dragonfly-1": 2}

    def test_release_frees_the_card_for_the_next_reply(self):
        affinity, _ = _affinity()
        affinity.choose("r-1")  # dragonfly-0
        affinity.choose("r-2")  # dragonfly-1
        assert affinity.release("r-1")
        assert not affinity.release("r-1")  # once only
        assert affinity.choose("r-3") == ("dragonfly-0", AFFINITY_NEW)

    def test_a_quiet_reply_stops_counting_as_active_but_keeps_its_card(self):
        affinity, clock = _affinity(active_window_s=5.0)
        affinity.choose("r-1")  # dragonfly-0
        clock.now += 6.0  # r-1 is bound but not active
        assert affinity.choose("r-2") == ("dragonfly-0", AFFINITY_NEW)
        assert affinity.choose("r-1") == ("dragonfly-0", AFFINITY_BOUND)

    def test_bindings_end_after_the_ttl(self):
        affinity, clock = _affinity(affinity_ttl_s=60.0)
        affinity.choose("r-1")
        affinity.choose("r-2")  # dragonfly-1
        clock.now += 59.0
        assert affinity.choose("r-2") == ("dragonfly-1", AFFINITY_BOUND)  # refreshes r-2
        clock.now += 2.0  # r-1 last seen 61 s ago
        assert affinity.binding("r-1") is None
        assert affinity.binding("r-2") is not None
        assert affinity.choose("r-1")[1] == AFFINITY_NEW

    def test_a_pin_inside_the_pool_binds_the_reply(self):
        affinity, _ = _affinity()
        assert affinity.choose("r-1", "dragonfly-1") == ("dragonfly-1", AFFINITY_PINNED)
        assert affinity.choose("r-1") == ("dragonfly-1", AFFINITY_BOUND)

    def test_a_pin_outside_the_pool_is_refused(self):
        affinity, _ = _affinity()
        with pytest.raises(PinError, match="not a card of pool 'dragonfly'"):
            affinity.choose("r-1", "mock-9")
        assert affinity.binding("r-1") is None

    def test_anonymous_requests_get_the_first_card_and_bind_nothing(self):
        affinity, _ = _affinity()
        affinity.choose("r-1")  # dragonfly-0 has one active reply
        for _ in range(3):
            assert affinity.choose("") == ("dragonfly-0", AFFINITY_NEW)
        assert affinity.active_counts() == {"dragonfly-0": 1, "dragonfly-1": 0}
        assert affinity.choose("", "dragonfly-1") == ("dragonfly-1", AFFINITY_PINNED)

    def test_new_replies_skip_ineligible_cards_bound_ones_do_not(self):
        affinity, _ = _affinity()
        affinity.choose("r-1")  # dragonfly-0
        down = {"dragonfly-0"}
        assert affinity.choose("r-2", eligible=lambda d: d not in down)[0] == "dragonfly-1"
        assert affinity.choose("r-3", eligible=lambda d: d not in down)[0] == "dragonfly-1"
        # The bound reply keeps its (failed) card: the read will fail, R26.
        assert affinity.choose("r-1", eligible=lambda d: d not in down)[0] == "dragonfly-0"
        with pytest.raises(NoCardError):
            affinity.choose("r-4", eligible=lambda d: False)


# ── the config section ───────────────────────────────────────────────────────


class TestPoolConfig:
    def _devices(self):
        return [{"id": d, "type": "mock"} for d in CARDS]

    def test_defaults(self, tmp_path):
        config = make_config(tmp_path, devices=self._devices(), pools=[POOL])
        (pool,) = config.pools
        assert pool.devices == CARDS
        assert (pool.active_window_s, pool.affinity_ttl_s) == (5.0, 21600.0)

    @pytest.mark.parametrize(
        ("pool", "match"),
        [
            ({"id": "dragonfly-0", "devices": CARDS}, "one id namespace"),
            ({"id": "p", "devices": []}, "non-empty list"),
            ({"id": "p", "devices": ["dragonfly-0", "dragonfly-0"]}, "twice"),
            ({"id": "p", "devices": ["nope"]}, "not a configured device"),
            ({"id": "p", "devices": CARDS, "active_window_s": 0}, "active_window_s"),
            ({"id": "p", "devices": CARDS, "affinity_ttl_s": -1}, "affinity_ttl_s"),
            ({"id": "p", "devices": CARDS, "balance": True}, "balance"),
            ({"devices": CARDS}, "needs `id`"),
        ],
    )
    def test_refusals(self, tmp_path, pool, match):
        with pytest.raises(ConfigError, match=match):
            make_config(tmp_path, devices=self._devices(), pools=[pool])

    def test_a_card_belongs_to_one_pool(self, tmp_path):
        with pytest.raises(ConfigError, match="already in pool"):
            make_config(
                tmp_path,
                devices=self._devices(),
                pools=[POOL, {"id": "other", "devices": ["dragonfly-1"]}],
            )

    def test_a_pool_holds_cards_only(self, tmp_path):
        with pytest.raises(ConfigError, match="not a configured device"):
            make_config(
                tmp_path,
                devices=self._devices(),
                controls=[
                    {
                        "id": "prng",
                        "type": "prng_uniform",
                        "seed": "0x9e3779b97f4a7c15f39cc0605cedc834",
                    }
                ],
                pools=[{"id": "p", "devices": ["dragonfly-0", "prng"]}],
            )


# ── through the router ───────────────────────────────────────────────────────


def _pool_config(tmp_path: Path, **overrides) -> Config:
    data = {"devices": [{"id": d, "type": "mock"} for d in CARDS], "pools": [POOL]}
    data.update(overrides)
    return make_config(tmp_path, **data)


@pytest_asyncio.fixture
async def pool_router(tmp_path):
    config = _pool_config(tmp_path)
    manager = DeviceManager(config)
    await manager.initialize()
    yield SourceRouter(config, manager)
    await manager.shutdown()


class _FailingDriver:
    def start_one_shot(self, num_bytes: int) -> bytes:
        raise RuntimeError("card fell over")


class TestPooledReads:
    async def test_two_concurrent_replies_each_stay_on_one_card(self, pool_router):
        async def reply(reply_id: str) -> list[str]:
            served = []
            for token in range(6):
                read = await pool_router.read(
                    "dragonfly", 64, draw=DrawContext(reply_id=reply_id, token_index=token)
                )
                served.append(read.source_id)
                await asyncio.sleep(0)
            return served

        first, second = await asyncio.gather(reply("r-a"), reply("r-b"))
        assert len(set(first)) == 1 and len(set(second)) == 1
        assert {first[0], second[0]} == set(CARDS)

    async def test_the_read_records_pool_and_affinity(self, pool_router):
        read = await pool_router.read("dragonfly", 32, draw=DrawContext(reply_id="r"))
        assert (read.source_id, read.pool, read.affinity) == ("dragonfly-0", "dragonfly", "new")
        assert read.inputs == [{"id": "dragonfly-0", "kind": "mock", "raw_bytes": 32}]
        again = await pool_router.read("dragonfly", 32, draw=DrawContext(reply_id="r"))
        assert again.affinity == "bound"
        record = pool_router.record_provenance(
            again, protocol="qr_entropy", served_bytes=32, draw=DrawContext(reply_id="r")
        )
        assert record["source_id"] == record["inputs"][0]["id"] == "dragonfly-0"
        assert (record["pool"], record["affinity"], record["reply_id"]) == (
            "dragonfly",
            "bound",
            "r",
        )

    async def test_a_card_that_fails_mid_reply_is_not_replaced(self, pool_router):
        draw = DrawContext(reply_id="r-1")
        assert (await pool_router.read("dragonfly", 16, draw=draw)).source_id == "dragonfly-0"
        manager = pool_router._devices
        manager.devices["dragonfly-0"].driver = _FailingDriver()
        reads_of_1 = manager.devices["dragonfly-1"].requests_served
        for _ in range(3):  # the failing read, then reads of a card in ERROR
            with pytest.raises(SourceUnavailableError, match="never fails over"):
                await pool_router.read("dragonfly", 16, draw=draw)
        assert manager.devices["dragonfly-0"].status == DeviceStatus.ERROR
        assert manager.devices["dragonfly-1"].requests_served == reads_of_1
        assert pool_router.affinity("dragonfly").binding("r-1").device == "dragonfly-0"
        # A new reply is not given the card in ERROR.
        new = await pool_router.read("dragonfly", 16, draw=DrawContext(reply_id="r-2"))
        assert (new.source_id, new.affinity) == ("dragonfly-1", "new")

    async def test_no_online_card_for_a_new_reply(self, pool_router):
        for state in pool_router._devices.devices.values():
            state.status = DeviceStatus.ERROR
        with pytest.raises(SourceUnavailableError, match="no card is available"):
            await pool_router.read("dragonfly", 16, draw=DrawContext(reply_id="r"))

    async def test_pins(self, pool_router):
        pinned = await pool_router.read(
            "dragonfly", 16, draw=DrawContext(reply_id="r", device="dragonfly-1")
        )
        assert (pinned.source_id, pinned.affinity) == ("dragonfly-1", "pinned")
        with pytest.raises(PinError):
            await pool_router.read("dragonfly", 16, draw=DrawContext(device="mock-0"))

    async def test_a_pin_on_a_key_bound_to_one_device(self, pool_router):
        read = await pool_router.read("dragonfly-1", 8, draw=DrawContext(device="dragonfly-1"))
        assert read.source_id == "dragonfly-1" and read.pool is None
        with pytest.raises(PinError, match="needs a key bound to a pool"):
            await pool_router.read("dragonfly-0", 8, draw=DrawContext(device="dragonfly-1"))

    async def test_release_through_the_router(self, pool_router):
        await pool_router.read("dragonfly", 8, draw=DrawContext(reply_id="r-1"))
        await pool_router.read("dragonfly", 8, draw=DrawContext(reply_id="r-2"))
        assert pool_router.release_reply("dragonfly", "r-1")
        assert not pool_router.release_reply("dragonfly-0", "r-2")  # not a pool
        assert not pool_router.release_reply("dragonfly", "")
        read = await pool_router.read("dragonfly", 8, draw=DrawContext(reply_id="r-3"))
        assert read.source_id == "dragonfly-0"

    async def test_a_second_reply_on_a_busy_card_waits_its_turn(self, pool_router):
        state = pool_router._devices.devices["dragonfly-0"]
        await pool_router.read("dragonfly", 8, draw=DrawContext(reply_id="r"))
        await state.lock.acquire()
        task = asyncio.create_task(
            pool_router.read("dragonfly", 8, draw=DrawContext(reply_id="r"))
        )
        await asyncio.sleep(0.05)
        assert not task.done() and state.lock.waiting() == 1
        state.lock.release()
        read = await task
        assert read.source_id == "dragonfly-0"  # waited; never moved to dragonfly-1

    async def test_a_wait_past_the_timeout(self, pool_router):
        state = pool_router._devices.devices["dragonfly-0"]
        await state.lock.acquire()
        try:
            with pytest.raises(TimeoutError):
                await pool_router.read("dragonfly", 8, timeout=0.05, draw=DrawContext())
            assert state.lock.waiting() == 0  # the cancelled wait left the queue
        finally:
            state.lock.release()
        assert not state.lock.locked()


# ── references: always the serving card's own (R27) ──────────────────────────


class TestReferences:
    async def test_each_card_is_referenced_to_its_own_tracker(self, tmp_path):
        from qbert0g.baseline import BaselineTracker
        from qbert0g.fingerprint import load_fingerprint

        fps = {
            "dragonfly-0": write_fingerprint_v2(tmp_path, "dragonfly-0"),
            "dragonfly-1": write_fingerprint_v2(tmp_path, "dragonfly-1", byte_mean=120.0),
        }
        config = _pool_config(
            tmp_path,
            devices=[{"id": d, "type": "mock", "fingerprint": fps[d]} for d in CARDS],
            reference={"window_draws": 16, "sources": CARDS},
        )
        manager = DeviceManager(config)
        await manager.initialize()
        tracker = BaselineTracker.from_config(
            config.reference, {d: load_fingerprint(fps[d]) for d in CARDS}
        )
        router = SourceRouter(config, manager, baseline=tracker)
        try:
            assert router.tracks("dragonfly")
            reads = {}
            for reply in ("r-a", "r-b", "r-a", "r-b"):
                read = await router.read("dragonfly", 800, draw=DrawContext(reply_id=reply))
                reads.setdefault(read.source_id, []).append(read)
            assert set(reads) == set(CARDS)
            for card, card_reads in reads.items():
                expected_mean = 120.0 if card == "dragonfly-1" else 127.5
                for read in card_reads:
                    assert read.observation.reference("frozen")[1] == expected_mean
            assert tracker.fill("dragonfly-0") == 2 and tracker.fill("dragonfly-1") == 2
        finally:
            await manager.shutdown()

    async def test_a_pool_is_tracked_only_when_every_card_is(self, tmp_path):
        from qbert0g.baseline import BaselineTracker
        from qbert0g.fingerprint import load_fingerprint

        fp = write_fingerprint_v2(tmp_path, "dragonfly-0")
        config = _pool_config(
            tmp_path,
            devices=[
                {"id": "dragonfly-0", "type": "mock", "fingerprint": fp},
                {"id": "dragonfly-1", "type": "mock"},
            ],
            reference={"window_draws": 16, "sources": ["dragonfly-0"]},
        )
        manager = DeviceManager(config)
        tracker = BaselineTracker.from_config(
            config.reference, {"dragonfly-0": load_fingerprint(fp)}
        )
        router = SourceRouter(config, manager, baseline=tracker)
        assert router.tracks("dragonfly-0") and not router.tracks("dragonfly")


# ── through the gRPC server ──────────────────────────────────────────────────


@pytest_asyncio.fixture
async def pool_server(tmp_path):
    from qbert0g.server import QbertServer

    srv = QbertServer(_pool_config(tmp_path))
    await srv.start()
    try:
        yield srv
    finally:
        await srv.stop(grace=0.5)


async def _pool_key(srv) -> tuple[tuple[str, str], ...]:
    raw_key, _ = await srv.db.create_api_key(name="engine", primary_device_id="dragonfly")
    return (("api-key", raw_key),)


def _records(srv) -> list[dict]:
    path = Path(srv.config.provenance.path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TestServedPools:
    async def test_acceptance_8_two_replies_two_cards_and_the_records_show_which(
        self, pool_server
    ):
        metadata = await _pool_key(pool_server)
        served: dict[str, list[str]] = {"r-a": [], "r-b": []}
        async with grpc.aio.insecure_channel(f"127.0.0.1:{pool_server.port}") as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            for token in range(4):  # interleaved: both replies are in flight
                for reply_id in served:
                    response = await stub.GetEntropy(
                        entropy_service_pb2.EntropyRequest(
                            bytes_needed=64, reply_id=reply_id, token_index=token
                        ),
                        metadata=metadata,
                    )
                    served[reply_id].append(response.device_id)
        assert served == {"r-a": ["dragonfly-0"] * 4, "r-b": ["dragonfly-1"] * 4}
        records = _records(pool_server)
        assert len(records) == 8
        for record in records:
            card = served[record["reply_id"]][0]
            assert record["source_id"] == record["inputs"][0]["id"] == card
            assert record["pool"] == "dragonfly"
            assert record["affinity"] == ("new" if record["token_index"] == 0 else "bound")

    async def test_end_of_reply_releases_the_card(self, pool_server):
        metadata = await _pool_key(pool_server)
        async with grpc.aio.insecure_channel(f"127.0.0.1:{pool_server.port}") as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)

            async def draw(reply_id: str) -> str:
                response = await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(bytes_needed=16, reply_id=reply_id),
                    metadata=metadata,
                )
                return response.device_id

            assert await draw("r-1") == "dragonfly-0"
            assert await draw("r-2") == "dragonfly-1"
            ended = await stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(end_of_reply=True, reply_id="r-1"),
                metadata=metadata,
            )
            assert ended.data == b"" and ended.api_level == 2
            assert await draw("r-3") == "dragonfly-0"  # r-1's card is free again
        assert pool_server.router.affinity("dragonfly").binding("r-1") is None

    async def test_pins_through_the_gate(self, pool_server):
        metadata = await _pool_key(pool_server)
        async with grpc.aio.insecure_channel(f"127.0.0.1:{pool_server.port}") as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            pinned = await stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(
                    bytes_needed=16, reply_id="r", device="dragonfly-1"
                ),
                metadata=metadata,
            )
            assert pinned.device_id == "dragonfly-1"
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(bytes_needed=16, device="mock-0"),
                    metadata=metadata,
                )
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert "not a card of pool" in exc_info.value.details()
            # The admin key is bound to one device ("*" = the first): a pin of
            # another card is refused, not honoured.
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(bytes_needed=16, device="dragonfly-1"),
                    metadata=(("api-key", ADMIN_KEY),),
                )
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert _records(pool_server)[-1]["affinity"] == "pinned"

    async def test_a_failed_card_is_unavailable_for_its_reply(self, pool_server):
        metadata = await _pool_key(pool_server)
        async with grpc.aio.insecure_channel(f"127.0.0.1:{pool_server.port}") as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            request = entropy_service_pb2.EntropyRequest(bytes_needed=16, reply_id="r")
            assert (await stub.GetEntropy(request, metadata=metadata)).device_id == "dragonfly-0"
            pool_server.devices.devices["dragonfly-0"].status = DeviceStatus.ERROR
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetEntropy(request, metadata=metadata)
            assert exc_info.value.code() == grpc.StatusCode.UNAVAILABLE

    async def test_a_key_bound_to_one_device_behaves_as_before(self, pool_server):
        raw_key, _ = await pool_server.db.create_api_key(
            name="qthought", primary_device_id="dragonfly-1"
        )
        async with grpc.aio.insecure_channel(f"127.0.0.1:{pool_server.port}") as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            for reply_id in ("r-1", "r-2", ""):
                response = await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(bytes_needed=16, reply_id=reply_id),
                    metadata=(("api-key", raw_key),),
                )
                assert response.device_id == "dragonfly-1"
        records = _records(pool_server)
        assert all("pool" not in r and "affinity" not in r for r in records)
        assert pool_server.router.affinity("dragonfly").active_counts() == {
            "dragonfly-0": 0,
            "dragonfly-1": 0,
        }
