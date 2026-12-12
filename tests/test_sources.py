"""SourceRouter: one id namespace, profile no-failover, skew, provenance."""

import asyncio
import json
import logging
import time

import pytest
import pytest_asyncio
from conftest import SEED_A, make_profile_config

import qbert0g.devices as devices_mod
from qbert0g.controls import derive_key, keyed_bytes, regenerate
from qbert0g.devices import DeviceManager, DeviceStatus
from qbert0g.profiles import parity_bytes_needed, xnor
from qbert0g.sources import (
    DrawContext,
    ProvenanceLog,
    ProvenanceWriteError,
    SourceRouter,
    SourceUnavailableError,
)


@pytest_asyncio.fixture
async def router(tmp_path):
    config = make_profile_config(tmp_path)
    manager = DeviceManager(config)
    await manager.initialize()
    r = SourceRouter(config, manager)
    yield r
    await manager.shutdown()


class TestResolution:
    async def test_plain_device_delegates_unchanged(self, router):
        read = await router.read("mock-0", 64)
        assert len(read.data) == 64
        assert read.source_id == "mock-0"
        assert read.transform is None
        assert read.inputs == [{"id": "mock-0", "kind": "mock", "raw_bytes": 64}]
        assert read.max_pair_skew_ns is None

    async def test_plain_device_still_fails_over(self, router):
        router._devices.devices["mock-0"].status = DeviceStatus.ERROR
        read = await router.read("mock-0", 8)
        assert read.source_id == "mock-1"  # failover intact for plain devices

    async def test_profile_id_resolves(self, router):
        read = await router.read("qq-mock", 128)
        assert len(read.data) == 128
        assert read.source_id == "qq-mock"
        assert read.transform == "xnor"
        assert [f["id"] for f in read.inputs] == ["mock-0", "mock-1"]
        assert all(f["kind"] == "mock" for f in read.inputs)
        assert read.max_pair_skew_ns is not None and read.max_pair_skew_ns >= 0

    async def test_profile_never_fails_over(self, router):
        # mock-1 is healthy, but qq-mock's composition includes mock-0:
        # the arm must fail, never silently recompose.
        router._devices.devices["mock-0"].status = DeviceStatus.ERROR
        with pytest.raises(SourceUnavailableError, match="never fail over"):
            await router.read("qq-mock", 16)

    async def test_default_device_id_skips_controls_and_profiles(self, router):
        assert router.default_device_id() == "mock-0"


class TestControls:
    async def test_nonce_row_without_context(self, router):
        read1 = await router.read("prng-a", 100)
        read2 = await router.read("prng-a", 100)
        fact1, fact2 = read1.inputs[0], read2.inputs[0]
        assert fact1["kind"] == "prng"
        assert read1.keying == fact1["keying"] == "nonce"
        assert fact1["control_seed"] == SEED_A and fact1["position"] == 0
        assert fact1["nonce"] != fact2["nonce"]  # one nonce per request
        assert read1.data != read2.data
        for read, fact in ((read1, fact1), (read2, fact2)):
            key = derive_key(int(SEED_A, 16), bytes.fromhex(fact["nonce"]))
            assert read.data == keyed_bytes(key, 0, 100)
            assert read.data == regenerate(fact)  # from the fact alone
        for gone in ("stream_offset_bytes", "draw_index", "seed"):
            assert gone not in fact1

    async def test_seed_row(self, router):
        draw = DrawContext(reply_id="arm/eval/p01/0", token_index=17, seed=1234567890123)
        read = await router.read("prng-a", 12800, draw=draw)
        fact = read.inputs[0]
        assert read.keying == "seed"
        assert fact["seed"] == 1234567890123
        assert (fact["reply_id"], fact["token_index"], fact["position"]) == (
            "arm/eval/p01/0", 17, 17
        )
        assert fact["generator"] == "philox;counter=[0,0,0,token_index]"
        assert "control_seed" not in fact
        # The contract vector (seed 1234567890123, position 17, n 12800).
        assert read.data[:8].hex() == "ebd31222ccf3df15"
        # The seed is used as it is: the control's own seed plays no part.
        other = await router.read("prng-b", 12800, draw=draw)
        assert other.data == read.data

    async def test_reply_row(self, router):
        draw = DrawContext(reply_id="r-7", token_index=3)
        read = await router.read("prng-a", 64, draw=draw)
        fact = read.inputs[0]
        assert read.keying == "reply"
        assert fact["control_seed"] == SEED_A and fact["position"] == 3
        assert read.data == keyed_bytes(derive_key(int(SEED_A, 16), b"r-7"), 3, 64)
        assert read.data == regenerate(fact)
        other = await router.read("prng-b", 64, draw=draw)
        assert other.data != read.data  # the control seed separates controls

    async def test_same_draw_alone_concurrent_and_after_restart(self, tmp_path, router):
        """Acceptance 15a, server half: bytes depend on (seed, position, n) only."""
        wanted = [DrawContext(reply_id="r", token_index=i, seed=99) for i in range(8)]
        alone = [(await router.read("prng-a", 4800, draw=d)).data for d in wanted]

        # Among other requests, in another order, all at once.
        noise = [DrawContext(reply_id=f"x{i}", token_index=i) for i in range(8)]
        mixed = list(reversed(wanted)) + noise
        reads = await asyncio.gather(
            *(router.read("prng-a", 4800 if d.seed else 777, draw=d) for d in mixed)
        )
        concurrent = {d.token_index: r.data for d, r in zip(mixed, reads, strict=True) if d.seed}
        assert [concurrent[i] for i in range(8)] == alone

        # A freshly built router (a restart) serves the same bytes.
        config = make_profile_config(tmp_path / "again")
        manager = DeviceManager(config)
        await manager.initialize()
        try:
            fresh = SourceRouter(config, manager)
            again = [(await fresh.read("prng-a", 4800, draw=d)).data for d in wanted]
        finally:
            await manager.shutdown()
        assert again == alone
        assert alone[0] == keyed_bytes(99, 0, 4800)

    async def test_router_holds_no_control_locks(self, router):
        assert not hasattr(router, "_control_locks")

    async def test_seed_sent_to_a_card_is_ignored(self, router):
        read = await router.read("mock-0", 32, draw=DrawContext(seed=5, reply_id="r"))
        assert read.keying == ""
        assert read.inputs == [{"id": "mock-0", "kind": "mock", "raw_bytes": 32}]

    async def test_pure_prng_profile_keys_inputs_without_the_seed(self, router):
        draw = DrawContext(reply_id="r-1", token_index=2, seed=5)
        read = await router.read("pp-match", 256, draw=draw)
        assert read.keying == ""  # a profile is not a control
        assert [f["keying"] for f in read.inputs] == ["reply", "reply"]
        expected = xnor(regenerate(read.inputs[0]), regenerate(read.inputs[1]))
        assert read.data == expected
        assert [f["kind"] for f in read.inputs] == ["prng", "prng"]
        assert read.max_pair_skew_ns is None  # no pairing constraints for PRNG


class TestMixedAndParity:
    @pytest_asyncio.fixture
    async def mixed_router(self, tmp_path):
        config = make_profile_config(
            tmp_path,
            profiles=[
                {"id": "qp-mix", "transform": "xnor", "inputs": ["mock-0", "prng-a"]},
                {
                    "id": "par-prng",
                    "transform": "parity",
                    "inputs": ["prng-a"],
                    "params": {"taps": [0, 9, 19, 30], "stride": 4, "allow_period4": True},
                },
            ],
        )
        manager = DeviceManager(config)
        await manager.initialize()
        yield SourceRouter(config, manager)
        await manager.shutdown()

    async def test_mixed_profile_kinds_are_explicit(self, mixed_router):
        read = await mixed_router.read("qp-mix", 64)
        assert len(read.data) == 64
        kinds = {f["id"]: f["kind"] for f in read.inputs}
        assert kinds == {"mock-0": "mock", "prng-a": "prng"}
        assert read.inputs[1]["control_seed"] == SEED_A  # prng regenerability facts present

    async def test_parity_raw_consumption_recorded(self, mixed_router):
        read = await mixed_router.read("par-prng", 32)
        assert len(read.data) == 32
        need = parity_bytes_needed(32, [0, 9, 19, 30], 4)
        assert read.inputs[0]["raw_bytes"] == need  # raw consumption is a provenance fact


class TestPairedSkew:
    async def test_skew_over_threshold_warns_but_serves(self, tmp_path, caplog):
        config = make_profile_config(tmp_path, profiles_defaults={"max_skew_ns": 1})
        manager = DeviceManager(config)
        await manager.initialize()
        try:
            # Delay one device so every chunk pair has measurable skew. The
            # delay is longer than one tick of the coarsest monotonic clock
            # the tests run on (15.6 ms on Windows), or the skew reads as 0.
            slow = manager.devices["mock-1"].driver
            real = slow.start_one_shot
            slow.start_one_shot = lambda n: (time.sleep(0.05), real(n))[1]
            router = SourceRouter(config, manager)
            with caplog.at_level(logging.WARNING, logger="qbert0g.sources"):
                read = await router.read("qq-mock", 64)
            assert len(read.data) == 64  # served anyway
            assert read.max_pair_skew_ns > 1
            warnings = [r for r in caplog.records if "pair skew" in r.getMessage()]
            assert len(warnings) == 1
        finally:
            await manager.shutdown()

    async def test_paired_read_chunks_and_stamps(self, tmp_path):
        config = make_profile_config(tmp_path, profiles_defaults={"chunk_bytes": 16})
        manager = DeviceManager(config)
        await manager.initialize()
        try:
            router = SourceRouter(config, manager)
            read = await router.read("qq-mock", 64)  # 4 chunk pairs
            assert len(read.data) == 64
            for fact in read.inputs:
                assert fact["last_chunk_ns"] >= fact["first_chunk_ns"]
        finally:
            await manager.shutdown()


# ── chardev inputs: freshness once per request + health provenance ──────

PCI_0 = "0000_09_00.0"
PCI_1 = "0000_0a_00.0"
PATTERN_A = bytes(range(256)) * 16
PATTERN_B = bytes(reversed(range(256))) * 16


def _chardev_entry(tmp_path, name, pci, payload, *, ready_count="0", error_bits="0000000"):
    node = tmp_path / name
    node.write_bytes(payload)
    sysfs_dir = tmp_path / "sys" / pci
    sysfs_dir.mkdir(parents=True)
    (sysfs_dir / "ready_count").write_text(ready_count)
    (sysfs_dir / "error_present").write_text("1" if error_bits.strip("0") else "0")
    (sysfs_dir / "error_bits").write_text(error_bits)
    return {"id": name, "type": "chardev", "path": str(node), "pci_address": pci}


class TestChardevProfiles:
    async def test_paired_flush_once_then_health_in_facts(self, tmp_path, monkeypatch):
        # df-a has 8 stale bytes (ready_count=2 words). If the flush ran
        # per CHUNK instead of per REQUEST, each chunk would drain 8 more
        # bytes and the served stream could not be the contiguous
        # PATTERN_A[8:] — byte equality below proves flush-once.
        monkeypatch.setattr(devices_mod, "_SYSFS_PCI_ROOT", str(tmp_path / "sys"))
        dev_a = _chardev_entry(
            tmp_path, "df-a", PCI_0, b"S" * 8 + PATTERN_A, ready_count="2",
            error_bits="1100000",
        )
        dev_b = _chardev_entry(tmp_path, "df-b", PCI_1, PATTERN_B)
        config = make_profile_config(
            tmp_path,
            devices=[dev_a, dev_b],
            profiles=[{"id": "qq-df", "transform": "xnor", "inputs": ["df-a", "df-b"]}],
            profiles_defaults={"chunk_bytes": 16},
        )
        manager = DeviceManager(config)
        await manager.initialize()
        try:
            router = SourceRouter(config, manager)
            read = await router.read("qq-df", 64)
            assert read.data == xnor(PATTERN_A[:64], PATTERN_B[:64])
            facts = {f["id"]: f for f in read.inputs}
            assert facts["df-a"]["kind"] == "quantum"
            assert facts["df-a"]["flushed_bytes"] == 8
            assert facts["df-a"]["error_present"] == "1"
            assert facts["df-a"]["error_bits"] == "1100000"
            assert facts["df-b"]["flushed_bytes"] == 0
        finally:
            await manager.shutdown()


# ── provenance log ───────────────────────────────────────────────────────


class TestProvenance:
    async def test_record_shape(self, router, tmp_path):
        read = await router.read("qq-mock", 32)
        record = router.record_provenance(
            read, protocol="qr_entropy", served_bytes=32, sequence_id=123, api_key_id="key-1"
        )
        lines = (tmp_path / "provenance.jsonl").read_text().splitlines()
        assert json.loads(lines[-1]) == record
        assert record["source_id"] == "qq-mock"
        assert record["protocol"] == "qr_entropy"
        assert record["sequence_id"] == 123
        assert record["served_bytes"] == 32
        assert record["transform"] == "xnor"
        assert record["max_pair_skew_ns"] >= 0
        assert record["api_key_id"] == "key-1"
        assert {f["kind"] for f in record["inputs"]} == {"mock"}
        assert record["ts"] and record["request_id"]
        # The draw context is on every record; a caller without one gets the defaults.
        assert (record["reply_id"], record["token_index"], record["request_class"]) == (
            None, 0, "interactive"
        )

    async def test_record_carries_the_draw_context(self, router):
        draw = DrawContext(reply_id="r-3", token_index=11, request_class="research")
        read = await router.read("mock-0", 8, draw=draw)
        record = router.record_provenance(read, protocol="qr_entropy", served_bytes=8, draw=draw)
        assert (record["reply_id"], record["token_index"], record["request_class"]) == (
            "r-3", 11, "research"
        )

    def test_write_failure_logs_and_continues(self, tmp_path, caplog):
        log = ProvenanceLog(str(tmp_path), strict=False)  # a directory: open() fails
        with caplog.at_level(logging.ERROR, logger="qbert0g.sources"):
            log.write({"x": 1})  # must NOT raise
        assert any("Provenance write" in r.getMessage() for r in caplog.records)

    def test_strict_write_failure_raises(self, tmp_path):
        log = ProvenanceLog(str(tmp_path), strict=True)
        with pytest.raises(ProvenanceWriteError):
            log.write({"x": 1})


    def test_rotation_bounds_the_log(self, tmp_path):
        path = tmp_path / "prov.jsonl"
        records = [{"n": n} for n in range(100, 116)]  # equal width: 4 fit under 40 bytes
        log = ProvenanceLog(str(path), strict=True, max_bytes=40, keep_files=2)
        for record in records:
            log.write(record)

        def read(name):
            return [json.loads(line) for line in (tmp_path / name).read_text().splitlines()]

        # The newest records are in the live file, older ones in .1 then .2;
        # the first file's worth has been dropped.
        assert read("prov.jsonl") == records[12:]
        assert read("prov.jsonl.1") == records[8:12]
        assert read("prov.jsonl.2") == records[4:8]
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "prov.jsonl",
            "prov.jsonl.1",
            "prov.jsonl.2",
        ]

    def test_rotation_without_archives_starts_over(self, tmp_path):
        path = tmp_path / "prov.jsonl"
        log = ProvenanceLog(str(path), strict=True, max_bytes=20, keep_files=0)
        for n in range(5):
            log.write({"n": n})
        assert [json.loads(line)["n"] for line in path.read_text().splitlines()][-1] == 4
        assert path.stat().st_size <= 20
        assert [p.name for p in tmp_path.iterdir()] == ["prov.jsonl"]

    def test_zero_max_bytes_never_rotates(self, tmp_path):
        path = tmp_path / "prov.jsonl"
        log = ProvenanceLog(str(path), strict=True, max_bytes=0, keep_files=3)
        for n in range(50):
            log.write({"n": n})
        assert len(path.read_text().splitlines()) == 50
        assert [p.name for p in tmp_path.iterdir()] == ["prov.jsonl"]


class TestDescribe:
    async def test_rows_cover_all_kinds(self, router):
        rows = {r["id"]: r for r in router.describe()}
        assert rows["mock-0"]["kind"] == "mock"
        assert rows["prng-a"]["kind"] == "prng"
        assert rows["prng-a"]["availability"] == "ready"
        assert rows["qq-mock"]["kind"] == "profile"
        assert rows["qq-mock"]["transform"] == "xnor"
        assert rows["qq-mock"]["inputs"] == "mock-0,mock-1"
        assert rows["qq-mock"]["availability"] == "ready"

    async def test_profile_with_downed_input_shows_unavailable(self, router):
        router._devices.devices["mock-1"].status = DeviceStatus.ERROR
        rows = {r["id"]: r for r in router.describe()}
        assert "unavailable" in rows["qq-mock"]["availability"]
        assert "mock-1" in rows["qq-mock"]["availability"]


class TestConcurrentFreshnessNonReuse:
    """AC-6 / spec §7.3 — the load-bearing concurrency guarantee.

    Overlapping draws from two simulated clients funnel through the ONE
    draw card. The :class:`DeviceManager` per-read lock (devices.py)
    serializes them, so every served block is a *unique*, contiguous
    slice of the card's stream — no measured byte is ever served twice —
    and the served ``generation_timestamp_ns`` values are strictly
    ordered by serving order. A CI stand-in ``chardev`` backed by a
    finite, strictly non-repeating stream is the witness: if the device
    lock ever regressed, concurrent ``os.read`` calls on the shared fd
    would interleave and the uniqueness / contiguity assertions would
    fail loudly.
    """

    async def test_two_clients_never_reuse_and_timestamps_ordered(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(devices_mod, "_SYSFS_PCI_ROOT", str(tmp_path / "sys"))
        block = 4096
        draws_per_client = 16
        total = 2 * draws_per_client
        # The card's "FIFO": every 4-byte word is its own big-endian index, so
        # any block-sized slice is unique and its file offset is recoverable
        # from its first word. Sized to be consumed exactly once by all draws.
        words = (total * block) // 4
        stream = b"".join(w.to_bytes(4, "big") for w in range(words))
        device = _chardev_entry(tmp_path, "dragonfly-0", PCI_0, stream, ready_count="0")
        # One draw card, failover off — mirrors the shared qr-server topology.
        config = make_profile_config(
            tmp_path,
            devices=[device],
            controls=[],
            profiles=[],
            server={"listen": "127.0.0.1:0", "failover_enabled": False},
        )
        manager = DeviceManager(config)
        await manager.initialize()
        try:
            router = SourceRouter(config, manager)

            async def client() -> list:
                reads = []
                for _ in range(draws_per_client):
                    reads.append(await router.read("dragonfly-0", block))
                return reads

            # Two clients drawing concurrently → overlapping requests contend
            # for the single device lock.
            batches = await asyncio.gather(client(), client())
            reads = [r for batch in batches for r in batch]

            # 1) Non-reuse: every served block is unique.
            blocks = [r.data for r in reads]
            assert len(set(blocks)) == total

            # 2) Exhaustive & contiguous: the served blocks are exactly the
            #    card stream partitioned into block-sized slices — each
            #    measured byte served once, no gaps, no overlap.
            by_offset = sorted(reads, key=lambda r: int.from_bytes(r.data[:4], "big"))
            offsets = [int.from_bytes(r.data[:4], "big") * 4 for r in by_offset]
            assert offsets == [i * block for i in range(total)]
            assert b"".join(r.data for r in by_offset) == stream

            # 3) generation_timestamp_ns strictly ordered by serving order
            #    (serving order == offset order: the lock hands out contiguous
            #    slices, one measurement instant per served block).
            stamps = [r.timestamp_ns for r in by_offset]
            assert all(
                earlier < later
                for earlier, later in zip(stamps[:-1], stamps[1:], strict=True)
            )
        finally:
            await manager.shutdown()


class TestWatchRead:
    """`sources watch` seam: raw samples through the real serving choreography."""

    async def test_paired_sample_has_chunks_stamps_and_skew(self, router):
        sample = await router.watch_read(["mock-0", "mock-1"], 4)
        assert [len(c) for c in sample.chunks] == [4, 4]
        assert len(sample.capture_ns) == 2
        assert all(ts > 0 for ts in sample.capture_ns)
        assert sample.skew_ns is not None and sample.skew_ns >= 0

    async def test_single_sample_has_no_skew(self, router):
        sample = await router.watch_read(["mock-0"], 4)
        assert len(sample.chunks) == 1 and len(sample.chunks[0]) == 4
        assert sample.skew_ns is None

    async def test_non_device_ids_are_rejected(self, router):
        with pytest.raises(SourceUnavailableError, match="not a device"):
            await router.watch_read(["prng-a"], 4)
        with pytest.raises(SourceUnavailableError, match="not a device"):
            await router.watch_read(["pp-match", "mock-0"], 4)


class TestLockRanks:
    """Profile inputs queue on their card's lock in the request's rank."""

    async def test_research_profile_read_waits_behind_interactive(self, router):
        lock = router._devices.devices["mock-0"].lock
        order: list[str] = []

        async def read(request_class: str) -> None:
            await router.read("raw-mock", 16, draw=DrawContext(request_class=request_class))
            order.append(request_class)

        await lock.acquire()
        research = asyncio.create_task(read("research"))
        await asyncio.sleep(0)
        interactive = asyncio.create_task(read("interactive"))
        await asyncio.sleep(0.01)
        assert lock.waiting(1) == 1 and lock.waiting(0) == 1
        lock.release()
        await asyncio.gather(research, interactive)
        assert order == ["interactive", "research"]

    async def test_pools_are_listed(self, tmp_path):
        config = make_profile_config(
            tmp_path, pools=[{"id": "cards", "devices": ["mock-0", "mock-1"]}]
        )
        manager = DeviceManager(config)
        await manager.initialize()
        try:
            rows = {r["id"]: r for r in SourceRouter(config, manager).describe()}
            assert rows["cards"]["kind"] == "pool"
            assert rows["cards"]["inputs"] == "mock-0,mock-1"
            assert rows["cards"]["availability"] == "ready"
            manager.devices["mock-1"].status = DeviceStatus.ERROR
            rows = {r["id"]: r for r in SourceRouter(config, manager).describe()}
            assert rows["cards"]["availability"] == "1/2 cards online"
        finally:
            await manager.shutdown()
