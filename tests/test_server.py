"""End-to-end tests of both gRPC services over loopback (mock device).

Uses ``grpc.aio`` client stubs — the server runs on the test's event
loop, so a blocking sync client here would deadlock.
"""

import time
from pathlib import Path

import grpc
import pytest
from conftest import ADMIN_KEY

import qbert0g
from qbert0g.proto import (
    entropy_service_pb2,
    entropy_service_pb2_grpc,
    qrng_pb2,
    qrng_pb2_grpc,
)

METADATA = (("api-key", ADMIN_KEY),)


class TestQuantumRNG:
    """The public ``qrng.QuantumRNG`` protocol."""

    async def test_get_random_bytes(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            response = await stub.GetRandomBytes(
                qrng_pb2.RandomRequest(num_bytes=64), metadata=METADATA
            )
        assert len(response.data) == 64
        assert response.device_id == "mock-0"
        # timestamp is epoch MICROseconds, stamped at measurement time
        assert abs(response.timestamp / 1e6 - time.time()) < 60

    async def test_missing_api_key_unauthenticated(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetRandomBytes(qrng_pb2.RandomRequest(num_bytes=8))
        assert exc_info.value.code() == grpc.StatusCode.UNAUTHENTICATED

    async def test_invalid_api_key_unauthenticated(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetRandomBytes(
                    qrng_pb2.RandomRequest(num_bytes=8), metadata=(("api-key", "wrong"),)
                )
        assert exc_info.value.code() == grpc.StatusCode.UNAUTHENTICATED

    async def test_zero_bytes_invalid(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetRandomBytes(
                    qrng_pb2.RandomRequest(num_bytes=0), metadata=METADATA
                )
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    async def test_over_per_request_cap_invalid(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetRandomBytes(
                    qrng_pb2.RandomRequest(num_bytes=16385), metadata=METADATA
                )
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT


class TestEntropyService:
    """The ``qr_entropy.EntropyService`` protocol (qr-sampler's native seam)."""

    async def test_get_entropy_echoes_sequence_id(self, address):
        nonce = 0x7FEDCBA987654321  # a 63-bit commitment nonce, like qr-sampler sends
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            reply = await stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=128, sequence_id=nonce),
                metadata=METADATA,
            )
        assert len(reply.data) == 128
        assert reply.sequence_id == nonce  # echo — enables echo_verified
        assert reply.device_id == "mock-0"
        assert abs(reply.generation_timestamp_ns / 1e9 - time.time()) < 60

    async def test_get_entropy_shares_auth_with_qrng(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(bytes_needed=8)
                )
        assert exc_info.value.code() == grpc.StatusCode.UNAUTHENTICATED

    async def test_stream_entropy_bidi_correlates_by_echo(self, address):
        nonces = [101, 202, 303]
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            call = stub.StreamEntropy(metadata=METADATA)
            replies = []
            for nonce in nonces:
                await call.write(
                    entropy_service_pb2.EntropyRequest(bytes_needed=32, sequence_id=nonce)
                )
                replies.append(await call.read())
            await call.done_writing()
        assert [r.sequence_id for r in replies] == nonces
        assert all(len(r.data) == 32 for r in replies)

    async def test_both_services_share_usage_accounting(self, server, address):
        """A read through either protocol lands in the same usage ledger."""
        async with grpc.aio.insecure_channel(address) as channel:
            qrng_stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            entropy_stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            await qrng_stub.GetRandomBytes(
                qrng_pb2.RandomRequest(num_bytes=10), metadata=METADATA
            )
            await entropy_stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=20), metadata=METADATA
            )
        key = await server.db.validate_api_key(ADMIN_KEY)
        usage = server.accounting.usage_today(key["id"])
        assert usage["bytes_served"] == 30
        assert usage["requests"] == 2


class TestProfileSources:
    """Profiles served through the SAME gate pipeline, both protocols."""

    async def _profile_key(self, profile_server, source_id: str) -> tuple:
        raw_key, info = await profile_server.db.create_api_key(
            name=f"key-{source_id}", primary_device_id=source_id
        )
        return raw_key, info

    async def test_entropy_service_serves_profile_id(self, profile_server, profile_address):
        raw_key, info = await self._profile_key(profile_server, "qq-mock")
        nonce = 0x7FEDCBA987654321
        async with grpc.aio.insecure_channel(profile_address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            reply = await stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=64, sequence_id=nonce),
                metadata=(("api-key", raw_key),),
            )
        assert len(reply.data) == 64  # never empty on success
        assert reply.sequence_id == nonce  # echo survives the profile path
        assert reply.device_id == "qq-mock"  # device_id = the PROFILE id
        assert reply.generation_timestamp_ns > 0

        # One provenance record, kind fields present (spec §13 grpcurl item).
        import json
        from pathlib import Path

        lines = Path(profile_server.config.provenance.path).read_text().splitlines()
        record = json.loads(lines[-1])
        assert record["source_id"] == "qq-mock"
        assert record["protocol"] == "qr_entropy"
        assert record["sequence_id"] == nonce
        assert record["api_key_id"] == info["id"]
        assert [f["kind"] for f in record["inputs"]] == ["mock", "mock"]
        assert record["max_pair_skew_ns"] >= 0

    async def test_qrng_protocol_serves_profile_id(self, profile_server, profile_address):
        raw_key, _ = await self._profile_key(profile_server, "pp-match")
        async with grpc.aio.insecure_channel(profile_address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            reply = await stub.GetRandomBytes(
                qrng_pb2.RandomRequest(num_bytes=32), metadata=(("api-key", raw_key),)
            )
        assert len(reply.data) == 32
        assert reply.device_id == "pp-match"  # profile id on BOTH protocols

    async def test_key_bound_to_control_id(self, profile_server, profile_address):
        raw_key, _ = await self._profile_key(profile_server, "prng-a")
        async with grpc.aio.insecure_channel(profile_address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            reply = await stub.GetRandomBytes(
                qrng_pb2.RandomRequest(num_bytes=16), metadata=(("api-key", raw_key),)
            )
        assert reply.device_id == "prng-a"

    async def test_profile_with_downed_input_is_unavailable(
        self, profile_server, profile_address
    ):
        from qbert0g.devices import DeviceStatus

        raw_key, _ = await self._profile_key(profile_server, "qq-mock")
        profile_server.devices.devices["mock-1"].status = DeviceStatus.ERROR
        try:
            async with grpc.aio.insecure_channel(profile_address) as channel:
                stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await stub.GetEntropy(
                        entropy_service_pb2.EntropyRequest(bytes_needed=8),
                        metadata=(("api-key", raw_key),),
                    )
            assert exc_info.value.code() == grpc.StatusCode.UNAVAILABLE
        finally:
            profile_server.devices.devices["mock-1"].status = DeviceStatus.ONLINE

    async def test_plain_device_request_also_gets_provenance(self, profile_server, profile_address):
        """Plain devices are sources too — every served request is recorded."""
        import json
        from pathlib import Path

        async with grpc.aio.insecure_channel(profile_address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            await stub.GetRandomBytes(
                qrng_pb2.RandomRequest(num_bytes=8), metadata=METADATA
            )
        lines = Path(profile_server.config.provenance.path).read_text().splitlines()
        record = json.loads(lines[-1])
        assert record["source_id"] == "mock-0"  # admin key "*" -> first device
        assert record["transform"] is None
        assert record["protocol"] == "qrng"


class TestFreshnessConfig:
    async def test_timestamps_zero_when_emission_disabled(self, tmp_path):
        from conftest import make_config

        from qbert0g.server import QbertServer

        config = make_config(tmp_path, freshness={"emit_generation_timestamp": False})
        srv = QbertServer(config)
        await srv.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{srv.port}") as channel:
                stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
                reply = await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(bytes_needed=8), metadata=METADATA
                )
            assert reply.generation_timestamp_ns == 0
        finally:
            await srv.stop(grace=0.5)


class TestDrawContextFields:
    """Fields 3-10 / 5-17 of entropy_service.proto exist; this release leaves them unset."""

    def test_request_fields(self):
        names = {f.name: f.number for f in entropy_service_pb2.EntropyRequest.DESCRIPTOR.fields}
        assert names == {
            "bytes_needed": 1,
            "sequence_id": 2,
            "reply_id": 3,
            "token_index": 4,
            "seed": 5,
            "has_seed": 6,
            "request_class": 7,
            "reference": 8,
            "device": 9,
            "end_of_reply": 10,
        }

    def test_response_fields(self):
        names = {f.name: f.number for f in entropy_service_pb2.EntropyResponse.DESCRIPTOR.fields}
        assert names == {
            "data": 1,
            "sequence_id": 2,
            "generation_timestamp_ns": 3,
            "device_id": 4,
            "api_level": 5,
            "keying": 6,
            "ref_applied": 7,
            "ref_stat": 8,
            "ref_mean": 9,
            "ref_se": 10,
            "z_frozen": 11,
            "z_sliding": 12,
            "has_sliding": 13,
            "ref_fingerprint_sha256": 14,
            "ref_window_draws": 15,
            "ref_window_fill": 16,
            "ref_window_bytes": 17,
            "server_version": 18,
        }

    async def test_card_reply_reports_api_level_2_and_no_keying(self, server, address):
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            response = await stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(
                    bytes_needed=16,
                    sequence_id=3,
                    reply_id="r-1",
                    token_index=7,
                    seed=5,
                    has_seed=True,  # a seed sent to a card is ignored
                ),
                metadata=METADATA,
            )
        assert len(response.data) == 16 and response.sequence_id == 3
        assert response.api_level == 2
        assert response.server_version == qbert0g.__version__ != ""
        assert response.keying == "" and response.ref_applied == ""
        record = _last_record(server)
        assert (record["reply_id"], record["token_index"], record["request_class"]) == (
            "r-1", 7, "interactive"
        )
        assert "seed" not in record["inputs"][0]


def _last_record(server) -> dict:
    import json

    path = Path(server.config.provenance.path)
    lines = path.read_text().splitlines() if path.exists() else []
    return json.loads(lines[-1]) if lines else {}


class TestDrawContextServed:
    """The draw context of spec 2.3, served through the gate."""

    async def _control_stub_key(self, profile_server, source_id="prng-a"):
        raw_key, _ = await profile_server.db.create_api_key(
            name=f"k-{source_id}", primary_device_id=source_id
        )
        return (("api-key", raw_key),)

    async def test_control_keying_rows(self, profile_server, profile_address):
        from qbert0g.controls import keyed_bytes

        metadata = await self._control_stub_key(profile_server)
        requests = {
            "seed": entropy_service_pb2.EntropyRequest(
                bytes_needed=4800, reply_id="r", token_index=1, seed=1, has_seed=True
            ),
            "reply": entropy_service_pb2.EntropyRequest(
                bytes_needed=4800, reply_id="r", token_index=1
            ),
            "nonce": entropy_service_pb2.EntropyRequest(bytes_needed=4800),
        }
        async with grpc.aio.insecure_channel(profile_address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            replies = {
                row: await stub.GetEntropy(request, metadata=metadata)
                for row, request in requests.items()
            }
        assert {row: r.keying for row, r in replies.items()} == {
            "seed": "seed", "reply": "reply", "nonce": "nonce"
        }
        assert all(r.api_level == 2 and r.device_id == "prng-a" for r in replies.values())
        # Seed 1, position 1, 4800 bytes: the contract vector.
        assert replies["seed"].data[:8].hex() == "bb6118551fa11845"
        assert replies["seed"].data == keyed_bytes(1, 1, 4800)

    async def test_same_request_twice_same_bytes(self, profile_server, profile_address):
        metadata = await self._control_stub_key(profile_server)
        request = entropy_service_pb2.EntropyRequest(
            bytes_needed=64, reply_id="r-2", token_index=4
        )
        async with grpc.aio.insecure_channel(profile_address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            first = await stub.GetEntropy(request, metadata=metadata)
            await stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=999, reply_id="other"),
                metadata=metadata,
            )
            second = await stub.GetEntropy(request, metadata=metadata)
        assert first.data == second.data

    async def test_end_of_reply_reads_nothing(self, server, address):
        key = await server.db.validate_api_key(ADMIN_KEY)
        usage_before = server.accounting.usage_today(key["id"])
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            unary = await stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(
                    bytes_needed=0, sequence_id=8, reply_id="r-1", end_of_reply=True
                ),
                metadata=METADATA,
            )
            call = stub.StreamEntropy(metadata=METADATA)
            await call.write(entropy_service_pb2.EntropyRequest(bytes_needed=16, sequence_id=1))
            streamed = [await call.read()]
            await call.write(
                entropy_service_pb2.EntropyRequest(
                    bytes_needed=0, sequence_id=2, reply_id="r-1", end_of_reply=True
                )
            )
            streamed.append(await call.read())
            await call.write(entropy_service_pb2.EntropyRequest(bytes_needed=16, sequence_id=3))
            streamed.append(await call.read())
            await call.done_writing()
        assert unary.data == b"" and unary.sequence_id == 8 and unary.api_level == 2
        # Every answer names the server, the empty ones too.
        assert {r.server_version for r in (unary, *streamed)} == {qbert0g.__version__}
        assert [len(r.data) for r in streamed] == [16, 0, 16]  # the stream lives on
        assert [r.sequence_id for r in streamed] == [1, 2, 3]
        usage = server.accounting.usage_today(key["id"])
        assert usage["requests"] == usage_before["requests"] + 2  # the two reads only
        assert usage["bytes_served"] == usage_before["bytes_served"] + 32
        records = Path(server.config.provenance.path).read_text().splitlines()
        assert len(records) == 2  # one per read; end_of_reply writes none

    async def test_end_of_reply_still_needs_a_key(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(end_of_reply=True, reply_id="r")
                )
        assert exc_info.value.code() == grpc.StatusCode.UNAUTHENTICATED

    async def test_unknown_request_class_refused(self, address):
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(bytes_needed=8, request_class="batch"),
                    metadata=METADATA,
                )
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "request_class" in exc_info.value.details()


# ── the raw instrument: references on the byte path (spec 5.5) ─────────────


def _reference_config(tmp_path: Path, *, sources=("mock-0",), window_draws=2, fp=None):
    from conftest import make_config, write_fingerprint_v2

    return make_config(
        tmp_path,
        devices=[
            {
                "id": "mock-0",
                "type": "mock",
                "fingerprint": fp or write_fingerprint_v2(tmp_path, "mock-0"),
            },
        ],
        reference={"window_draws": window_draws, "sources": list(sources)},
    )


@pytest.fixture
async def ref_server(tmp_path: Path):
    from qbert0g.server import QbertServer

    srv = QbertServer(_reference_config(tmp_path))
    await srv.start()
    try:
        yield srv
    finally:
        await srv.stop(grace=0.5)


def _provenance(srv) -> list[dict]:
    import json

    path = Path(srv.config.provenance.path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def _entropy(port: int, *, metadata=METADATA, **fields):
    async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
        stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
        return await stub.GetEntropy(
            entropy_service_pb2.EntropyRequest(**fields), metadata=metadata
        )


class TestRawReference:
    async def test_frozen_reference_fields(self, ref_server):
        import math

        reply = await _entropy(ref_server.port, bytes_needed=4800, reference="frozen")
        sd = 73.90027063549903 / math.sqrt(4800)
        assert reply.ref_applied == "frozen"
        assert reply.ref_mean == 127.5
        assert reply.ref_se == pytest.approx(sd)
        assert reply.ref_stat == pytest.approx(sum(reply.data) / 4800)
        assert reply.z_frozen == pytest.approx((reply.ref_stat - 127.5) / sd)
        assert len(reply.ref_fingerprint_sha256) == 64
        assert reply.ref_window_draws == 2
        assert reply.ref_window_fill == 0 and not reply.has_sliding

    async def test_sliding_cold_start_then_sliding(self, ref_server):
        replies = [
            await _entropy(ref_server.port, bytes_needed=1000, reference="sliding")
            for _ in range(3)
        ]
        assert [r.ref_applied for r in replies] == ["frozen", "frozen", "sliding"]
        assert [r.ref_window_fill for r in replies] == [0, 1, 2]
        assert [r.has_sliding for r in replies] == [False, True, True]
        # z_sliding from the partial window, before sliding is applied.
        assert replies[1].z_sliding != 0.0
        mu_w = (replies[0].ref_stat + replies[1].ref_stat) / 2
        assert replies[2].ref_mean == pytest.approx(mu_w)
        assert replies[2].ref_window_bytes == 2000

    async def test_ideal_does_nothing_but_both_z_travel(self, ref_server):
        for reference in ("", "ideal"):
            reply = await _entropy(ref_server.port, bytes_needed=500, reference=reference)
            assert reply.ref_applied == "" and reply.ref_mean == 0.0
            assert reply.ref_stat > 0 and reply.ref_fingerprint_sha256
        records = _provenance(ref_server)
        assert all("baseline" in r and "reference" not in r for r in records)

    async def test_provenance_baseline_and_reference(self, ref_server):
        await _entropy(ref_server.port, bytes_needed=800, reference="sliding")
        (record,) = _provenance(ref_server)
        assert record["baseline"]["n"] == 800
        assert record["baseline"]["window_fill"] == 0
        assert record["baseline"]["z_sliding"] is None
        assert record["reference"]["asked"] == "sliding"
        assert record["reference"]["applied"] == "frozen"
        assert record["reference"]["mean"] == 127.5

    async def test_reference_on_a_conditioned_request_refused(self, ref_server):
        metadata = (*METADATA, ("qr-conditioning", "aes128"))
        for reference in ("frozen", "sliding"):
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await _entropy(
                    ref_server.port, metadata=metadata, bytes_needed=48, reference=reference
                )
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert "raw draws only" in exc_info.value.details()

    async def test_unknown_reference_refused(self, ref_server):
        with pytest.raises(grpc.aio.AioRpcError) as exc_info:
            await _entropy(ref_server.port, bytes_needed=8, reference="rolling")
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    async def test_conditioned_draw_observed_on_its_raw_bytes(self, ref_server):
        driver = ref_server.devices.devices["mock-0"].driver
        driver.start_one_shot = lambda n: bytes([16]) * n  # a known raw block
        metadata = (*METADATA, ("qr-conditioning", "aes128"))
        reply = await _entropy(ref_server.port, metadata=metadata, bytes_needed=4800)
        assert len(reply.data) == 4800
        assert reply.data != bytes([16]) * 4800  # served bytes are AES output
        # The statistic of a conditioned draw does not travel in the reply ...
        assert reply.ref_stat == 0.0 and not reply.ref_fingerprint_sha256
        # ... but the raw read was observed, before AES, in the window and the record.
        (record,) = _provenance(ref_server)
        assert record["baseline"]["n"] == 12800
        assert record["baseline"]["stat"] == 16.0
        assert ref_server.baseline.fill("mock-0") == 1

    async def test_no_read_is_made_for_the_baseline(self, ref_server):
        state = ref_server.devices.devices["mock-0"]
        calls = []
        original = state.driver.start_one_shot
        state.driver.start_one_shot = lambda n: calls.append(n) or original(n)
        for reference in ("", "frozen", "sliding", "sliding"):
            await _entropy(ref_server.port, bytes_needed=600, reference=reference)
        assert calls == [600, 600, 600, 600]
        assert ref_server.baseline.fill("mock-0") == 2  # W bounds the window


class TestReferenceWithoutTracker:
    async def test_untracked_source_failed_precondition(self, tmp_path):
        from qbert0g.server import QbertServer

        srv = QbertServer(_reference_config(tmp_path, sources=()))
        await srv.start()
        try:
            assert srv.baseline is None
            for reference in ("frozen", "sliding"):
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await _entropy(srv.port, bytes_needed=8, reference=reference)
                assert exc_info.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            # ideal and no reference still serve, with no reference fields.
            reply = await _entropy(srv.port, bytes_needed=8, reference="ideal")
            assert len(reply.data) == 8 and reply.ref_stat == 0.0
            assert "baseline" not in _provenance(srv)[-1]
        finally:
            await srv.stop(grace=0.5)

    async def test_start_refused_without_a_version_2_fingerprint(self, tmp_path):
        import json

        from conftest import FP_V2

        from qbert0g.config import ConfigError
        from qbert0g.server import QbertServer

        v1 = {k: v for k, v in FP_V2.items() if k not in {
            "schema", "byte_acf", "byte_neff_factor", "draw_sd",
            "block_min_entropy_bits", "device_mode",
        }}  # fmt: skip
        path = tmp_path / "v1.json"
        path.write_text(json.dumps(v1), encoding="utf-8")
        srv = QbertServer(_reference_config(tmp_path, fp=str(path)))
        with pytest.raises(ConfigError, match="version 2"):
            await srv.start()
