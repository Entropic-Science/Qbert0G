"""End-to-end tests of both gRPC services over loopback (mock device).

Uses ``grpc.aio`` client stubs — the server runs on the test's event
loop, so a blocking sync client here would deadlock.
"""

import time
from pathlib import Path

import grpc
import pytest
from conftest import ADMIN_KEY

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
        usage = await server.db.get_usage_today(key["id"])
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
        usage_before = await server.db.get_usage_today(key["id"])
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
        assert [len(r.data) for r in streamed] == [16, 0, 16]  # the stream lives on
        assert [r.sequence_id for r in streamed] == [1, 2, 3]
        usage = await server.db.get_usage_today(key["id"])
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
