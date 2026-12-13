"""Cross-repo seam: qr-sampler's ``QuantumGrpcSource`` against a live Qbert0G.

Skipped when qr-sampler is not installed (it lives in a sibling repo:
``pip install -e ../qr-sampler``). When present, this proves the
"seamless" contract end-to-end:

- qr-sampler's DEFAULT method paths (``/qr_entropy.EntropyService/...``)
  resolve against Qbert0G — zero client configuration beyond address+key.
- The pipelined prefetch path gets a true ``sequence_id`` echo, so
  ``echo_verified`` is True (impossible against the legacy protocol).
- ``bidi_streaming`` mode works over ``StreamEntropy``.
- The legacy ``/qrng.QuantumRNG/GetRandomBytes`` path still serves
  qr-sampler's protocol-agnostic unary client (documented field
  collision: no echo, that's expected).
- The draw context of spec 2.3 and the confirmations of spec 2.4: the
  aes128 echo, a seed keyed ``seed`` (bytes equal to qr-sampler's
  ``SeededPrngSource`` with conditioning off, acceptance 15a), the
  reference fields, a card pin, ``end_of_reply``, and an old client's
  ``hash_truncate`` request refused and turned into a labelled fallback.
- The version handshake: every answer names this server's version
  (``EntropyResponse.server_version``, field 18), the client keeps it
  beside ``api_level``, and the engine's status file, which its health
  route serves, publishes both once the server has answered.
- The engine's ideal byte: qr-sampler's default standard deviation is the
  one the characterisation script and the instrument check use here.

The source is sync and runs its own background gRPC loop; the Qbert
server runs on the test's event loop — so every blocking source call is
pushed into an executor thread to keep the server responsive.
"""

import asyncio
import functools
from pathlib import Path

import pytest

qr_sampler = pytest.importorskip("qr_sampler")

from conftest import ADMIN_KEY  # noqa: E402
from qr_sampler.contract import QRSamplerConfig  # noqa: E402
from qr_sampler.entropy.qgrpc.source import QuantumGrpcSource  # noqa: E402

import qbert0g  # noqa: E402


def _source(address: str, **overrides) -> QuantumGrpcSource:
    config = QRSamplerConfig(
        grpc_server_address=address,
        grpc_api_key=ADMIN_KEY,
        fallback_mode="error",  # failures must surface, never mask
        **overrides,
    )
    return QuantumGrpcSource(config)


async def _call(fn, /, *args, **kwargs):
    """Run a blocking qr-sampler call off the server's event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, functools.partial(fn, *args, **kwargs))


class TestDefaultMethodPaths:
    """qr-sampler with ZERO method-path configuration — the seamless case."""

    async def test_unary_fetch_on_default_path(self, address):
        source = _source(address)
        try:
            data = await _call(source.get_random_bytes, 256)
            assert len(data) == 256
        finally:
            await _call(source.close)

    async def test_health_check_reports_authenticated(self, address):
        source = _source(address)
        try:
            await _call(source.warmup)
            health = await _call(source.health_check)
            assert health["authenticated"] is True
        finally:
            await _call(source.close)

    async def test_pipelined_prefetch_is_echo_verified(self, address):
        """The whole point of serving EntropyService natively: the
        commitment nonce comes back, proving post-selection ordering."""
        source = _source(address)
        try:
            await _call(source.warmup)
            ticket = await _call(source.prefetch, 64, 0x0123456789ABCDEF)
            assert ticket is not None
            data = await _call(source.get_random_bytes_with_ticket, 64, ticket)
            assert len(data) == 64
            assert ticket.echo_verified is True
        finally:
            await _call(source.close)

    async def test_bidi_streaming_mode(self, address):
        source = _source(address, grpc_mode="bidi_streaming")
        try:
            for _ in range(3):
                data = await _call(source.get_random_bytes, 32)
                assert len(data) == 32
        finally:
            await _call(source.close)


class TestProfileBackedSource:
    """qr-sampler drawing from a PROFILE id (S10): the new SourceRouter
    path must uphold the same seam invariants as plain devices —
    sequence_id echo (=> echo_verified) and never-empty data."""

    async def _profile_key(self, profile_server, source_id: str) -> str:
        raw_key, _ = await profile_server.db.create_api_key(
            name=f"seam-{source_id}", primary_device_id=source_id
        )
        return raw_key

    async def test_unary_fetch_from_xnor_profile(self, profile_server, profile_address):
        key = await self._profile_key(profile_server, "qq-mock")
        source = QuantumGrpcSource(
            QRSamplerConfig(
                grpc_server_address=profile_address, grpc_api_key=key, fallback_mode="error"
            )
        )
        try:
            data = await _call(source.get_random_bytes, 256)
            assert len(data) == 256  # non-empty data through the profile path
        finally:
            await _call(source.close)

    async def test_pipelined_prefetch_echo_verified_via_profile(
        self, profile_server, profile_address
    ):
        key = await self._profile_key(profile_server, "pp-match")
        source = QuantumGrpcSource(
            QRSamplerConfig(
                grpc_server_address=profile_address, grpc_api_key=key, fallback_mode="error"
            )
        )
        try:
            await _call(source.warmup)
            ticket = await _call(source.prefetch, 64, 0x0123456789ABCDEF)
            assert ticket is not None
            data = await _call(source.get_random_bytes_with_ticket, 64, ticket)
            assert len(data) == 64
            assert ticket.echo_verified is True  # nonce echo survives the router
        finally:
            await _call(source.close)


class TestLegacyMethodPath:
    """The public QuantumRNG protocol still serves qr-sampler's generic
    unary client (documented field collision: sequence_id slot carries
    the µs timestamp, so echo verification stays off — by design)."""

    async def test_unary_fetch_on_qrng_path(self, address):
        source = _source(
            address,
            grpc_method_path="/qrng.QuantumRNG/GetRandomBytes",
            grpc_stream_method_path="",
        )
        try:
            data = await _call(source.get_random_bytes, 128)
            assert len(data) == 128
        finally:
            await _call(source.close)

    async def test_qrng_path_never_echo_verifies(self, address):
        source = _source(
            address,
            grpc_method_path="/qrng.QuantumRNG/GetRandomBytes",
            grpc_stream_method_path="",
        )
        try:
            await _call(source.warmup)
            ticket = await _call(source.prefetch, 16, 0x0123456789ABCDEF)
            assert ticket is not None
            data = await _call(source.get_random_bytes_with_ticket, 16, ticket)
            assert len(data) == 16
            assert ticket.echo_verified is False  # field 2 is a timestamp there
        finally:
            await _call(source.close)


def _sampler_conditioning_fields() -> set[str]:
    import dataclasses

    from qr_sampler.config.conditioning import Conditioning

    return {f.name for f in dataclasses.fields(Conditioning)}


def _sampler_speaks_aes128() -> bool:
    return "discard_bits" in _sampler_conditioning_fields()


class TestConditioningSeam:
    """qr-sampler asks for aes128; Qbert0G applies, echoes, records.

    The two repos each carry their half of the contract (metadata keys,
    canonical echo string, the half rule); this is the only test where
    the real client meets the real server. The aes128 half runs once the
    installed qr-sampler speaks it; until then the mixed-version row
    (old client, new server) is checked instead: the retired request is
    refused and the client surfaces unavailable, never raw bytes.
    """

    @pytest.fixture
    async def cond_address(self, tmp_path):
        from conftest import SEED_A, make_config

        from qbert0g.server import QbertServer

        config = make_config(
            tmp_path,
            controls=[{"id": "prng-a", "type": "prng_uniform", "seed": SEED_A}],
        )
        srv = QbertServer(config)
        await srv.start()
        raw_key, _ = await srv.db.create_api_key(name="ctl", primary_device_id="prng-a")
        try:
            yield f"127.0.0.1:{srv.port}", raw_key, config
        finally:
            await srv.stop(grace=0.5)

    @pytest.mark.parametrize("mode", ["unary", "bidi_streaming"])
    async def test_aes_bytes_replay_from_provenance(self, cond_address, mode):
        if not _sampler_speaks_aes128():
            pytest.skip("installed qr-sampler predates aes128 conditioning")
        import hashlib
        import json
        from pathlib import Path

        from qr_sampler.config.conditioning import Conditioning

        from qbert0g.controls import regenerate
        from qbert0g.profiles import aes128_truncate

        address, raw_key, config = cond_address
        selection = Conditioning(mode="aes128", key="0" * 32, discard_bits=80)
        source = QuantumGrpcSource(
            QRSamplerConfig(
                grpc_server_address=address,
                grpc_api_key=raw_key,
                grpc_mode=mode,
                fallback_mode="error",
            )
        )
        try:
            data = await _call(source.get_random_bytes, 4800, selection)
        finally:
            await _call(source.close)
        assert len(data) == 4800

        record = json.loads(Path(config.provenance.path).read_text().splitlines()[-1])
        fact, cond = record["inputs"][0], record["conditioning"]
        assert fact["kind"] == "prng"
        assert fact["raw_bytes"] == selection.raw_bytes_needed(4800) == 12_800
        raw = regenerate(fact)  # keyed control: the record alone rebuilds the block
        replayed = aes128_truncate(raw, 4800, bytes.fromhex(cond["key"]), cond["discard_bits"])
        assert replayed == data
        assert hashlib.sha256(data).hexdigest() == cond["served_sha256"]

    async def test_old_client_hash_request_is_refused_never_served(self, cond_address):
        """Mixed versions: an old client's retired request gets no bytes at all."""
        if "hash" not in _sampler_conditioning_fields():
            pytest.skip("installed qr-sampler no longer sends the retired mode")
        from qr_sampler.config.conditioning import Conditioning
        from qr_sampler.exceptions import EntropyUnavailableError

        address, raw_key, _config = cond_address
        source = QuantumGrpcSource(
            QRSamplerConfig(
                grpc_server_address=address,
                grpc_api_key=raw_key,
                fallback_mode="error",
                grpc_retry_count=0,
            )
        )
        try:
            with pytest.raises(EntropyUnavailableError):
                await _call(
                    source.get_random_bytes, 64, Conditioning("hash_truncate", "sha256", 128, 16)
                )
            assert len(await _call(source.get_random_bytes, 64)) == 64  # raw still works
        finally:
            await _call(source.close)

    async def test_server_with_conditioning_off_never_yields_raw_as_aes(self, tmp_path):
        """A server that refuses conditioning: the client surfaces unavailable."""
        if not _sampler_speaks_aes128():
            pytest.skip("installed qr-sampler predates aes128 conditioning")
        from conftest import make_config
        from qr_sampler.config.conditioning import Conditioning
        from qr_sampler.exceptions import EntropyUnavailableError

        from qbert0g.server import QbertServer

        srv = QbertServer(make_config(tmp_path, conditioning={"allow_request": False}))
        await srv.start()
        source = _source(f"127.0.0.1:{srv.port}", grpc_retry_count=0)
        try:
            with pytest.raises(EntropyUnavailableError):
                await _call(
                    source.get_random_bytes,
                    64,
                    Conditioning(mode="aes128", key="0" * 32, discard_bits=80),
                )
            assert len(await _call(source.get_random_bytes, 64)) == 64
        finally:
            await _call(source.close)
            await srv.stop(grace=0.5)


# ── The draw context (spec 2.3, 2.4): qr-sampler's DrawContext against Qbert0G ──


def _draw_context(**fields):
    from qr_sampler.entropy.base import DrawContext

    return DrawContext(**fields)


def _aes128():
    from qr_sampler.config.conditioning import Conditioning

    return Conditioning(mode="aes128", key="0" * 32, discard_bits=80)


async def _server(tmp_path, **overrides):
    from conftest import make_config

    from qbert0g.server import QbertServer

    srv = QbertServer(make_config(tmp_path, **overrides))
    await srv.start()
    return srv


class TestDrawContextSeam:
    """Each row of spec 2.4, with the real client meeting the real server."""

    async def test_aes128_echo_equals_the_clients_canonical_string(self, address):
        """The server's ``qr-conditioning-applied`` is what qr-sampler checks against."""
        import grpc
        from qr_sampler.config.conditioning import APPLIED_HEADER

        from qbert0g.proto import entropy_service_pb2, entropy_service_pb2_grpc

        selection = _aes128()
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            call = stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=48, sequence_id=3),
                metadata=(("api-key", ADMIN_KEY), *selection.metadata()),
            )
            response = await call
            initial = dict(await call.initial_metadata())
        assert len(response.data) == 48
        assert initial[APPLIED_HEADER] == selection.canonical()
        assert selection.canonical() == "aes128;00000000000000000000000000000000;80"

        source = _source(address)
        try:  # fallback_mode="error": a missing or different echo would raise here
            data, meta = await _call(source.get_bytes, 4800, _draw_context(conditioning=selection))
        finally:
            await _call(source.close)
        assert len(data) == 4800
        assert meta.api_level == 2
        assert meta.server_version == qbert0g.__version__

    async def test_seed_is_keyed_by_seed_and_equals_the_in_engine_source(self, tmp_path):
        """Acceptance 15a: with conditioning off, a seeded control served by Qbert0G
        gives the bytes qr-sampler's SeededPrngSource gives for the same seed and
        position; the reply confirms ``keying: seed``."""
        from conftest import SEED_A
        from qr_sampler.entropy.seeded import SeededPrngSource

        from qbert0g.controls import keyed_bytes
        from qbert0g.profiles import aes128_truncate

        srv = await _server(
            tmp_path, controls=[{"id": "prng-a", "type": "prng_uniform", "seed": SEED_A}]
        )
        raw_key, _ = await srv.db.create_api_key(name="ctl", primary_device_id="prng-a")
        source = QuantumGrpcSource(
            QRSamplerConfig(
                grpc_server_address=f"127.0.0.1:{srv.port}",
                grpc_api_key=raw_key,
                fallback_mode="error",
            )
        )
        try:
            for seed, position, n in ((42, 0, 4800), (7, 3, 4800), (1234567890123, 17, 64)):
                ctx = _draw_context(seed=seed, reply_id="r-1", token_index=position)
                data, meta = await _call(source.get_bytes, n, ctx)
                assert meta.keying == "seed"
                assert meta.device_id == "prng-a"
                engine = SeededPrngSource(seed)
                engine.set_step(position)
                assert data == engine.get_random_bytes(n)

            # The same control under AES: the 12,800 raw bytes of the same key
            # and position, conditioned. The seed survives the conditioning.
            ctx = _draw_context(conditioning=_aes128(), seed=42, reply_id="r-2", token_index=5)
            data, meta = await _call(source.get_bytes, 4800, ctx)
            assert meta.keying == "seed"
            assert data == aes128_truncate(keyed_bytes(42, 5, 12_800), 4800, bytes(16), 80)
        finally:
            await _call(source.close)
            await srv.stop(grace=0.5)

    async def test_reference_fields_reach_the_client(self, tmp_path):
        from conftest import write_fingerprint_v2

        srv = await _server(
            tmp_path,
            devices=[
                {
                    "id": "mock-0",
                    "type": "mock",
                    "fingerprint": write_fingerprint_v2(tmp_path, "mock-0"),
                }
            ],
            reference={"window_draws": 2, "sources": ["mock-0"]},
        )
        source = _source(f"127.0.0.1:{srv.port}")
        try:
            # Cold start: sliding asked, frozen applied, accepted (spec 2.4).
            data, meta = await _call(
                source.get_bytes, 4800, _draw_context(reference="sliding", reply_id="r-3")
            )
            assert len(data) == 4800
            assert meta.ref_applied == "frozen"
            assert meta.has_sliding is False
            assert meta.ref_mean == pytest.approx(127.5)
            assert meta.ref_se > 0
            assert meta.ref_stat == pytest.approx(sum(data) / len(data))
            assert len(meta.ref_fingerprint_sha256) == 64
            assert meta.ref_window_draws == 2
            assert meta.ref_window_fill == 0

            # Filled before the push: the third draw sees a full window of two.
            applied = []
            for token_index in (1, 2):
                data, meta = await _call(
                    source.get_bytes,
                    4800,
                    _draw_context(reference="sliding", reply_id="r-3", token_index=token_index),
                )
                applied.append(meta.ref_applied)
            assert applied == ["frozen", "sliding"]
            assert meta.has_sliding is True
            assert meta.ref_window_fill == 2
            assert meta.ref_window_bytes == 9600

            _, meta = await _call(
                source.get_bytes, 4800, _draw_context(reference="frozen", reply_id="r-4")
            )
            assert meta.ref_applied == "frozen"
            assert meta.z_frozen == pytest.approx((meta.ref_stat - 127.5) / meta.ref_se)
        finally:
            await _call(source.close)
            await srv.stop(grace=0.5)

    @pytest.fixture
    async def pool_server(self, tmp_path):
        srv = await _server(
            tmp_path,
            devices=[{"id": d, "type": "mock"} for d in ("dragonfly-0", "dragonfly-1")],
            pools=[{"id": "dragonfly", "devices": ["dragonfly-0", "dragonfly-1"]}],
        )
        raw_key, _ = await srv.db.create_api_key(name="engine", primary_device_id="dragonfly")
        try:
            yield srv, raw_key
        finally:
            await srv.stop(grace=0.5)

    async def test_card_pin_is_served_and_confirmed(self, pool_server):
        srv, raw_key = pool_server
        source = QuantumGrpcSource(
            QRSamplerConfig(
                grpc_server_address=f"127.0.0.1:{srv.port}",
                grpc_api_key=raw_key,
                fallback_mode="error",
            )
        )
        try:
            for token_index in range(3):
                _, meta = await _call(
                    source.get_bytes,
                    64,
                    _draw_context(device="dragonfly-1", reply_id="r-pin", token_index=token_index),
                )
                assert meta.device_id == "dragonfly-1"
            binding = srv.router.affinity("dragonfly").binding("r-pin")
            assert binding is not None and binding.device == "dragonfly-1"
        finally:
            await _call(source.close)

    async def test_end_of_reply_releases_the_card(self, pool_server):
        srv, raw_key = pool_server
        source = QuantumGrpcSource(
            QRSamplerConfig(
                grpc_server_address=f"127.0.0.1:{srv.port}",
                grpc_api_key=raw_key,
                fallback_mode="error",
            )
        )
        affinity = srv.router.affinity("dragonfly")
        ctx = _draw_context(reply_id="r-eor")
        try:
            _, meta = await _call(source.get_bytes, 64, ctx)
            assert meta.device_id in ("dragonfly-0", "dragonfly-1")
            assert affinity.binding("r-eor") is not None
            assert source.server_api_level == 2
            assert source.server_version == qbert0g.__version__
            records_before = len(Path(srv.config.provenance.path).read_text().splitlines())

            assert await _call(source.release_reply, ctx) is True
            for _ in range(100):  # fire-and-forget on the client's own loop
                if affinity.binding("r-eor") is None:
                    break
                await asyncio.sleep(0.02)
            assert affinity.binding("r-eor") is None
            # end_of_reply reads nothing and writes no provenance record.
            records_after = len(Path(srv.config.provenance.path).read_text().splitlines())
            assert records_after == records_before
        finally:
            await _call(source.close)

    async def test_old_style_hash_request_becomes_a_labelled_fallback(self, address):
        """An old client's ``hash_truncate`` request: refused with the retirement
        message, never served; behind qr-sampler's fallback wrapper the token is
        a labelled fallback with no server facts."""
        import grpc
        from qr_sampler.config.conditioning import RETIREMENT_MESSAGE, Conditioning
        from qr_sampler.entropy.base import EMPTY_BYTE_META
        from qr_sampler.entropy.fallback import FallbackEntropySource
        from qr_sampler.entropy.system import SystemEntropySource

        from qbert0g.proto import entropy_service_pb2, entropy_service_pb2_grpc

        # The constructor does not validate, so this is the old client's request.
        retired = Conditioning(mode="hash_truncate", key="0" * 32, discard_bits=80)
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as refused:
                await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(bytes_needed=64, sequence_id=1),
                    metadata=(("api-key", ADMIN_KEY), *retired.metadata()),
                )
        assert refused.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert refused.value.details() == RETIREMENT_MESSAGE

        wrapped = FallbackEntropySource(_source(address, grpc_retry_count=0), SystemEntropySource())
        try:
            data, meta = await _call(wrapped.get_bytes, 64, _draw_context(conditioning=retired))
            assert len(data) == 64
            assert meta == EMPTY_BYTE_META
            assert wrapped.last_source_used == "system"
        finally:
            await _call(wrapped.close)


class TestVersionHandshake:
    """What the evals harness records at readiness: who served the bytes."""

    @pytest.mark.parametrize("mode", ["unary", "bidi_streaming"])
    async def test_every_answer_names_the_server(self, address, mode):
        source = _source(address, grpc_mode=mode)
        try:
            assert (source.server_api_level, source.server_version) == (0, "")  # not heard yet
            _, meta = await _call(source.get_bytes, 64, _draw_context(reply_id="r-v"))
            assert (meta.api_level, meta.server_version) == (2, qbert0g.__version__)
            assert (source.server_api_level, source.server_version) == (2, qbert0g.__version__)
        finally:
            await _call(source.close)

    async def test_the_engines_health_route_reports_this_server(
        self, address, tmp_path, monkeypatch
    ):
        """The path the version takes in production: Qbert0G answers, the
        default lane's wrapper publishes the status file, the health route of
        the engine reads it."""
        from qr_sampler.engines.vllm.health import build_entropy_health_payload
        from qr_sampler.entropy.fallback import FallbackEntropySource
        from qr_sampler.entropy.system import SystemEntropySource
        from qr_sampler.logging.token_log import TOKEN_LOG_VERSION

        monkeypatch.setenv("QR_ENTROPY_STATUS_FILE", str(tmp_path / "status.json"))
        monkeypatch.setenv("QR_SAMPLER_PERF_FILE", "")
        monkeypatch.setenv("QR_SAMPLER_FREEZE_FILE", "")
        lane = FallbackEntropySource(_source(address), SystemEntropySource())
        try:
            lane.enable_status_publishing()
            before = build_entropy_health_payload()
            assert before["entropy_server"] is None  # the server has not answered yet
            assert before["sampler_version"] == qr_sampler.__version__
            assert before["token_log_version"] == TOKEN_LOG_VERSION

            data, meta = await _call(lane.get_bytes, 4800, _draw_context(reply_id="r-h"))
            assert len(data) == 4800 and meta.server_version == qbert0g.__version__
            after = build_entropy_health_payload()
            assert after["entropy_server"] == {"api_level": 2, "version": qbert0g.__version__}
            assert after["rpc_ok"] is True and after["fallback_count"] == 0
        finally:
            await _call(lane.close)


class TestIdealByte:
    def test_the_engine_and_the_characterisation_agree_on_the_ideal_byte(self):
        """``u`` under AES in a characterisation report is computed here with
        the constants the engine samples with. They are one uniform byte's."""
        import importlib.util
        import math

        from qr_sampler.config.model import UNIFORM_BYTE_MEAN, UNIFORM_BYTE_STD

        script = Path(__file__).resolve().parent.parent / "scripts" / "characterise.py"
        spec = importlib.util.spec_from_file_location("characterise_for_seam", script)
        characterise = importlib.util.module_from_spec(spec)
        import sys

        sys.modules[spec.name] = characterise
        try:
            spec.loader.exec_module(characterise)
        finally:
            sys.modules.pop(spec.name, None)
        assert QRSamplerConfig().population_std == UNIFORM_BYTE_STD == characterise.IDEAL_STD
        assert QRSamplerConfig().population_mean == UNIFORM_BYTE_MEAN == characterise.IDEAL_MEAN
        assert math.sqrt((256**2 - 1) / 12) == UNIFORM_BYTE_STD
