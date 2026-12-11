"""Request-selected conditioning (aes128) and the prng_resample control.

Transform semantics are pinned on the published AES vectors of the
contract (NIST AESAVS ECBGFSbox128 count 0, the zero block, FIPS-197
C.1, and the two-block vector); the served path is proven by provenance
replay — rebuild the raw block from the record (or the card dump),
re-apply the recorded transform, and compare with the record's
``served_sha256``. No uniformity threshold is asserted on served output.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import grpc
import numpy as np
import pytest
import pytest_asyncio
from conftest import ADMIN_KEY, SEED_A, make_config

from qbert0g.config import (
    DISCARD_BITS_ALLOWED,
    HALF_RULE_MESSAGE,
    RETIREMENT_MESSAGE,
    ConditioningConfig,
    Config,
    ConfigError,
    ControlConfig,
)
from qbert0g.controls import (
    MIN_POOL_BYTES,
    Control,
    keyed_bytes,
    make_control,
    regenerate,
    resample_window_offset,
)
from qbert0g.devices import MockDevice
from qbert0g.profiles import (
    AES128_DEFAULT,
    CONDITIONING_APPLIED_HEADER,
    RAW,
    Conditioning,
    ConditioningError,
    aes128_raw_bytes_needed,
    aes128_truncate,
    conditioning_from_metadata,
)
from qbert0g.proto import (
    entropy_service_pb2,
    entropy_service_pb2_grpc,
    purity_service_pb2,
    purity_service_pb2_grpc,
    qrng_pb2,
    qrng_pb2_grpc,
)
from qbert0g.server import QbertServer

_SCRIPT = Path(__file__).parent.parent / "scripts" / "conditioning_check.py"
_spec = importlib.util.spec_from_file_location("conditioning_check", _SCRIPT)
conditioning_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conditioning_check)

ON = ConditioningConfig()
KEY = (("api-key", ADMIN_KEY),)
AES = (*KEY, ("qr-conditioning", "aes128"))

ZERO_KEY = "00000000000000000000000000000000"
DEFAULT_CANONICAL = "aes128;00000000000000000000000000000000;80"

#: (key, block, AES-128 output, served at 80 bits discarded), pinned from
#: the contract's vectors; never recomputed here.
VECTORS = [
    pytest.param(
        ZERO_KEY,
        "f34481ec3cc627bacd5dc3fb08f273e6",
        "0336763e966d92595a567cc9ce537f5e",
        "0336763e966d",
        id="aesavs-gfsbox128-0",
    ),
    pytest.param(
        ZERO_KEY,
        "00000000000000000000000000000000",
        "66e94bd4ef8a2c3b884cfa59ca342b2e",
        "66e94bd4ef8a",
        id="zero-block-zero-key",
    ),
    pytest.param(
        "000102030405060708090a0b0c0d0e0f",
        "00112233445566778899aabbccddeeff",
        "69c4e0d86a7b0430d8cdb78070b4c55a",
        "69c4e0d86a7b",
        id="fips197-c1",
    ),
]
TWO_BLOCKS_RAW = "f34481ec3cc627bacd5dc3fb08f273e600000000000000000000000000000000"
TWO_BLOCKS_AES = "0336763e966d92595a567cc9ce537f5e66e94bd4ef8a2c3b884cfa59ca342b2e"
TWO_BLOCKS_SERVED_80 = "0336763e966d66e94bd4ef8a"


def _two_blocks_head(kept: int) -> str:
    """The first *kept* bytes of each of the two AES output blocks, in order."""
    return TWO_BLOCKS_AES[: 2 * kept] + TWO_BLOCKS_AES[32 : 32 + 2 * kept]


# ── the normative transform ──────────────────────────────────────────────


class TestAes128Truncate:
    @pytest.mark.parametrize(("key", "block", "aes_output", "served_80"), VECTORS)
    def test_published_vectors_at_the_default(self, key, block, aes_output, served_80):
        out = aes128_truncate(bytes.fromhex(block), 6, bytes.fromhex(key), 80)
        assert out.hex() == served_80
        assert out.hex() == aes_output[:12]  # the FIRST 48 bits; the last 80 discarded

    @pytest.mark.parametrize(("key", "block", "aes_output", "served_80"), VECTORS)
    @pytest.mark.parametrize("discard_bits", DISCARD_BITS_ALLOWED)
    def test_every_allowed_discard_serves_the_head(
        self, key, block, aes_output, served_80, discard_bits
    ):
        kept = (128 - discard_bits) // 8
        out = aes128_truncate(bytes.fromhex(block), kept, bytes.fromhex(key), discard_bits)
        assert out.hex() == aes_output[: 2 * kept]
        assert aes128_raw_bytes_needed(kept, discard_bits) == 16

    def test_two_blocks_no_chaining(self):
        raw = bytes.fromhex(TWO_BLOCKS_RAW)
        assert aes128_truncate(raw, 12, bytes(16), 80).hex() == TWO_BLOCKS_SERVED_80
        assert aes128_truncate(raw, 16, bytes(16), 64).hex() == _two_blocks_head(8)

    def test_blocks_are_independent(self):
        """Changing block 1 leaves block 0's output untouched (no chaining, no counter)."""
        a = bytes(32)
        b = bytes(16) + bytes([1]) * 16
        out_a = aes128_truncate(a, 12, bytes(16), 80)
        out_b = aes128_truncate(b, 12, bytes(16), 80)
        assert out_a[:6] == out_b[:6]
        assert out_a[6:] != out_b[6:]
        # Equal blocks give equal outputs: nothing but block and key matter.
        assert out_a[:6] == out_a[6:]

    def test_output_cut_to_request_and_tail_block_fully_consumed(self):
        raw = bytes(range(256))
        assert aes128_raw_bytes_needed(7, 80) == 32  # two whole blocks
        out = aes128_truncate(raw, 7, bytes(16), 80)
        assert len(out) == 7
        assert out == aes128_truncate(raw, 12, bytes(16), 80)[:7]

    def test_standard_draw_reads_12800_raw_bytes(self):
        assert AES128_DEFAULT.raw_bytes_needed(4800) == 12_800
        assert AES128_DEFAULT.kept_bytes == 6
        assert AES128_DEFAULT.canonical() == DEFAULT_CANONICAL

    def test_short_input_is_an_error(self):
        with pytest.raises(ValueError, match="needs 32 input bytes"):
            aes128_truncate(bytes(31), 7, bytes(16), 80)

    @pytest.mark.parametrize("discard_bits", [0, 48, 56, 63, 65, 79, 121, 128])
    def test_out_of_rule_discard_is_an_error(self, discard_bits):
        with pytest.raises(ValueError) as exc_info:
            aes128_truncate(bytes(16), 1, bytes(16), discard_bits)
        assert str(exc_info.value) == HALF_RULE_MESSAGE

    def test_key_length_is_an_error(self):
        with pytest.raises(ValueError, match="16-byte key"):
            aes128_truncate(bytes(16), 6, bytes(15), 80)


class TestSelection:
    def test_no_header_is_raw(self):
        assert conditioning_from_metadata({"api-key": "k"}, ON) is RAW
        assert RAW.canonical() == "raw"
        assert RAW.raw_bytes_needed(100) == 100

    def test_mode_only_takes_server_defaults(self):
        c = conditioning_from_metadata({"qr-conditioning": "aes128"}, ON)
        assert c == AES128_DEFAULT
        assert c.canonical() == DEFAULT_CANONICAL

    def test_explicit_parameters_and_lower_case_echo(self):
        c = conditioning_from_metadata(
            {
                "qr-conditioning": "aes128",
                "qr-conditioning-key": "000102030405060708090A0B0C0D0E0F",
                "qr-conditioning-discard-bits": "64",
            },
            ON,
        )
        assert c == Conditioning("aes128", bytes(range(16)), 64)
        assert c.canonical() == "aes128;000102030405060708090a0b0c0d0e0f;64"
        assert c.kept_bytes == 8

    @pytest.mark.parametrize("discard_bits", DISCARD_BITS_ALLOWED)
    def test_every_allowed_discard_is_accepted(self, discard_bits):
        c = conditioning_from_metadata(
            {"qr-conditioning": "aes128", "qr-conditioning-discard-bits": str(discard_bits)}, ON
        )
        assert c.discard_bits == discard_bits
        assert c.kept_bytes == (128 - discard_bits) // 8

    @pytest.mark.parametrize("discard_bits", ["56", "0", "63", "65", "84", "128", "136", "x"])
    def test_half_rule_refusals(self, discard_bits):
        with pytest.raises(ConditioningError) as exc_info:
            conditioning_from_metadata(
                {"qr-conditioning": "aes128", "qr-conditioning-discard-bits": discard_bits}, ON
            )
        assert str(exc_info.value) == HALF_RULE_MESSAGE

    @pytest.mark.parametrize("key", ["00", "0" * 31, "0" * 33, "0" * 64, "g" * 32, ""])
    def test_key_length_refusals(self, key):
        with pytest.raises(ConditioningError, match="exactly 128 bits"):
            conditioning_from_metadata(
                {"qr-conditioning": "aes128", "qr-conditioning-key": key}, ON
            )

    def test_key_not_in_permitted_list(self):
        only_zero = ConditioningConfig(keys=(ZERO_KEY,))
        assert conditioning_from_metadata({"qr-conditioning": "aes128"}, only_zero)
        with pytest.raises(ConditioningError, match="not permitted"):
            conditioning_from_metadata(
                {"qr-conditioning": "aes128", "qr-conditioning-key": "11" * 16}, only_zero
            )

    def test_discard_not_permitted_by_operator(self):
        narrow = ConditioningConfig(discard_bits=(80,))
        with pytest.raises(ConditioningError, match="not permitted on this server"):
            conditioning_from_metadata(
                {"qr-conditioning": "aes128", "qr-conditioning-discard-bits": "64"}, narrow
            )

    @pytest.mark.parametrize(
        "metadata",
        [
            {"qr-conditioning": "hash_truncate"},
            {"qr-conditioning": "aes128", "qr-conditioning-hash": "sha256"},
            {"qr-conditioning-hash": "sha256"},
            {"qr-conditioning-in-bytes": "128"},
            {"qr-conditioning": "raw", "qr-conditioning-keep-bytes": "16"},
        ],
    )
    def test_retired_mode_and_headers_refused_with_the_message(self, metadata):
        with pytest.raises(ConditioningError) as exc_info:
            conditioning_from_metadata(metadata, ON)
        assert str(exc_info.value) == RETIREMENT_MESSAGE

    @pytest.mark.parametrize(
        ("metadata", "match"),
        [
            ({"qr-conditioning": "sha256"}, "mode must be one of"),
            ({"qr-conditioning": "aes256"}, "mode must be one of"),
            ({"qr-conditioning-key": ZERO_KEY}, "sent without"),
            ({"qr-conditioning": "raw", "qr-conditioning-discard-bits": "80"}, "sent without"),
        ],
    )
    def test_other_refusals(self, metadata, match):
        with pytest.raises(ConditioningError, match=match):
            conditioning_from_metadata(metadata, ON)

    def test_disabled_server_refuses_but_still_serves_raw(self):
        off = ConditioningConfig(allow_request=False)
        assert conditioning_from_metadata({"qr-conditioning": "raw"}, off) is RAW
        with pytest.raises(ConditioningError, match="disabled"):
            conditioning_from_metadata({"qr-conditioning": "aes128"}, off)

    def test_mode_not_enabled(self):
        none = ConditioningConfig(modes=())
        with pytest.raises(ConditioningError, match="not enabled"):
            conditioning_from_metadata({"qr-conditioning": "aes128"}, none)


class TestConfig:
    def test_default_is_aes_on(self, tmp_path):
        cond = make_config(tmp_path).conditioning
        assert cond.allow_request is True
        assert cond.modes == ("aes128",)
        assert cond.default_key == ZERO_KEY
        assert cond.default_discard_bits == 80
        assert cond.discard_bits == DISCARD_BITS_ALLOWED
        assert cond.keys == "any"

    def test_full_section_parses_and_normalises_keys(self, tmp_path):
        cond = make_config(
            tmp_path,
            conditioning={
                "allow_request": True,
                "modes": ["aes128"],
                "default_key": "000102030405060708090A0B0C0D0E0F",
                "default_discard_bits": 96,
                "discard_bits": [80, 96],
                "keys": ["000102030405060708090a0b0c0d0e0f", ZERO_KEY],
            },
        ).conditioning
        assert cond.default_key == "000102030405060708090a0b0c0d0e0f"
        assert cond.keys == ("000102030405060708090a0b0c0d0e0f", ZERO_KEY)
        assert cond.discard_bits == (80, 96)
        assert cond.default_discard_bits == 96

    def test_unknown_key_rejected(self, tmp_path):
        with pytest.raises(ConfigError, match="unknown key"):
            make_config(tmp_path, conditioning={"allow_requests": True})

    @pytest.mark.parametrize(
        "section",
        [
            {"hashes": ["sha256"]},
            {"default_hash": "sha256"},
            {"default_in_bytes": 128},
            {"default_keep_bytes": 16},
            {"max_in_bytes": 4096},
        ],
    )
    def test_retired_keys_refused_with_the_message(self, tmp_path, section):
        with pytest.raises(ConfigError) as exc_info:
            make_config(tmp_path, conditioning=section)
        assert RETIREMENT_MESSAGE in str(exc_info.value)
        assert next(iter(section)) in str(exc_info.value)

    def test_retired_mode_refused_with_the_message(self, tmp_path):
        with pytest.raises(ConfigError) as exc_info:
            make_config(tmp_path, conditioning={"modes": ["hash_truncate"]})
        assert RETIREMENT_MESSAGE in str(exc_info.value)

    @pytest.mark.parametrize(
        "section",
        [
            {"default_discard_bits": 56},
            {"default_discard_bits": 84},
            {"default_discard_bits": "80"},
            {"discard_bits": [64, 48]},
            {"discard_bits": [128]},
        ],
    )
    def test_half_rule_in_config(self, tmp_path, section):
        with pytest.raises(ConfigError) as exc_info:
            make_config(tmp_path, conditioning=section)
        assert HALF_RULE_MESSAGE in str(exc_info.value)

    @pytest.mark.parametrize(
        ("section", "match"),
        [
            ({"default_key": "00"}, "exactly 128 bits"),
            ({"keys": ["0" * 31]}, "exactly 128 bits"),
            ({"keys": ["11" * 16]}, "default_key .* is not in `keys`"),
            ({"keys": []}, "`keys` must be"),
            ({"keys": "some"}, "`keys` must be"),
            ({"discard_bits": [64], "default_discard_bits": 80}, "not in `discard_bits`"),
            ({"discard_bits": []}, "non-empty list"),
            ({"modes": ["raw"]}, "modes entry"),
            ({"modes": ["aes256"]}, "modes entry"),
        ],
    )
    def test_invalid_sections_rejected(self, tmp_path, section, match):
        with pytest.raises(ConfigError, match=match):
            make_config(tmp_path, conditioning=section)

    def test_resample_requires_pool_and_pool_is_resample_only(self, tmp_path):
        with pytest.raises(ConfigError, match="`pool`"):
            make_config(
                tmp_path, controls=[{"id": "r", "type": "prng_resample", "seed": SEED_A}]
            )
        with pytest.raises(ConfigError, match="only applies to prng_resample"):
            make_config(
                tmp_path,
                controls=[{"id": "u", "type": "prng_uniform", "seed": SEED_A, "pool": "x"}],
            )


# ── prng_resample ────────────────────────────────────────────────────────


def _write_pool(tmp_path: Path, size: int = MIN_POOL_BYTES) -> Path:
    """A deterministic pool of keyed-generator bytes."""
    path = tmp_path / "pool.bin"
    path.write_bytes(keyed_bytes(int(SEED_A, 16), 0, size))
    return path


def _write_model(tmp_path: Path) -> Path:
    """A Markov model with a skewed initial row and uniform transitions."""
    initial = np.linspace(1.0, 2.0, 256)
    path = tmp_path / "markov.npz"
    np.savez(
        path,
        initial=initial / initial.sum(),
        transition=np.full((256, 256), 1 / 256),
        meta=json.dumps({"source_device_id": "mock-0"}),
    )
    return path


def _resample_config(pool: Path) -> ControlConfig:
    return ControlConfig(id="resample-0", type="prng_resample", seed=SEED_A, pool=str(pool))


class TestResampleControl:
    def test_serves_contiguous_pool_windows(self, tmp_path):
        pool = _write_pool(tmp_path)
        data = pool.read_bytes()
        control = make_control(_resample_config(pool))
        assert isinstance(control, Control)
        assert control.kind == "prng"
        assert control.pool_sha256 == hashlib.sha256(data).hexdigest()
        for position in range(5):
            window, extra = control.draw(7, position, 1000)
            offset = extra["window_offset"]
            assert window == data[offset : offset + 1000]
            assert offset == resample_window_offset(7, position, len(data), 1000)

    def test_windows_stay_inside_the_pool(self, tmp_path):
        size = MIN_POOL_BYTES
        for position in range(200):
            offset = resample_window_offset(int(SEED_A, 16), position, size, size - 3)
            assert 0 <= offset <= 3
        assert resample_window_offset(int(SEED_A, 16), 0, size, size) == 0
        with pytest.raises(ValueError, match="pool size"):
            resample_window_offset(int(SEED_A, 16), 0, size, size + 1)

    def test_missing_or_tiny_pool_refuses_startup(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            make_control(_resample_config(tmp_path / "absent.bin"))
        tiny = tmp_path / "tiny.bin"
        tiny.write_bytes(bytes(1024))
        with pytest.raises(ConfigError, match="minimum"):
            make_control(_resample_config(tiny))


# ── the served path ──────────────────────────────────────────────────────


def _conditioning_config(tmp_path: Path, **overrides) -> Config:
    pool = _write_pool(tmp_path)
    data = {
        "limits": {
            "max_bytes_per_request": 16384,
            "max_bytes_per_day": 10_000_000,
            "rate_limit_per_minute": 10_000,
        },
        "controls": [
            {"id": "prng-a", "type": "prng_uniform", "seed": SEED_A},
            {"id": "resample-0", "type": "prng_resample", "seed": SEED_A, "pool": str(pool)},
            {
                "id": "markov-0",
                "type": "prng_markov",
                "seed": SEED_A,
                "model": str(_write_model(tmp_path)),
            },
        ],
    }
    data.update(overrides)
    return make_config(tmp_path, **data)


@pytest_asyncio.fixture
async def cond_server(tmp_path: Path):
    srv = QbertServer(_conditioning_config(tmp_path))
    await srv.start()
    try:
        yield srv
    finally:
        await srv.stop(grace=0.5)


async def _key_for(server: QbertServer, source_id: str) -> tuple[tuple[str, str], ...]:
    raw_key, _info = await server.db.create_api_key(
        name=f"k-{source_id}", primary_device_id=source_id
    )
    return (("api-key", raw_key),)


def _records(server: QbertServer) -> list[dict]:
    path = Path(server.config.provenance.path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _card_serves(monkeypatch, dump: bytes) -> None:
    """The mock card serves *dump* (from its start) instead of os.urandom."""
    monkeypatch.setattr(MockDevice, "start_one_shot", lambda self, n: dump[:n])


class TestServedConditioning:
    async def test_raw_request_is_unchanged_and_unechoed(self, cond_server):
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            call = stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=64, sequence_id=7), metadata=KEY
            )
            response = await call
            initial = dict(await call.initial_metadata())
        assert len(response.data) == 64
        assert CONDITIONING_APPLIED_HEADER not in initial
        assert "conditioning" not in _records(cond_server)[-1]

    async def test_explicit_raw_is_echoed(self, cond_server):
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            call = stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=64),
                metadata=(*KEY, ("qr-conditioning", "raw")),
            )
            await call
            initial = dict(await call.initial_metadata())
        assert initial[CONDITIONING_APPLIED_HEADER] == "raw"

    @pytest.mark.parametrize(("key", "block", "aes_output", "served_80"), VECTORS)
    async def test_published_vectors_through_a_served_request(
        self, cond_server, monkeypatch, key, block, aes_output, served_80
    ):
        """Acceptance 1: a known raw block on the card gives the vector's head."""
        _card_serves(monkeypatch, bytes.fromhex(block))
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            call = stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=6, sequence_id=1),
                metadata=(*AES, ("qr-conditioning-key", key)),
            )
            response = await call
            initial = dict(await call.initial_metadata())
        assert response.data.hex() == served_80 == aes_output[:12]
        assert initial[CONDITIONING_APPLIED_HEADER] == f"aes128;{key};80"
        assert _records(cond_server)[-1]["conditioning"] == {
            "mode": "aes128",
            "key": key,
            "discard_bits": 80,
            "raw_bytes": 16,
            "raw_sha256": hashlib.sha256(bytes.fromhex(block)).hexdigest(),
            "served_sha256": hashlib.sha256(bytes.fromhex(served_80)).hexdigest(),
        }

    async def test_two_block_vector_through_a_served_request(self, cond_server, monkeypatch):
        _card_serves(monkeypatch, bytes.fromhex(TWO_BLOCKS_RAW))
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            response = await stub.GetRandomBytes(
                qrng_pb2.RandomRequest(num_bytes=12), metadata=AES
            )
        assert response.data.hex() == TWO_BLOCKS_SERVED_80

    @pytest.mark.parametrize("discard_bits", DISCARD_BITS_ALLOWED)
    async def test_every_discard_through_a_served_request(
        self, cond_server, monkeypatch, discard_bits
    ):
        _card_serves(monkeypatch, bytes.fromhex(TWO_BLOCKS_RAW))
        kept = (128 - discard_bits) // 8
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            call = stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=2 * kept),
                metadata=(*AES, ("qr-conditioning-discard-bits", str(discard_bits))),
            )
            response = await call
            initial = dict(await call.initial_metadata())
        assert response.data.hex() == _two_blocks_head(kept)
        assert initial[CONDITIONING_APPLIED_HEADER] == f"aes128;{ZERO_KEY};{discard_bits}"

    async def test_card_dump_replays_with_the_script(self, cond_server, monkeypatch, tmp_path):
        """Acceptance 2 for a card: dump + record -> served bytes (served_sha256)."""
        dump = keyed_bytes(int(SEED_A, 16), 0, 12_800)
        _card_serves(monkeypatch, dump)
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            response = await stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=4800, sequence_id=9),
                metadata=AES,
            )
        record = _records(cond_server)[-1]
        assert record["inputs"][0]["kind"] == "mock"
        assert record["conditioning"]["raw_bytes"] == 12_800
        raw = conditioning_check.raw_block(record, dump=dump)
        result = conditioning_check.replay(record, raw)
        assert result["raw_ok"] and result["served_ok"]
        assert result["served"] == response.data
        assert result["canonical"] == DEFAULT_CANONICAL

        dump_path = tmp_path / "read.bin"
        dump_path.write_bytes(dump)
        cli = ["replay", cond_server.config.provenance.path, "--sequence-id", "9"]
        assert conditioning_check.main([*cli, "--dump", str(dump_path)]) == 0
        shifted = tmp_path / "shifted.bin"
        shifted.write_bytes(b"\x00" + dump)
        assert conditioning_check.main([*cli, "--dump", str(shifted)]) == 1
        assert conditioning_check.main(cli) == 2  # a card read needs its dump

    async def test_aes_control_replays_from_provenance_alone(self, cond_server):
        """THE pipeline proof: record -> raw block -> transform -> served bytes."""
        address = f"127.0.0.1:{cond_server.port}"
        key = await _key_for(cond_server, "prng-a")
        metadata = (
            *key,
            ("qr-conditioning", "aes128"),
            ("qr-conditioning-key", "000102030405060708090a0b0c0d0e0f"),
            ("qr-conditioning-discard-bits", "64"),
        )
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            call = stub.GetEntropy(
                entropy_service_pb2.EntropyRequest(bytes_needed=100, sequence_id=42),
                metadata=metadata,
            )
            response = await call
            initial = dict(await call.initial_metadata())
        assert initial[CONDITIONING_APPLIED_HEADER] == (
            "aes128;000102030405060708090a0b0c0d0e0f;64"
        )
        assert response.sequence_id == 42
        assert len(response.data) == 100

        record = _records(cond_server)[-1]
        cond = record["conditioning"]
        fact = record["inputs"][0]
        assert record["served_bytes"] == 100
        assert fact["kind"] == "prng"  # never laundered by the cipher
        assert fact["raw_bytes"] == cond["raw_bytes"] == 13 * 16
        assert fact["keying"] == "nonce"  # this caller sent no draw context
        raw = regenerate(fact)
        assert hashlib.sha256(raw).hexdigest() == cond["raw_sha256"]
        replayed = aes128_truncate(
            raw, record["served_bytes"], bytes.fromhex(cond["key"]), cond["discard_bits"]
        )
        assert replayed == response.data
        assert hashlib.sha256(replayed).hexdigest() == cond["served_sha256"]
        result = conditioning_check.replay(record, conditioning_check.raw_block(record))
        assert result["raw_ok"] and result["served_ok"]

    async def test_aes_resample_control_replays_with_its_pool(self, cond_server):
        address = f"127.0.0.1:{cond_server.port}"
        key = await _key_for(cond_server, "resample-0")
        pool = cond_server.config.controls[1].pool
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            await stub.GetRandomBytes(
                qrng_pb2.RandomRequest(num_bytes=480),
                metadata=(*key, ("qr-conditioning", "aes128")),
            )
        record = _records(cond_server)[-1]
        with pytest.raises(conditioning_check.ReplayError, match="--pool"):
            conditioning_check.raw_block(record)
        raw = conditioning_check.raw_block(record, pool=pool)
        result = conditioning_check.replay(record, raw)
        assert result["raw_ok"] and result["served_ok"]

    async def test_resample_control_replays_from_provenance_alone(self, cond_server):
        address = f"127.0.0.1:{cond_server.port}"
        key = await _key_for(cond_server, "resample-0")
        pool = cond_server.config.controls[1].pool
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            first = await stub.GetRandomBytes(qrng_pb2.RandomRequest(num_bytes=500), metadata=key)
            second = await stub.GetRandomBytes(
                qrng_pb2.RandomRequest(num_bytes=500), metadata=key
            )
        assert first.device_id == "resample-0"
        for response, record in zip((first, second), _records(cond_server)[-2:], strict=True):
            fact = record["inputs"][0]
            assert fact["kind"] == "prng"
            assert fact["pool_sha256"] == hashlib.sha256(Path(pool).read_bytes()).hexdigest()
            assert regenerate(fact, pool=pool) == response.data
            assert Path(pool).read_bytes()[fact["window_offset"] :][:500] == response.data

    @pytest.mark.parametrize(
        ("source_id", "files"),
        [("prng-a", {}), ("resample-0", {"pool": 1}), ("markov-0", {"model": 2})],
    )
    async def test_each_keyed_control_replays_with_the_script(
        self, cond_server, source_id, files
    ):
        """Acceptance 2 for every control, seed row: record -> block -> AES -> served."""
        address = f"127.0.0.1:{cond_server.port}"
        key = await _key_for(cond_server, source_id)
        request = entropy_service_pb2.EntropyRequest(
            bytes_needed=4800,
            sequence_id=77,
            reply_id="arm/eval/p01/0",
            token_index=17,
            seed=1234567890123,
            has_seed=True,
            request_class="research",
        )
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            response = await stub.GetEntropy(request, metadata=(*key, *AES[1:]))
        assert response.keying == "seed" and response.api_level == 2
        assert response.device_id == source_id
        record = _records(cond_server)[-1]
        assert (record["reply_id"], record["token_index"], record["request_class"]) == (
            "arm/eval/p01/0", 17, "research"
        )
        fact = record["inputs"][0]
        assert fact["kind"] == "prng" and fact["keying"] == "seed"
        assert fact["seed"] == 1234567890123 and fact["position"] == 17
        assert fact["raw_bytes"] == 12_800

        args = {
            "pool": cond_server.config.controls[1].pool,
            "model": cond_server.config.controls[2].model,
        }
        given = {name: args[name] for name in files}
        result = conditioning_check.replay(record, conditioning_check.raw_block(record, **given))
        assert result["raw_ok"] and result["served_ok"]
        assert result["served"] == response.data
        cli = ["replay", cond_server.config.provenance.path, "--sequence-id", "77"]
        for name, value in given.items():
            cli += [f"--{name}", value]
        assert conditioning_check.main(cli) == 0
        if source_id == "prng-a":
            # The uniform control's raw block is the contract vector itself.
            raw = conditioning_check.raw_block(record)
            assert hashlib.sha256(raw).hexdigest() == (
                "95784840252f9cca40c7082dcacafea69b1930a83e29a0ccff610b56255fb434"
            )

    async def test_pre_keyed_control_record_is_refused(self):
        record = {"inputs": [{"id": "prng-a", "kind": "prng", "raw_bytes": 16, "seed": SEED_A,
                              "stream_offset_bytes": 0}]}
        with pytest.raises(conditioning_check.ReplayError, match="predates keyed"):
            conditioning_check.raw_block(record)

    async def test_aes_device_records_shas_and_quantum_kind(self, cond_server):
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            call = stub.GetRandomBytes(qrng_pb2.RandomRequest(num_bytes=32), metadata=AES)
            response = await call
            initial = dict(await call.initial_metadata())
        assert len(response.data) == 32
        assert initial[CONDITIONING_APPLIED_HEADER] == DEFAULT_CANONICAL
        record = _records(cond_server)[-1]
        assert record["inputs"][0]["kind"] == "mock"
        assert record["inputs"][0]["raw_bytes"] == 96  # ceil(32 / 6) blocks of 16
        assert record["conditioning"]["mode"] == "aes128"
        assert record["conditioning"]["key"] == ZERO_KEY  # public: recorded in full
        assert record["conditioning"]["served_sha256"] == (
            hashlib.sha256(response.data).hexdigest()
        )

    async def test_stream_echoes_once_and_conditions_every_message(self, cond_server):
        address = f"127.0.0.1:{cond_server.port}"

        async def requests():
            for seq in (1, 2, 3):
                yield entropy_service_pb2.EntropyRequest(bytes_needed=48, sequence_id=seq)

        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            call = stub.StreamEntropy(requests(), metadata=AES)
            replies = [reply async for reply in call]
            initial = dict(await call.initial_metadata())
        assert [r.sequence_id for r in replies] == [1, 2, 3]
        assert all(len(r.data) == 48 for r in replies)
        assert all(r.api_level == 2 for r in replies)
        assert initial[CONDITIONING_APPLIED_HEADER] == DEFAULT_CANONICAL
        assert all("conditioning" in rec for rec in _records(cond_server)[-3:])

    async def test_cap_applies_to_raw_bytes(self, cond_server):
        """16384-byte cap: 6144 AES bytes read exactly 16384 raw (ok); 6150 do not."""
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            ok = await stub.GetRandomBytes(qrng_pb2.RandomRequest(num_bytes=6144), metadata=AES)
            assert len(ok.data) == 6144
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetRandomBytes(qrng_pb2.RandomRequest(num_bytes=6150), metadata=AES)
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert f"16400 raw bytes under {DEFAULT_CANONICAL}" in exc_info.value.details()

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            ((("qr-conditioning-discard-bits", "56"),), HALF_RULE_MESSAGE),
            ((("qr-conditioning-key", "00" * 15),), None),
            ((("qr-conditioning-hash", "sha256"),), RETIREMENT_MESSAGE),
        ],
    )
    async def test_invalid_selection_is_invalid_argument(self, cond_server, extra, message):
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = qrng_pb2_grpc.QuantumRNGStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetRandomBytes(
                    qrng_pb2.RandomRequest(num_bytes=8), metadata=(*AES, *extra)
                )
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        if message is not None:
            assert exc_info.value.details() == message

    async def test_retired_mode_is_refused_never_served(self, cond_server):
        address = f"127.0.0.1:{cond_server.port}"
        before = len(_records(cond_server))
        async with grpc.aio.insecure_channel(address) as channel:
            stub = entropy_service_pb2_grpc.EntropyServiceStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetEntropy(
                    entropy_service_pb2.EntropyRequest(bytes_needed=8),
                    metadata=(*KEY, ("qr-conditioning", "hash_truncate")),
                )
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert exc_info.value.details() == RETIREMENT_MESSAGE
        assert len(_records(cond_server)) == before  # nothing read or served in its place

    async def test_disabled_server_refuses_aes(self, tmp_path):
        srv = QbertServer(_conditioning_config(tmp_path, conditioning={"allow_request": False}))
        await srv.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{srv.port}") as channel:
                stub = qrng_pb2_grpc.QuantumRNGStub(channel)
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await stub.GetRandomBytes(qrng_pb2.RandomRequest(num_bytes=8), metadata=AES)
        finally:
            await srv.stop(grace=0.5)
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "disabled" in exc_info.value.details()

    async def test_draws_refuse_conditioning(self, cond_server):
        address = f"127.0.0.1:{cond_server.port}"
        async with grpc.aio.insecure_channel(address) as channel:
            stub = purity_service_pb2_grpc.PurityServiceStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.GetDraw(purity_service_pb2.DrawRequest(sequence_id=1), metadata=AES)
        # FAILED_PRECONDITION (no integration.sources) fires first on this
        # config; either way a conditioned draw is never served.
        assert exc_info.value.code() in (
            grpc.StatusCode.INVALID_ARGUMENT,
            grpc.StatusCode.FAILED_PRECONDITION,
        )


# ── acceptance 3: no hash is offered as conditioning anywhere ────────────

_REPO = Path(__file__).parent.parent

#: A hash named as a conditioning choice, its retired parameters, or the
#: retired device whitening mode. Integrity SHA-256 (raw_sha256,
#: served_sha256, pool/model/fingerprint/key hashes) does not match.
_RETIRED_PATTERNS = (
    r"hash_truncate",
    r"sha512|sha-512",
    r"sha3_256|sha3-256",
    r"blake2b",
    r"conditioning-(hash|in-bytes|keep-bytes)",
    r"\b(default_hash|default_in_bytes|default_keep_bytes|max_in_bytes|keep_bytes|in_bytes)\b",
    r"\bhashes\s*:|\"hashes\"",  # the retired config key, not the word
    r"== \"sha256\"",
    r"post_processing[^\n]*sha256",
    r"\"sha256\": 0",
)

#: The only places outside the changelog and the tests that may name them:
#: the refusal messages and the retired names they refuse.
_ALLOWED_LINES = {
    "src/qbert0g/config.py": {
        '"post_processing: sha256 was retired; the device runs in mode `raw` and "',
        '"`hash_truncate` conditioning (SHA-256, SHA-512, SHA3-256, BLAKE2b) was retired. "',
        'RETIRED_CONDITIONING_MODE = "hash_truncate"',
        '{"hashes", "default_hash", "default_in_bytes", "default_keep_bytes", "max_in_bytes"}',
        'if pp_mode == "sha256":',
        'if override == "sha256":',
    },
    "src/qbert0g/profiles.py": {
        '"qr-conditioning-hash",',
        '"qr-conditioning-in-bytes",',
        '"qr-conditioning-keep-bytes",',
    },
}


def _tracked_files() -> list[str]:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=_REPO, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [
        f
        for f in out.splitlines()
        if f != "CHANGELOG.md"
        and not f.startswith("tests/")
        and not f.endswith(("_pb2.py", "_pb2_grpc.py", ".npz", ".bin"))
    ]


def test_no_hash_is_offered_as_conditioning_outside_refusals():
    import re

    patterns = [re.compile(p, re.IGNORECASE) for p in _RETIRED_PATTERNS]
    hits = []
    for rel in _tracked_files():
        path = _REPO / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        allowed = _ALLOWED_LINES.get(rel, set())
        for number, line in enumerate(text.splitlines(), 1):
            if any(p.search(line) for p in patterns) and line.strip() not in allowed:
                hits.append(f"{rel}:{number}: {line.strip()}")
    assert hits == []


def test_refusal_messages_are_the_contract_text():
    assert RETIREMENT_MESSAGE == (
        "`hash_truncate` conditioning (SHA-256, SHA-512, SHA3-256, BLAKE2b) was retired. "
        "Use mode `aes128` with a key and the bits discarded."
    )
    assert HALF_RULE_MESSAGE == (
        "Bits discarded must be a whole number of bytes between 64 and 120. "
        "Serving more than half of each block may compromise the integrity of the signal."
    )
