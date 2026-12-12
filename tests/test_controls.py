"""PRNG control sources: the keyed generator, the three keying rows, the three controls.

The keyed-generator vectors are pinned from contract-vectors.json
(``keyed_generator``) of the AES-128 task; qr-sampler pins the same values.
"""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pytest

from qbert0g.config import ConfigError, ControlConfig
from qbert0g.controls import (
    GENERATOR,
    MIN_POOL_BYTES,
    Control,
    derive_key,
    key_from_fact,
    keyed_bytes,
    keying_for,
    load_markov_model,
    make_control,
    markov_bytes,
    markov_model_bytes,
    regenerate,
    resample_bytes,
    resample_window_offset,
)

SEED = "0x9e3779b97f4a7c15f39cc0605cedc834"
SEED2 = "0x243f6a8885a308d313198a2e03707344"


def _uniform_config(**overrides) -> ControlConfig:
    kwargs = {"id": "prng-uniform-0", "type": "prng_uniform", "seed": SEED}
    kwargs.update(overrides)
    return ControlConfig(**kwargs)


def _write_model(
    path: Path,
    initial: np.ndarray | None = None,
    transition: np.ndarray | None = None,
    meta: dict | None = None,
) -> str:
    if initial is None:
        initial = np.full(256, 1 / 256)
    if transition is None:
        transition = np.full((256, 256), 1 / 256)
    np.savez(
        path,
        initial=initial,
        transition=transition,
        meta=json.dumps(meta or {"source_device_id": "test"}),
    )
    return str(path)


def _shift_model(tmp_path: Path, start: int = 7) -> str:
    """Deterministic chain: initial one-hot at *start*, row x -> (x+1) % 256."""
    initial = np.zeros(256)
    initial[start] = 1.0
    transition = np.zeros((256, 256))
    for x in range(256):
        transition[x, (x + 1) % 256] = 1.0
    return _write_model(tmp_path / "shift.npz", initial, transition)


def _markov_config(model: str, seed: str = SEED, **overrides) -> ControlConfig:
    kwargs = {"id": "prng-markov-0", "type": "prng_markov", "seed": seed, "model": model}
    kwargs.update(overrides)
    return ControlConfig(**kwargs)


#: contract-vectors.json, keyed_generator.vectors: (seed, position, n, first8, sha256).
KEYED_GENERATOR_VECTORS = [
    (0, 0, 4800, "9bd8e40864baf402",
     "4668e799a82f19262948c1aab3574822094cdeb56ab394eec6535af94254fc3e"),
    (1, 0, 4800, "df8262757ba2b64d",
     "880d6adb0fcd3b0125b5ad25e48a54427242dca8308638a178c9ebb539b91261"),
    (1, 1, 4800, "bb6118551fa11845",
     "d69c5e6551153ddb4b0cd594f1354c27b38e8dea46baa14bca8200e830510391"),
    (1234567890123, 17, 12800, "ebd31222ccf3df15",
     "95784840252f9cca40c7082dcacafea69b1930a83e29a0ccff610b56255fb434"),
    (42, 255, 16, "5aa1482d777bc948",
     "c25b4584effba32074d7aa201c570f67b21c2a1134ad5d627aab98911dec0104"),
    (7, 4096, 10000, "86305c209521508a",
     "5ff0e8ec03394cb215e5c88645a27a32a0af6ad9dbcceb4939917ce59d10c7c0"),
    (9223372036854775807, 3, 4800, "9f3ea25f1d9f5b1d",
     "3bfe8702ec60e57e0fe6fb147f13452c70cd0f3c9ec5dd42209e736dcc52cc4f"),
]

NONCE = bytes(range(16))


def _resample_config(pool: Path, **overrides) -> ControlConfig:
    kwargs = {"id": "prng-resample-0", "type": "prng_resample", "seed": SEED, "pool": str(pool)}
    kwargs.update(overrides)
    return ControlConfig(**kwargs)


def _pool(tmp_path: Path) -> Path:
    """A pool of distinct-looking bytes, just above the minimum size."""
    path = tmp_path / "pool.bin"
    path.write_bytes(keyed_bytes(99, 0, MIN_POOL_BYTES + 4096))
    return path


class TestKeyedGenerator:
    @pytest.mark.parametrize(("seed", "position", "n", "first8", "sha"), KEYED_GENERATOR_VECTORS)
    def test_contract_vectors(self, seed, position, n, first8, sha):
        block = keyed_bytes(seed, position, n)
        assert len(block) == n
        assert block[:8].hex() == first8
        assert hashlib.sha256(block).hexdigest() == sha

    def test_is_the_definition_of_spec_2_6(self):
        gen = np.random.Generator(np.random.Philox(key=5, counter=[0, 0, 0, 9]))
        assert keyed_bytes(5, 9, 300) == gen.bytes(300)

    def test_pure_no_state_between_calls(self):
        first = keyed_bytes(1, 0, 4800)
        keyed_bytes(1, 1, 4800)
        keyed_bytes(2, 0, 99)
        assert keyed_bytes(1, 0, 4800) == first

    def test_positions_and_keys_differ(self):
        assert keyed_bytes(1, 0, 64) != keyed_bytes(1, 1, 64)
        assert keyed_bytes(1, 0, 64) != keyed_bytes(2, 0, 64)

    def test_zero_length(self):
        assert keyed_bytes(1, 0, 0) == b""

    def test_out_of_range_key_or_position_refused(self):
        with pytest.raises(ValueError, match="128-bit"):
            keyed_bytes(1 << 128, 0, 8)
        with pytest.raises(ValueError, match="64-bit"):
            keyed_bytes(1, 1 << 64, 8)


class TestKeying:
    def test_seed_row_uses_the_seed_as_it_is(self):
        keyed = keying_for(int(SEED, 16), seed=1234567890123, reply_id="r", token_index=17)
        assert (keyed.keying, keyed.key, keyed.position) == ("seed", 1234567890123, 17)
        assert keyed.facts == {"seed": 1234567890123}

    def test_reply_row_derives_from_control_seed_and_reply_id(self):
        control_seed = int(SEED, 16)
        keyed = keying_for(control_seed, reply_id="prng_a/probe/p01/0", token_index=4)
        digest = hashlib.sha256(
            control_seed.to_bytes(16, "big") + b"\x00" + b"prng_a/probe/p01/0"
        ).digest()
        assert keyed.keying == "reply"
        assert keyed.key == int.from_bytes(digest[:16], "big")
        assert keyed.position == 4
        assert keyed.facts == {"control_seed": SEED}

    def test_nonce_row_uses_position_zero(self):
        control_seed = int(SEED, 16)
        keyed = keying_for(control_seed, token_index=9, nonce=NONCE)
        assert keyed.keying == "nonce"
        assert keyed.key == derive_key(control_seed, NONCE)
        assert keyed.position == 0
        assert keyed.facts == {"control_seed": SEED, "nonce": NONCE.hex()}

    def test_nonce_row_requires_a_nonce(self):
        with pytest.raises(ValueError, match="nonce"):
            keying_for(int(SEED, 16))

    def test_control_seed_separates_reply_keys(self):
        a = keying_for(int(SEED, 16), reply_id="r-1").key
        b = keying_for(int(SEED2, 16), reply_id="r-1").key
        assert a != b

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"seed": 77, "token_index": 3},
            {"reply_id": "r-9", "token_index": 3},
            {"nonce": NONCE, "token_index": 3},
        ],
    )
    def test_key_from_fact_round_trip(self, kwargs):
        keyed = keying_for(int(SEED, 16), **kwargs)
        fact = {
            "keying": keyed.keying,
            **keyed.facts,
            "reply_id": kwargs.get("reply_id", ""),
            "position": keyed.position,
        }
        assert key_from_fact(fact) == (keyed.key, keyed.position)


class TestUniform:
    def test_uniform_is_the_keyed_generator(self):
        control = Control(_uniform_config())
        data, extra = control.draw(1, 0, 4800)
        assert extra == {}
        assert hashlib.sha256(data).hexdigest() == KEYED_GENERATOR_VECTORS[1][4]

    def test_no_state_between_draws(self):
        a, b = Control(_uniform_config()), Control(_uniform_config())
        a.draw(3, 0, 100)
        assert a.draw(3, 1, 50) == b.draw(3, 1, 50)

    def test_warns_not_quantum_at_construction(self, caplog):
        with caplog.at_level(logging.WARNING):
            Control(_uniform_config())
        assert "NOT quantum" in caplog.text


class TestResample:
    def test_window_offset_definition(self, tmp_path):
        pool = _pool(tmp_path)
        size = pool.stat().st_size
        word = int.from_bytes(keyed_bytes(11, 5, 8), "little")
        assert resample_window_offset(11, 5, size, 12800) == word % (size - 12800 + 1)

    def test_draw_is_the_window_at_that_offset(self, tmp_path):
        pool = _pool(tmp_path)
        control = Control(_resample_config(pool))
        data, extra = control.draw(11, 5, 12800)
        offset = resample_window_offset(11, 5, pool.stat().st_size, 12800)
        assert extra["window_offset"] == offset
        assert data == pool.read_bytes()[offset : offset + 12800]
        assert extra["pool_bytes"] == pool.stat().st_size
        assert extra["pool_sha256"] == hashlib.sha256(pool.read_bytes()).hexdigest()
        assert resample_bytes(str(pool), 11, 5, 12800) == (data, offset)

    def test_no_state_between_draws(self, tmp_path):
        control = Control(_resample_config(_pool(tmp_path)))
        first = control.draw(11, 5, 4800)
        control.draw(11, 6, 4800)
        assert control.draw(11, 5, 4800) == first

    def test_bounds(self, tmp_path):
        size = _pool(tmp_path).stat().st_size
        assert resample_window_offset(1, 0, size, size) == 0
        with pytest.raises(ValueError):
            resample_window_offset(1, 0, size, size + 1)

    def test_small_or_missing_pool_refused(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            Control(_resample_config(tmp_path / "absent.bin"))
        tiny = tmp_path / "tiny.bin"
        tiny.write_bytes(b"\x00" * 1024)
        with pytest.raises(ConfigError, match="minimum"):
            Control(_resample_config(tiny))

    def test_pool_changed_since_startup_fails(self, tmp_path):
        pool = _pool(tmp_path)
        control = Control(_resample_config(pool))
        with open(pool, "ab") as f:
            f.write(b"\x00")
        with pytest.raises(OSError, match="changed size"):
            control.draw(1, 0, 16)


class TestMarkov:
    def test_deterministic_shift_chain(self, tmp_path):
        control = Control(_markov_config(_shift_model(tmp_path, start=7)))
        # First byte from `initial`, then each byte from transition[prev] ...
        data, extra = control.draw(1, 0, 5)
        assert data == bytes([7, 8, 9, 10, 11])
        assert len(extra["model_sha256"]) == 64
        # ... and every draw starts the chain afresh: no state carries over.
        assert control.draw(1, 1, 3)[0] == bytes([7, 8, 9])

    def test_inverse_cdf_of_the_keyed_raw_draws(self, tmp_path):
        model = _write_model(tmp_path / "m.npz")  # uniform rows
        initial, transition, _, _ = load_markov_model(model)
        raws = np.random.Philox(key=21, counter=[0, 0, 0, 4]).random_raw(64)
        expected = bytes(
            min(255, int(np.searchsorted(np.cumsum(initial), float(r) / 2**64, side="right")))
            for r in raws
        )
        data = markov_bytes(np.cumsum(initial), np.cumsum(transition, axis=1), 21, 4, 64)
        assert data == expected  # uniform rows: each byte is its own draw's inverse CDF

    def test_pure_and_offline_regenerable(self, tmp_path):
        model = _write_model(tmp_path / "m.npz")
        a, b = Control(_markov_config(model)), Control(_markov_config(model))
        a.draw(5, 0, 30)
        assert a.draw(5, 2, 40)[0] == b.draw(5, 2, 40)[0] == markov_model_bytes(model, 5, 2, 40)

    def test_model_sha256_and_meta_exposed(self, tmp_path):
        model = _write_model(tmp_path / "m.npz", meta={"source_device_id": "df-0"})
        control = Control(_markov_config(model))
        assert len(control.model_sha256) == 64
        assert control.meta["source_device_id"] == "df-0"

    def test_missing_model_file_rejected(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            Control(_markov_config(str(tmp_path / "nope.npz")))

    def test_non_stochastic_rows_rejected(self, tmp_path):
        transition = np.full((256, 256), 1 / 256)
        transition[3, 3] += 0.5  # row 3 sums to 1.5
        model = _write_model(tmp_path / "bad.npz", transition=transition)
        with pytest.raises(ConfigError, match="sum to 1"):
            load_markov_model(model)

    def test_bad_initial_sum_rejected(self, tmp_path):
        model = _write_model(tmp_path / "bad.npz", initial=np.full(256, 1 / 128))
        with pytest.raises(ConfigError, match="initial"):
            load_markov_model(model)

    def test_wrong_shapes_rejected(self, tmp_path):
        path = tmp_path / "bad.npz"
        np.savez(path, initial=np.full(16, 1 / 16), transition=np.full((256, 256), 1 / 256),
                 meta="{}")
        with pytest.raises(ConfigError, match="initial"):
            load_markov_model(str(path))

    def test_missing_arrays_rejected(self, tmp_path):
        path = tmp_path / "bad.npz"
        np.savez(path, initial=np.full(256, 1 / 256))
        with pytest.raises(ConfigError, match="missing"):
            load_markov_model(str(path))

    def test_warns_not_quantum_at_construction(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING):
            Control(_markov_config(_write_model(tmp_path / "m.npz")))
        assert "NOT quantum" in caplog.text



class TestFactoryAndReplay:
    def test_make_control_builds_a_control(self, tmp_path):
        assert isinstance(make_control(_uniform_config()), Control)
        model = _write_model(tmp_path / "m.npz")
        assert make_control(_markov_config(model)).type == "prng_markov"

    def test_kind_is_prng(self, tmp_path):
        assert make_control(_uniform_config()).kind == "prng"
        assert make_control(_resample_config(_pool(tmp_path))).kind == "prng"

    def test_no_stream_state_attributes(self):
        control = make_control(_uniform_config())
        for gone in ("stream_offset_bytes", "draw_index", "read"):
            assert not hasattr(control, gone)

    def test_regenerate_each_control_from_its_fact(self, tmp_path):
        pool, model = _pool(tmp_path), _write_model(tmp_path / "m.npz")
        controls = [
            (Control(_uniform_config()), {}),
            (Control(_resample_config(pool)), {"pool": str(pool)}),
            (Control(_markov_config(model)), {"model": model}),
        ]
        for control, files in controls:
            keyed = keying_for(control.control_seed, reply_id="r-1", token_index=6)
            data, extra = control.draw(keyed.key, keyed.position, 300)
            fact = {
                "keying": keyed.keying,
                **keyed.facts,
                "reply_id": "r-1",
                "position": keyed.position,
                "raw_bytes": 300,
                "generator": GENERATOR,
                **extra,
            }
            assert regenerate(fact, **files) == data
