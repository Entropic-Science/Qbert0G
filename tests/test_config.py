"""Config schema: strict validation, fail-loud guards."""

import pytest

from qbert0g.config import POST_PROCESSING_RETIRED_MESSAGE, Config, ConfigError


def _minimal(**overrides) -> dict:
    data = {"devices": [{"id": "mock-0", "type": "mock"}]}
    data.update(overrides)
    return data


class TestDefaults:
    def test_minimal_config_loads_with_safe_defaults(self):
        config = Config.from_dict(_minimal())
        assert config.server.listen == "127.0.0.1:50051"
        assert config.server.unix_socket == ""
        assert config.post_processing_mode == "raw"
        assert config.freshness.flush_device_buffer is True
        assert config.freshness.emit_generation_timestamp is True
        assert config.limits.max_bytes_per_request == 2_097_152
        assert config.auth.header == "api-key"

    def test_qcc_mode_mapping(self):
        config = Config.from_dict(_minimal(post_processing={"mode": "raw"}))
        assert config.qcc_mode_for(config.devices[0]) == 1
        config = Config.from_dict(_minimal(post_processing={"mode": "raw_samples"}))
        assert config.qcc_mode_for(config.devices[0]) == 2

    def test_device_post_processing_override_wins(self):
        config = Config.from_dict(
            {
                "post_processing": {"mode": "raw"},
                "devices": [{"id": "d0", "type": "mock", "post_processing": "raw_samples"}],
            }
        )
        assert config.qcc_mode_for(config.devices[0]) == 2

    def test_retired_sha256_device_mode_refused_globally(self):
        with pytest.raises(ConfigError) as exc_info:
            Config.from_dict(_minimal(post_processing={"mode": "sha256"}))
        assert str(exc_info.value) == POST_PROCESSING_RETIRED_MESSAGE

    def test_retired_sha256_device_mode_refused_on_a_device(self):
        with pytest.raises(ConfigError, match=r"devices\[d0\]: post_processing: sha256 was"):
            Config.from_dict(
                {
                    "post_processing": {"mode": "raw"},
                    "devices": [{"id": "d0", "type": "mock", "post_processing": "sha256"}],
                }
            )


class TestRejections:
    def test_unknown_top_level_key_rejected(self):
        with pytest.raises(ConfigError, match="unknown key"):
            Config.from_dict(_minimal(post_procesing={"mode": "raw"}))  # typo

    def test_unknown_section_key_rejected(self):
        with pytest.raises(ConfigError, match="unknown key"):
            Config.from_dict(_minimal(server={"host": "0.0.0.0"}))  # old schema

    def test_pooling_refused(self):
        with pytest.raises(ConfigError, match="pooling"):
            Config.from_dict(_minimal(freshness={"allow_pooling": True}))

    def test_pregeneration_refused(self):
        with pytest.raises(ConfigError, match="pooling"):
            Config.from_dict(_minimal(freshness={"allow_pregeneration": True}))

    def test_bad_post_processing_mode_rejected(self):
        with pytest.raises(ConfigError, match="post_processing.mode"):
            Config.from_dict(_minimal(post_processing={"mode": "whitened"}))

    def test_bad_device_type_rejected(self):
        with pytest.raises(ConfigError, match="type"):
            Config.from_dict({"devices": [{"id": "d0", "type": "hopeium"}]})

    def test_hardware_device_requires_path(self):
        with pytest.raises(ConfigError, match="path"):
            Config.from_dict({"devices": [{"id": "d0", "type": "dragonfly"}]})

    def test_duplicate_device_id_rejected(self):
        with pytest.raises(ConfigError, match="duplicate"):
            Config.from_dict(
                {"devices": [{"id": "d0", "type": "mock"}, {"id": "d0", "type": "mock"}]}
            )

    def test_no_bind_rejected(self):
        with pytest.raises(ConfigError, match="listen"):
            Config.from_dict(_minimal(server={"listen": "", "unix_socket": ""}))

    def test_missing_config_file_is_an_error(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            Config.load(tmp_path / "nope.yaml")


class TestChardev:
    """PCIe Dragonfly char-device entries (type `chardev`)."""

    def test_chardev_accepted_with_pci_address(self):
        config = Config.from_dict(
            {
                "devices": [
                    {
                        "id": "dragonfly-0",
                        "type": "chardev",
                        "path": "/dev/qrngDF0",
                        "pci_address": "0000:09:00.0",
                    }
                ]
            }
        )
        assert config.devices[0].type == "chardev"
        assert config.devices[0].pci_address == "0000:09:00.0"

    def test_pci_address_defaults_to_none(self):
        config = Config.from_dict(
            {"devices": [{"id": "df-0", "type": "chardev", "path": "/dev/qrngDF0"}]}
        )
        assert config.devices[0].pci_address is None

    def test_chardev_requires_path(self):
        with pytest.raises(ConfigError, match="path"):
            Config.from_dict({"devices": [{"id": "df-0", "type": "chardev"}]})

    def test_pci_address_rejected_on_non_chardev_types(self):
        for dev_type, path in [("mock", ""), ("dragonfly", "/dev/ttyQRNG0")]:
            with pytest.raises(ConfigError, match="pci_address"):
                Config.from_dict(
                    {
                        "devices": [
                            {
                                "id": "d0",
                                "type": dev_type,
                                "path": path,
                                "pci_address": "0000:09:00.0",
                            }
                        ]
                    }
                )

    def test_post_processing_rejected_on_chardev(self):
        # chardev has no qcc-cli -P chain: it serves whatever the DMA delivers.
        with pytest.raises(ConfigError, match="post_processing"):
            Config.from_dict(
                {
                    "devices": [
                        {
                            "id": "df-0",
                            "type": "chardev",
                            "path": "/dev/qrngDF0",
                            "post_processing": "raw",
                        }
                    ]
                }
            )

    def test_chardev_has_no_oneshot_limit(self):
        from qbert0g.config import ONE_SHOT_LIMITS

        assert "chardev" not in ONE_SHOT_LIMITS


def _controls(*entries) -> list:
    default = {
        "id": "prng-uniform-0",
        "type": "prng_uniform",
        "seed": "0x9e3779b97f4a7c15f39cc0605cedc834",
    }
    return [dict(default, **e) for e in entries] if entries else [default]


class TestControls:
    """PRNG control sources (`controls:` section)."""

    def test_prng_uniform_accepted(self):
        config = Config.from_dict(_minimal(controls=_controls()))
        assert config.controls[0].id == "prng-uniform-0"
        assert config.controls[0].type == "prng_uniform"
        assert config.controls[0].seed_int == 0x9E3779B97F4A7C15F39CC0605CEDC834

    def test_prng_markov_accepted_with_model(self):
        config = Config.from_dict(
            _minimal(
                controls=_controls(
                    {"id": "prng-markov-0", "type": "prng_markov", "model": "/models/df0.npz"}
                )
            )
        )
        assert config.controls[0].model == "/models/df0.npz"

    def test_controls_default_to_empty(self):
        config = Config.from_dict(_minimal())
        assert config.controls == []
        assert config.profiles == []

    def test_unknown_control_key_rejected(self):
        with pytest.raises(ConfigError, match="unknown key"):
            Config.from_dict(_minimal(controls=_controls({"sed": "typo"})))

    def test_unknown_control_type_rejected(self):
        with pytest.raises(ConfigError, match="type"):
            Config.from_dict(_minimal(controls=_controls({"type": "prng_mersenne"})))

    def test_seed_required(self):
        entry = _controls()[0]
        del entry["seed"]
        with pytest.raises(ConfigError, match="seed"):
            Config.from_dict(_minimal(controls=[entry]))

    def test_seed_must_be_128_bit_hex(self):
        for bad in ("42", "0x42", "0x" + "f" * 31, "0x" + "f" * 33, "0x" + "g" * 32, ""):
            with pytest.raises(ConfigError, match="seed"):
                Config.from_dict(_minimal(controls=_controls({"seed": bad})))

    def test_markov_requires_model(self):
        with pytest.raises(ConfigError, match="model"):
            Config.from_dict(_minimal(controls=_controls({"type": "prng_markov"})))

    def test_model_rejected_on_uniform(self):
        with pytest.raises(ConfigError, match="model"):
            Config.from_dict(_minimal(controls=_controls({"model": "/models/df0.npz"})))

    def test_control_id_colliding_with_device_rejected(self):
        with pytest.raises(ConfigError, match="duplicate"):
            Config.from_dict(_minimal(controls=_controls({"id": "mock-0"})))


def _profile(**overrides) -> dict:
    entry = {"id": "raw-mock", "transform": "identity", "inputs": ["mock-0"]}
    entry.update(overrides)
    return entry


class TestProfiles:
    """Profile transforms (`profiles:` section) + the period-4 guard."""

    def test_identity_profile_accepted(self):
        config = Config.from_dict(_minimal(profiles=[_profile()]))
        assert config.profiles[0].transform == "identity"
        assert config.profiles[0].inputs == ["mock-0"]

    def test_xnor_over_device_and_control_accepted(self):
        config = Config.from_dict(
            _minimal(
                controls=_controls(),
                profiles=[
                    _profile(
                        id="qp-match", transform="xnor", inputs=["mock-0", "prng-uniform-0"]
                    )
                ],
            )
        )
        assert config.profiles[0].inputs == ["mock-0", "prng-uniform-0"]

    def test_parity_profile_accepted(self):
        config = Config.from_dict(
            _minimal(
                profiles=[
                    _profile(
                        id="parity4",
                        transform="parity",
                        params={"taps": [0, 9, 19, 30], "stride": 4, "allow_period4": True},
                    )
                ]
            )
        )
        assert config.profiles[0].taps == (0, 9, 19, 30)
        assert config.profiles[0].stride == 4
        assert config.profiles[0].allow_period4 is True

    def test_unknown_transform_rejected(self):
        with pytest.raises(ConfigError, match="transform"):
            Config.from_dict(_minimal(profiles=[_profile(transform="sha256")]))

    def test_arity_mismatch_rejected(self):
        with pytest.raises(ConfigError, match="exactly 2"):
            Config.from_dict(_minimal(profiles=[_profile(transform="xnor")]))
        with pytest.raises(ConfigError, match="exactly 1"):
            Config.from_dict(_minimal(profiles=[_profile(inputs=["mock-0", "mock-0"])]))

    def test_unknown_input_rejected(self):
        with pytest.raises(ConfigError, match="not a configured device or control"):
            Config.from_dict(_minimal(profiles=[_profile(inputs=["ghost-0"])]))

    def test_profile_referencing_profile_rejected(self):
        # No nesting (v1): a profile input must be a device or control.
        with pytest.raises(ConfigError, match="not a configured device or control"):
            Config.from_dict(
                _minimal(profiles=[_profile(), _profile(id="nested", inputs=["raw-mock"])])
            )

    def test_profile_id_colliding_with_device_rejected(self):
        with pytest.raises(ConfigError, match="duplicate"):
            Config.from_dict(_minimal(profiles=[_profile(id="mock-0")]))

    def test_params_rejected_on_non_parity(self):
        with pytest.raises(ConfigError, match="params"):
            Config.from_dict(_minimal(profiles=[_profile(params={"taps": [0, 1], "stride": 1})]))

    def test_parity_requires_params(self):
        with pytest.raises(ConfigError, match="params"):
            Config.from_dict(_minimal(profiles=[_profile(transform="parity")]))

    def test_parity_taps_must_be_strictly_increasing_non_negative(self):
        for bad_taps in ([], [3, 1], [1, 1], [-1, 2], [0, "one"], "nope"):
            with pytest.raises(ConfigError, match="taps"):
                Config.from_dict(
                    _minimal(
                        profiles=[
                            _profile(
                                transform="parity", params={"taps": bad_taps, "stride": 1}
                            )
                        ]
                    )
                )

    def test_parity_stride_must_be_positive_int(self):
        for bad_stride in (0, -4, 1.5, "four"):
            with pytest.raises(ConfigError, match="stride"):
                Config.from_dict(
                    _minimal(
                        profiles=[
                            _profile(
                                transform="parity", params={"taps": [0, 1], "stride": bad_stride}
                            )
                        ]
                    )
                )

    def test_period4_tap_distance_rejected(self):
        with pytest.raises(ConfigError, match="multiple of 4"):
            Config.from_dict(
                _minimal(
                    profiles=[_profile(transform="parity", params={"taps": [0, 4], "stride": 1})]
                )
            )

    def test_period4_stride_rejected(self):
        with pytest.raises(ConfigError, match="multiple of 4"):
            Config.from_dict(
                _minimal(
                    profiles=[_profile(transform="parity", params={"taps": [0, 1], "stride": 8})]
                )
            )

    def test_period4_accepted_with_escape_hatch(self):
        config = Config.from_dict(
            _minimal(
                profiles=[
                    _profile(
                        transform="parity",
                        params={"taps": [0, 4], "stride": 8, "allow_period4": True},
                    )
                ]
            )
        )
        assert config.profiles[0].taps == (0, 4)


class TestProfilesDefaults:
    def test_defaults(self):
        config = Config.from_dict(_minimal())
        assert config.profiles_defaults.chunk_bytes == 4096
        assert config.profiles_defaults.max_skew_ns == 50_000_000

    def test_overrides(self):
        config = Config.from_dict(
            _minimal(profiles_defaults={"chunk_bytes": 8192, "max_skew_ns": 1_000_000})
        )
        assert config.profiles_defaults.chunk_bytes == 8192
        assert config.profiles_defaults.max_skew_ns == 1_000_000

    def test_unknown_key_rejected(self):
        with pytest.raises(ConfigError, match="unknown key"):
            Config.from_dict(_minimal(profiles_defaults={"chunk_size": 8192}))

    def test_bad_values_rejected(self):
        with pytest.raises(ConfigError, match="chunk_bytes"):
            Config.from_dict(_minimal(profiles_defaults={"chunk_bytes": 0}))
        with pytest.raises(ConfigError, match="max_skew_ns"):
            Config.from_dict(_minimal(profiles_defaults={"max_skew_ns": -1}))


class TestProvenance:
    def test_defaults(self):
        config = Config.from_dict(_minimal())
        assert config.provenance.path == "./provenance.jsonl"
        assert config.provenance.strict is False
        assert config.provenance.max_bytes == 256 * 1024 * 1024
        assert config.provenance.keep_files == 3

    def test_overrides(self):
        config = Config.from_dict(
            _minimal(
                provenance={
                    "path": "/var/log/qbert0g/prov.jsonl",
                    "strict": True,
                    "max_bytes": 0,
                    "keep_files": 0,
                }
            )
        )
        assert config.provenance.path == "/var/log/qbert0g/prov.jsonl"
        assert config.provenance.strict is True
        assert config.provenance.max_bytes == 0
        assert config.provenance.keep_files == 0

    @pytest.mark.parametrize("key", ["max_bytes", "keep_files"])
    def test_negative_retention_rejected(self, key):
        with pytest.raises(ConfigError, match=key):
            Config.from_dict(_minimal(provenance={key: -1}))

    def test_unknown_key_rejected(self):
        with pytest.raises(ConfigError, match="unknown key"):
            Config.from_dict(_minimal(provenance={"file": "x.jsonl"}))

    def test_empty_path_rejected(self):
        with pytest.raises(ConfigError, match="path"):
            Config.from_dict(_minimal(provenance={"path": ""}))


class TestExampleConfig:
    def test_shipped_example_parses(self):
        from pathlib import Path

        import yaml

        example = Path(__file__).parent.parent / "config.yaml.example"
        config = Config.from_dict(yaml.safe_load(example.read_text(encoding="utf-8")))
        assert config.post_processing_mode == "raw"
        assert config.devices[0].type == "firefly"
        # The §6/§7 blocks ship in the example and must validate.
        assert config.controls[0].type == "prng_uniform"
        assert config.profiles[0].transform == "identity"
        assert config.profiles_defaults.chunk_bytes == 4096


class TestSharedQrServerConfig:
    """The box-level shared entropy deployment (deployments/qr-server/).

    One daemon owns both Dragonfly cards; dragonfly-0 is the SOLE draw
    card and dragonfly-1 is the coherence reference ONLY. These guards
    pin that topology at the config layer (FR-1/FR-3/FR-4/FR-17/FR-19)
    so a drift toward drawing dragonfly-1 is a load-time failure, not a
    silent behaviour change. Kept byte-identical to the qr-sampler
    qr-server profile copy.
    """

    @staticmethod
    def _raw() -> dict:
        from pathlib import Path

        import yaml

        artifact = (
            Path(__file__).parent.parent
            / "deployments"
            / "qr-server"
            / "qbert0g.config.yaml.example"
        )
        return yaml.safe_load(artifact.read_text(encoding="utf-8"))

    def test_shared_config_parses(self):
        config = Config.from_dict(self._raw())
        assert config.server.unix_socket == "/run/qbert0g/qbert0g.sock"
        assert config.post_processing_mode == "raw"
        # Draw-serving keys account the whole integration block: the
        # per-request cap must clear integration.block_bytes or draws are
        # refused. 100 KiB per draw since the 2026-07 throughput tranche
        # (serialized device reads made 1 MiB blocks the engine's ceiling);
        # the cap keeps 2 MiB of headroom for legacy-sized explicit requests.
        assert config.limits.max_bytes_per_request >= config.integration.block_bytes
        assert config.limits.max_bytes_per_request == 2_097_152
        assert config.integration.block_bytes == 102_400

    def test_both_cards_serve_draws_as_one_pool(self):
        """R23/R27: both cards are drawable, one card per reply."""
        config = Config.from_dict(self._raw())
        device_ids = {d.id for d in config.devices}
        assert {"dragonfly-0", "dragonfly-1"} <= device_ids
        assert config.integration.sources == ["dragonfly-0", "dragonfly-1"]
        assert all(d.fingerprint for d in config.devices)  # both have their own
        (pool,) = config.pools
        assert (pool.id, pool.devices) == ("dragonfly", ["dragonfly-0", "dragonfly-1"])
        assert (pool.active_window_s, pool.affinity_ttl_s) == (5.0, 21600.0)
        assert config.profiles == []
        # The only controls are the seeded PRNG study sources — none fronts
        # a live card (prng_resample replays a frozen dragonfly-0 pool).
        assert [(c.id, c.type) for c in config.controls] == [
            ("prng_uniform", "prng_uniform"),
            ("prng_markov", "prng_markov"),
            ("prng_resample", "prng_resample"),
        ]

    def test_conditioning_is_request_selected_with_aes_defaults(self):
        """Raw stays the device mode; AES-128 is a per-request choice."""
        config = Config.from_dict(self._raw())
        assert config.post_processing_mode == "raw"
        cond = config.conditioning
        assert cond.allow_request is True
        assert cond.modes == ("aes128",)
        assert (cond.default_key, cond.default_discard_bits) == ("0" * 32, 80)
        assert cond.keys == "any"
        # A 10,000-byte conditioned request must fit the per-request raw cap
        # (6 bytes kept per 16-byte block at the default).
        assert config.limits.max_bytes_per_request >= -(-10_000 // 6) * 16

    def test_prng_study_controls_are_seeded_and_markov_has_model(self):
        """The qr-llm-research PRNG-vs-QRNG lanes (spec §3.3, FR-9).

        Both controls carry an explicit 128-bit seed (offline regenerable
        from the keying facts of the record); only prng_markov carries an
        npz model path (fit via scripts/fit_markov.py — an operator
        prerequisite at daemon start, not at config parse).
        """
        config = Config.from_dict(self._raw())
        by_id = {c.id: c for c in config.controls}
        assert set(by_id) == {"prng_uniform", "prng_markov", "prng_resample"}
        for control in by_id.values():
            assert control.seed.startswith("0x") and len(control.seed) == 34
            assert control.seed_int > 0
        assert by_id["prng_markov"].model.endswith(".npz")
        assert by_id["prng_uniform"].model == ""
        # prng_resample replays a frozen recorded pool (scripts/record_pool.py
        # — likewise an operator prerequisite at daemon start).
        assert by_id["prng_resample"].pool.endswith(".bin")
        assert by_id["prng_resample"].model == ""

    def test_coherence_monitor_reads_both_cards(self):
        config = Config.from_dict(self._raw())
        assert config.coherence.enabled is True
        assert set(config.coherence.pair) == {"dragonfly-0", "dragonfly-1"}

    def test_pooling_and_pregeneration_are_refused(self):
        # The shared config ships them false; flipping either is a load error.
        assert Config.from_dict(self._raw()).freshness.allow_pooling is False
        for guard in ("allow_pooling", "allow_pregeneration"):
            raw = self._raw()
            raw.setdefault("freshness", {})[guard] = True
            with pytest.raises(ConfigError, match="pooling"):
                Config.from_dict(raw)


class TestReference:
    """The ``reference:`` section (spec 5.4)."""

    @staticmethod
    def _cfg(**reference):
        return Config.from_dict(
            _minimal(
                devices=[
                    {"id": "mock-0", "type": "mock", "fingerprint": "fp0.json"},
                    {"id": "mock-1", "type": "mock"},
                ],
                controls=[
                    {
                        "id": "prng-a",
                        "type": "prng_uniform",
                        "seed": "0x" + "1" * 32,
                        "fingerprint": "fpa.json",
                    }
                ],
                reference=reference,
            )
        )

    def test_defaults(self):
        config = Config.from_dict(_minimal())
        assert config.reference.window_draws == 4096
        assert config.reference.window_max_age_s == 3600.0
        assert config.reference.sources == []

    def test_device_and_control_sources(self):
        config = self._cfg(window_draws=128, window_max_age_s=60, sources=["mock-0", "prng-a"])
        assert config.reference.window_draws == 128
        assert config.reference.window_max_age_s == 60.0
        assert config.reference.sources == ["mock-0", "prng-a"]

    def test_source_without_fingerprint_refused(self):
        with pytest.raises(ConfigError, match="mock-1.*no `fingerprint:`"):
            self._cfg(sources=["mock-1"])

    def test_unknown_source_refused(self):
        with pytest.raises(ConfigError, match="not a configured device or control"):
            self._cfg(sources=["nope"])

    def test_duplicate_source_refused(self):
        with pytest.raises(ConfigError, match="duplicate"):
            self._cfg(sources=["mock-0", "mock-0"])

    @pytest.mark.parametrize("value", [0, -1, 1.5, True, "4096"])
    def test_bad_window_draws_refused(self, value):
        with pytest.raises(ConfigError, match="window_draws"):
            self._cfg(window_draws=value)

    @pytest.mark.parametrize("value", [0, -5, True, "1h"])
    def test_bad_max_age_refused(self, value):
        with pytest.raises(ConfigError, match="window_max_age_s"):
            self._cfg(window_max_age_s=value)

    def test_per_request_window_is_not_a_setting(self):
        with pytest.raises(ConfigError, match="unknown"):
            self._cfg(allow_request_window=True)


class TestDatabase:
    def test_defaults(self):
        config = Config.from_dict(_minimal())
        assert config.database_path == "./qbert0g.db"
        assert config.database_sync_interval == 2.0

    def test_overrides(self):
        config = Config.from_dict(
            _minimal(database={"path": "/var/lib/qbert0g/k.db", "sync_interval": 0.5})
        )
        assert config.database_path == "/var/lib/qbert0g/k.db"
        assert config.database_sync_interval == 0.5

    @pytest.mark.parametrize("value", [0, -1, 60.5, 3600])
    def test_sync_interval_out_of_range_rejected(self, value):
        with pytest.raises(ConfigError, match="sync_interval"):
            Config.from_dict(_minimal(database={"sync_interval": value}))

    def test_unknown_key_rejected(self):
        with pytest.raises(ConfigError, match="unknown key"):
            Config.from_dict(_minimal(database={"synchronous": "normal"}))
