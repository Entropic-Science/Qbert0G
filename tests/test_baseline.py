"""The raw instrument's references: baseline.py and the reads that feed it.

Acceptance 9 (spec 5.3, 5.4) on a synthetic stream with a known offset
and a known slow drift, with ``u`` computed as the engine does,
``Phi((M - ref_mean) / ref_se)``: skewed under the ideal byte, uniform
under the frozen reference until the drift sets in, uniform under the
sliding reference throughout.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import SEED_A, make_config, write_fingerprint_v2

from qbert0g.baseline import BaselineTracker
from qbert0g.devices import DeviceManager, MockDevice
from qbert0g.fingerprint import load_fingerprint
from qbert0g.sources import SourceRouter

#: The engine's ideal byte (qr-sampler zscore_mean): the mean and the standard
#: deviation of one uniform byte.
IDEAL_MEAN = 127.5
IDEAL_STD = math.sqrt((256**2 - 1) / 12)


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _ks(u: list[float]) -> float:
    """Kolmogorov-Smirnov distance of *u* from the uniform distribution."""
    x = np.sort(np.asarray(u))
    n = len(x)
    upper = np.arange(1, n + 1) / n - x
    lower = x - np.arange(0, n) / n
    return float(max(upper.max(), lower.max()))


def _tracker(tmp_path: Path, *, w: int, max_age: float = 1e9, **fp) -> BaselineTracker:
    fingerprint = load_fingerprint(write_fingerprint_v2(tmp_path, "card", **fp))
    return BaselineTracker({"card": fingerprint}, window_draws=w, window_max_age_s=max_age)


def _draw(value: int, n: int) -> bytes:
    return bytes([value]) * n


class TestAcceptance9:
    """A card with a known offset, then a known slow drift."""

    N = 4800  # the standard draw
    W = 50
    PHASE = 1500  # draws before the drift sets in, then draws of drift

    def _stream(self) -> list[bytes]:
        rng = np.random.default_rng(3)
        draws = []
        for i in range(2 * self.PHASE):
            # Bytes 0..254: mean 127.0, half a byte below the ideal 127.5.
            data = rng.integers(0, 255, size=self.N, dtype=np.uint8)
            if i >= self.PHASE:
                # The drift: the mean rises by up to one byte, slowly.
                p = (i - self.PHASE) / self.PHASE
                data = data + (rng.random(self.N) < p).astype(np.uint8)
            draws.append(data.tobytes())
        return draws

    def test_ideal_skewed_frozen_until_drift_sliding_uniform(self, tmp_path):
        tracker = _tracker(
            tmp_path,
            w=self.W,
            byte_mean=127.0,
            byte_std=math.sqrt((255**2 - 1) / 12),
        )
        ideal_se = IDEAL_STD / math.sqrt(self.N)
        u_ideal, u_frozen, u_sliding = [], [], []
        for i, data in enumerate(self._stream()):
            obs = tracker.observe("card", data, now=float(i))
            u_ideal.append(_phi((obs.stat - IDEAL_MEAN) / ideal_se))
            _, mean, se = obs.reference("frozen")
            u_frozen.append(_phi((obs.stat - mean) / se))
            applied, mean, se = obs.reference("sliding")
            if applied == "sliding":
                u_sliding.append(_phi((obs.stat - mean) / se))
            else:
                assert i < self.W  # cold start only

        before, after = slice(0, self.PHASE), slice(self.PHASE, None)
        # DKW at 99% for 1500 draws is 0.042.
        assert _ks(u_ideal[before]) > 0.12  # the card's offset skews u
        assert _ks(u_frozen[before]) < 0.05  # frozen knows the offset
        assert _ks(u_frozen[after]) > 0.10  # ... and reads the drift as a push
        assert _ks(u_sliding) < 0.05  # sliding follows the drift
        assert len(u_sliding) == 2 * self.PHASE - self.W


class TestCausality:
    def test_current_draw_never_enters_its_own_reference(self, tmp_path):
        tracker = _tracker(tmp_path, w=10)
        first = tracker.observe("card", _draw(100, 64), now=0.0)
        assert first.window_fill == 0
        assert first.window_mean is None and first.z_sliding is None
        assert not first.has_sliding

        second = tracker.observe("card", _draw(200, 64), now=1.0)
        assert second.window_fill == 1
        assert second.window_mean == 100.0  # the first draw only, not 200
        assert second.stat == 200.0

        third = tracker.observe("card", _draw(50, 64), now=2.0)
        assert third.window_mean == 150.0  # 100 and 200, not 50

    def test_frozen_z(self, tmp_path):
        tracker = _tracker(tmp_path, w=10)
        obs = tracker.observe("card", _draw(130, 400), now=0.0)
        sd = 73.90027063549903 / math.sqrt(400)
        assert obs.sd == pytest.approx(sd)
        assert obs.z_frozen == pytest.approx((130 - 127.5) / sd)
        assert obs.reference("frozen") == ("frozen", 127.5, pytest.approx(sd))


class TestColdStart:
    def test_sliding_asked_frozen_applied_until_window_full(self, tmp_path):
        tracker = _tracker(tmp_path, w=3)
        applied = []
        for i, value in enumerate([120, 125, 130, 135, 140]):
            obs = tracker.observe("card", _draw(value, 100), now=float(i))
            applied.append(obs.reference("sliding")[0])
            assert obs.window_fill == min(i, 3)
            if obs.window_fill:
                # z_sliding comes from the partial window too.
                assert obs.z_sliding is not None
        assert applied == ["frozen", "frozen", "frozen", "sliding", "sliding"]

    def test_partial_window_reports_sliding_from_what_it_has(self, tmp_path):
        tracker = _tracker(tmp_path, w=100)
        tracker.observe("card", _draw(120, 100), now=0.0)
        obs = tracker.observe("card", _draw(130, 100), now=1.0)
        assert obs.reference("sliding")[0] == "frozen"
        assert obs.window_fill == 1 < obs.window_draws
        se = obs.sd * math.sqrt(1 + 100 / 100)
        assert obs.z_sliding == pytest.approx((130 - 120) / se)


class TestWindowBounds:
    def test_window_draws_bound(self, tmp_path):
        tracker = _tracker(tmp_path, w=3)
        for i, value in enumerate([10, 20, 30, 40, 50]):
            tracker.observe("card", _draw(value, 10), now=float(i))
        obs = tracker.observe("card", _draw(60, 10), now=5.0)
        assert obs.window_fill == 3
        assert obs.window_bytes == 30
        assert obs.window_mean == 40.0  # 30, 40, 50: the last three

    def test_max_age_bound(self, tmp_path):
        tracker = _tracker(tmp_path, w=100, max_age=10.0)
        tracker.observe("card", _draw(10, 10), now=0.0)
        tracker.observe("card", _draw(20, 10), now=5.0)
        tracker.observe("card", _draw(30, 10), now=12.0)
        obs = tracker.observe("card", _draw(40, 10), now=15.5)
        # At 15.5 the read of 0.0 and the read of 5.0 are older than 10 s.
        assert obs.window_fill == 1
        assert obs.window_mean == 30.0

    def test_everything_aged_out_empties_the_window(self, tmp_path):
        tracker = _tracker(tmp_path, w=100, max_age=1.0)
        tracker.observe("card", _draw(10, 10), now=0.0)
        obs = tracker.observe("card", _draw(20, 10), now=100.0)
        assert obs.window_fill == 0 and obs.window_bytes == 0
        assert obs.z_sliding is None


class TestSlidingFormula:
    def test_se_sliding_with_reads_of_different_sizes(self, tmp_path):
        tracker = _tracker(tmp_path, w=10)
        tracker.observe("card", _draw(120, 1000), now=0.0)
        tracker.observe("card", _draw(130, 3000), now=1.0)
        obs = tracker.observe("card", _draw(128, 4800), now=2.0)
        n_w = 4000
        mu_w = (120 * 1000 + 130 * 3000) / n_w  # weighted by bytes: 127.5
        sd = 73.90027063549903 / math.sqrt(4800)
        se = sd * math.sqrt(1 + 4800 / n_w)
        assert obs.window_bytes == n_w
        assert obs.window_mean == pytest.approx(mu_w)
        assert obs.se_sliding == pytest.approx(se)
        assert obs.z_sliding == pytest.approx((128 - mu_w) / se)

    def test_measured_draw_sd_wins_over_the_model(self, tmp_path):
        tracker = _tracker(tmp_path, w=10, draw_sd={"4800": {"sd": 1.25, "blocks": 900}})
        assert tracker.observe("card", _draw(128, 4800), now=0.0).sd == 1.25
        model = tracker.observe("card", _draw(128, 12800), now=1.0).sd
        assert model == pytest.approx(73.90027063549903 / math.sqrt(12800))

    def test_byte_neff_factor_widens_the_model_scale(self, tmp_path):
        acf = {str(lag): 0.0 for lag in range(1, 17)}
        acf["1"] = 0.05
        tracker = _tracker(tmp_path, w=10, byte_acf=acf, byte_neff_factor=1 / 1.1)
        sd = tracker.observe("card", _draw(128, 1000), now=0.0).sd
        assert sd == pytest.approx(73.90027063549903 / math.sqrt(1000 / 1.1))

    def test_record_shape(self, tmp_path):
        tracker = _tracker(tmp_path, w=10)
        tracker.observe("card", _draw(120, 100), now=0.0)
        record = tracker.observe("card", _draw(130, 100), now=1.0).record()
        assert set(record) == {
            "stat", "n", "sd", "z_frozen", "z_sliding", "window_fill",
            "window_bytes", "window_mean", "fingerprint_sha256",
        }  # fmt: skip
        assert record["window_mean"] == 120.0 and record["n"] == 100


class TestTrackerConstruction:
    def test_untracked_source_refused(self, tmp_path):
        tracker = _tracker(tmp_path, w=10)
        assert not tracker.tracks("other")
        with pytest.raises(KeyError):
            tracker.observe("other", b"\x00", now=0.0)

    def test_version_1_fingerprint_refused(self, tmp_path):
        path = tmp_path / "v1.json"
        data = json.loads(Path(write_fingerprint_v2(tmp_path, "card")).read_text("utf-8"))
        for key in ("schema", "byte_acf", "byte_neff_factor", "draw_sd",
                    "block_min_entropy_bits", "device_mode"):  # fmt: skip
            del data[key]
        path.write_text(json.dumps(data), encoding="utf-8")
        fingerprint = load_fingerprint(str(path))
        with pytest.raises(ValueError, match="version 2"):
            BaselineTracker({"card": fingerprint}, window_draws=10, window_max_age_s=60)


# ── the reads that feed the window (no read is ever made for it) ──────────


class _CountingMock(MockDevice):
    """The mock driver, counting every measurement it makes."""

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    def start_one_shot(self, num_bytes: int) -> bytes:
        self.reads += 1
        return super().start_one_shot(num_bytes)

    def read_continuous(self, num_bytes: int) -> bytes:
        self.reads += 1
        return super().read_continuous(num_bytes)


async def _router(tmp_path: Path, **config):
    data = {
        "devices": [
            {"id": d, "type": "mock", "fingerprint": write_fingerprint_v2(tmp_path, d)}
            for d in ("mock-0", "mock-1")
        ],
        "reference": {"window_draws": 64, "sources": ["mock-0", "mock-1"]},
    }
    data.update(config)
    cfg = make_config(tmp_path, **data)
    devices = DeviceManager(cfg)
    await devices.initialize()
    for state in devices.devices.values():
        state.driver = _CountingMock()
    fps = {
        sid: load_fingerprint(
            next(d.fingerprint for d in [*cfg.devices, *cfg.controls] if d.id == sid)
        )
        for sid in cfg.reference.sources
    }
    tracker = BaselineTracker.from_config(cfg.reference, fps)
    return devices, SourceRouter(cfg, devices, baseline=tracker), tracker


class TestFeeds:
    async def test_no_read_is_made_for_the_baseline(self, tmp_path):
        devices, router, tracker = await _router(tmp_path)
        try:
            for _ in range(5):
                read = await router.read("mock-0", 4800)
                assert read.observation is not None
            assert devices.devices["mock-0"].driver.reads == 5
            assert devices.devices["mock-1"].driver.reads == 0
            assert tracker.fill("mock-0") == 5
            assert tracker.fill("mock-1") == 0
        finally:
            await devices.shutdown()

    async def test_coherence_reads_feed_both_windows(self, tmp_path):
        devices, router, tracker = await _router(tmp_path)
        try:
            raw, read = await router.coherence_pair_read(["mock-0", "mock-1"], 2048)
            assert [len(side) for side in raw] == [2048, 2048]
            assert tracker.fill("mock-0") == 1 and tracker.fill("mock-1") == 1
            # One observation per side, of the whole side, in its input fact.
            for fact, side in zip(read.inputs, raw, strict=True):
                assert fact["baseline"]["n"] == 2048
                assert fact["baseline"]["stat"] == pytest.approx(sum(side) / len(side))
            assert read.observation is None
        finally:
            await devices.shutdown()

    async def test_profile_input_reads_are_observed(self, tmp_path):
        devices, router, tracker = await _router(
            tmp_path,
            profiles=[{"id": "raw-mock", "transform": "identity", "inputs": ["mock-0"]}],
        )
        try:
            read = await router.read("raw-mock", 1000)
            assert tracker.fill("mock-0") == 1
            assert read.inputs[0]["baseline"]["n"] == 1000
            assert read.observation is None  # a profile is not itself tracked
        finally:
            await devices.shutdown()

    async def test_untracked_device_is_not_observed(self, tmp_path):
        devices, router, tracker = await _router(
            tmp_path, reference={"window_draws": 64, "sources": ["mock-1"]}
        )
        try:
            read = await router.read("mock-0", 100)
            assert read.observation is None
            assert not router.tracks("mock-0") and router.tracks("mock-1")
        finally:
            await devices.shutdown()

    async def test_a_control_has_a_window_over_its_own_draws(self, tmp_path):
        devices, router, tracker = await _router(
            tmp_path,
            controls=[
                {
                    "id": "prng-a",
                    "type": "prng_uniform",
                    "seed": SEED_A,
                    "fingerprint": write_fingerprint_v2(tmp_path, "prng-a"),
                }
            ],
            reference={"window_draws": 64, "sources": ["mock-0", "prng-a"]},
        )
        try:
            first = await router.read("prng-a", 4800)
            second = await router.read("prng-a", 4800)
            assert first.observation.window_fill == 0
            assert second.observation.window_fill == 1
            assert second.observation.window_mean == pytest.approx(
                sum(first.data) / len(first.data)
            )
            assert tracker.fill("mock-0") == 0
        finally:
            await devices.shutdown()
