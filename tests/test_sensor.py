"""Analytic verification of the DVS model."""
import numpy as np
import pytest

from evscene.sensor import DVSSensor, SensorConfig, make_config
from evscene.events import SRC_SHOT, SRC_HOT


def one_pixel(**kw):
    kw.setdefault("theta_sigma", 0.0); kw.setdefault("refractory", 0.0)
    kw.setdefault("shot_rate", 0.0); kw.setdefault("leak_rate", 0.0); kw.setdefault("eps", 0.0)
    return DVSSensor(SensorConfig(width=1, height=1, **kw))


def test_step_count_and_interpolated_times():
    s = one_pixel(theta_on=0.2, theta_off=0.2)
    s.reset(np.array([1.0]), 0.0)
    e = s.step(np.array([np.exp(0.65)]), 1e-3)          # +0.65 log units in 1 ms
    assert len(e) == 3 and np.all(e["p"] == 1)
    expected = [round(1e3 * 0.2 * k / 0.65) for k in (1, 2, 3)]  # microseconds
    assert list(e["t"]) == expected
    e2 = s.step(np.array([1.0]), 2e-3)                   # back down by 0.6 → 3 OFF
    assert len(e2) == 3 and np.all(e2["p"] == 0)


@pytest.mark.parametrize("base", [2.0, 50.0, 333.0, 5000.0])
def test_contrast_invariance_and_symmetry(base):
    counts = []
    for b in (base, base * 10):
        s = one_pixel(theta_on=0.2, theta_off=0.2)
        s.reset(np.array([b]), 0.0)
        on = s.step(np.array([2 * b]), 0.01)
        off = s.step(np.array([b]), 0.02)
        counts.append((len(on), len(off)))
    assert counts[0] == counts[1] == (3, 3)


def test_gradual_change_symmetry_regression():
    s = one_pixel(theta_on=0.2, theta_off=0.2, eps=1.0)
    s.reset(np.array([50.0]), 0.0)
    ev = []
    for k in range(1, 401):
        u = k
        r = 0 if u < 120 else (u - 120) / 10 if u < 130 else 1 if u < 280 else 1 - (u - 280) / 10 if u < 290 else 0
        ev.append(s.step(np.array([50.0 * (1 + r)]), k / 400))
    e = np.concatenate(ev)
    assert (e["p"] == 1).sum() == (e["p"] == 0).sum() == 3


def test_linear_log_ramp_constant_interval():
    slope, th = 5.0, 0.25
    s = one_pixel(theta_on=th, theta_off=th)
    s.reset(np.array([1.0]), 0.0)
    ev = np.concatenate([s.step(np.array([np.exp(slope * k / 30)]), k / 30) for k in range(1, 31)])
    assert len(ev) == int(slope / th + 1e-9)
    d = np.diff(ev["t"]) / 1e6
    assert np.allclose(d, th / slope, atol=2e-6)


def test_refractory_minimum_interval():
    s = one_pixel(theta_on=0.05, theta_off=0.05, refractory=2e-3)
    s.reset(np.array([1.0]), 0.0)
    ev = np.concatenate([s.step(np.array([np.exp(0.1 * k)]), k * 1e-3) for k in range(1, 101)])
    assert len(ev) > 10
    assert np.all(np.diff(ev["t"]) >= 2000 - 1)


def test_mismatch_statistics():
    s = DVSSensor(SensorConfig(width=200, height=200, theta_on=0.3, theta_sigma=0.04))
    assert abs(s.th_on.mean() - 0.3) < 0.002
    assert abs(s.th_on.std() - 0.04) < 0.002


def test_shot_noise_rate_and_labels():
    c = SensorConfig(width=100, height=100, shot_rate=2.0, leak_rate=0.0, theta_sigma=0.0)
    s = DVSSensor(c); img = np.full((100, 100), 50.0)
    s.reset(img, 0.0)
    e = np.concatenate([s.step(img, k / 100) for k in range(1, 101)])
    assert abs(len(e) - 2 * 100 * 100) < 0.03 * 2 * 100 * 100
    assert np.all(e["src"] == SRC_SHOT) and np.all(e["inst"] == -1)


def test_hot_pixels_fire_at_their_rate():
    c = SensorConfig(width=50, height=50, shot_rate=0, leak_rate=0, hot_pixels=5, hot_rate=300.0)
    s = DVSSensor(c); img = np.full((50, 50), 50.0); s.reset(img, 0.0)
    e = np.concatenate([s.step(img, k / 100) for k in range(1, 101)])
    assert np.all(e["src"] == SRC_HOT)
    assert len(np.unique(e["y"].astype(int) * 50 + e["x"])) == 5
    assert abs(len(e) - 5 * 300) < 0.1 * 5 * 300


def test_lowpass_delays_response_in_the_dark():
    def first_event_time(level):
        s = one_pixel(theta_on=0.2, theta_off=0.2, cutoff_hz=1000.0, i_ref=100.0, eps=0.0)
        s.reset(np.array([level]), 0.0)
        for k in range(1, 2001):
            e = s.step(np.array([2 * level]), k * 1e-5)
            if len(e):
                return e["t"][0]
        return None
    bright, dark = first_event_time(100.0), first_event_time(1.0)
    assert bright is not None and dark is not None and dark > 5 * bright


def test_events_sorted_and_reproducible():
    def run():
        c = make_config("evk4", width=32, height=24, seed=7)
        s = DVSSensor(c); out = []
        for k in range(61):
            img = 50 + 40 * np.sin(np.arange(32 * 24).reshape(24, 32) * 0.3 + k * 0.2)
            out.append(s.step(img, k / 60))
        return np.concatenate(out)
    a, b = run(), run()
    assert np.all(np.diff(a["t"]) >= 0)
    assert np.array_equal(a, b)
