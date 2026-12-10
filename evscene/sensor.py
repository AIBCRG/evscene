"""Vectorised dynamic-vision-sensor (DVS) pixel model.

The model follows the frame-driven approach used by ESIM and v2e:

* each pixel works on log intensity ``L = ln(I + eps)``;
* an optional first-order photoreceptor low-pass filter whose cut-off frequency
  grows with intensity (pixels are slower in the dark);
* between two consecutive frames ``L`` is interpolated linearly, and an event is
  emitted at every crossing of ``L_ref ± theta``; the reference moves by ``theta``
  per crossing;
* per-pixel threshold mismatch (Gaussian), a refractory period, leak (slow drift of
  the reference that produces sparse ON events), Poisson shot noise and hot pixels.

Everything is vectorised with NumPy; there is no per-pixel Python loop.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
import numpy as np

from .events import EVENT_DTYPE, SRC_SIGNAL, SRC_SHOT, SRC_HOT

_TOL = 1e-4  # tolerance in units of theta, absorbs float32 rounding at threshold multiples


@dataclass
class SensorConfig:
    """Parameters of the DVS model. Times in seconds, rates in Hz per pixel."""
    width: int = 320
    height: int = 240
    theta_on: float = 0.2          # ON contrast threshold (log units)
    theta_off: float = 0.2         # OFF contrast threshold (log units)
    theta_sigma: float = 0.03      # std. dev. of per-pixel threshold mismatch
    refractory: float = 1e-4       # refractory period (s)
    shot_rate: float = 0.1         # shot-noise events per pixel per second
    leak_rate: float = 0.1         # leak events per pixel per second
    hot_pixels: int = 0            # number of hot pixels
    hot_rate: float = 200.0        # event rate of each hot pixel (Hz)
    cutoff_hz: float | None = None # photoreceptor cut-off at intensity i_ref (None = off)
    i_ref: float = 100.0           # intensity at which cutoff_hz applies
    min_cutoff_ratio: float = 0.01 # lower bound on cut-off as a fraction of cutoff_hz
    eps: float = 1.0               # log floor added to linear intensity
    max_per_step: int = 60         # cap on events per pixel per step
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, dict] = {
    # Rough, uncalibrated starting points. Use evscene.calibrate (later release) to fit a real camera.
    "ideal": dict(theta_sigma=0.0, refractory=0.0, shot_rate=0.0, leak_rate=0.0, hot_pixels=0, cutoff_hz=None),
    "evk4": dict(theta_on=0.22, theta_off=0.22, theta_sigma=0.03, refractory=1e-4, shot_rate=0.1, leak_rate=0.1, cutoff_hz=2000.0),
    "davis346": dict(theta_on=0.3, theta_off=0.3, theta_sigma=0.05, refractory=1e-3, shot_rate=0.5, leak_rate=0.2, cutoff_hz=500.0),
    "low_light": dict(theta_on=0.3, theta_off=0.3, theta_sigma=0.06, refractory=5e-4, shot_rate=3.0, leak_rate=1.0, cutoff_hz=200.0),
}


def make_config(preset: str = "evk4", **overrides) -> SensorConfig:
    """Build a :class:`SensorConfig` from a preset name plus overrides."""
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    kw = dict(PRESETS[preset])
    kw.update(overrides)
    return SensorConfig(**kw)


class DVSSensor:
    """Stateful DVS simulator. Feed it log frames with :meth:`step`."""

    def __init__(self, config: SensorConfig | None = None, **kw):
        self.cfg = config if config is not None else SensorConfig(**kw)
        c = self.cfg
        self.shape = (c.height, c.width)
        self.N = c.width * c.height
        rng = np.random.default_rng(c.seed)
        self.rng = np.random.default_rng(c.seed + 1)
        self.th_on = np.maximum(0.02, c.theta_on + c.theta_sigma * rng.standard_normal(self.N)).astype(np.float64)
        self.th_off = np.maximum(0.02, c.theta_off + c.theta_sigma * rng.standard_normal(self.N)).astype(np.float64)
        self.hot_idx = rng.choice(self.N, size=min(c.hot_pixels, self.N), replace=False) if c.hot_pixels else np.zeros(0, int)
        self.ref = None
        self.prev = None     # filtered log intensity at the previous step
        self.last = None     # time of last event per pixel (s)
        self.t = None

    # ------------------------------------------------------------------ helpers
    def log_intensity(self, intensity: np.ndarray) -> np.ndarray:
        return np.log(np.asarray(intensity, np.float64).reshape(-1) + self.cfg.eps)

    def reset(self, intensity: np.ndarray, t: float = 0.0) -> None:
        """Initialise the reference levels from a first frame of linear intensity."""
        L = self.log_intensity(intensity)
        self.ref = L.copy()
        self.prev = L.copy()
        self.last = np.full(self.N, -1e9)
        self.t = float(t)

    def _lowpass(self, L: np.ndarray, intensity: np.ndarray, dt: float) -> np.ndarray:
        c = self.cfg
        if not c.cutoff_hz:
            return L
        I = np.asarray(intensity, np.float64).reshape(-1)
        fc = c.cutoff_hz * np.clip(I / c.i_ref, c.min_cutoff_ratio, 1.0)
        a = 1.0 - np.exp(-2.0 * np.pi * fc * dt)
        return self.prev + a * (L - self.prev)

    # --------------------------------------------------------------------- step
    def step(self, intensity: np.ndarray, t1: float) -> np.ndarray:
        """Advance to time ``t1`` with a new frame of linear intensity.

        Returns a time-sorted structured array (``EVENT_DTYPE``) with labels
        ``inst = 0``, ``cls = 0`` for signal events and ``-1`` for noise; the caller
        (see :mod:`evscene.simulate`) fills in object labels.
        """
        if self.ref is None:
            self.reset(intensity, t1)
            return np.zeros(0, EVENT_DTYPE)
        c = self.cfg
        t0 = self.t
        dt = t1 - t0
        if dt <= 0:
            return np.zeros(0, EVENT_DTYPE)
        L = self._lowpass(self.log_intensity(intensity), intensity, dt)
        if c.leak_rate:
            self.ref -= c.leak_rate * dt * self.th_on

        d = L - self.ref
        on = d > 0
        th = np.where(on, self.th_on, self.th_off)
        n = np.floor(np.abs(d) / th + _TOL).astype(np.int64)
        np.minimum(n, c.max_per_step, out=n)
        pix = np.nonzero(n > 0)[0]

        parts = []
        if pix.size:
            npx = n[pix]
            sgn = np.where(on[pix], 1.0, -1.0)
            thp = th[pix]
            Lp = self.prev[pix]
            span = L[pix] - Lp
            # times of the crossings j = 1..n for each pixel
            rep = np.repeat(np.arange(pix.size), npx)
            starts = np.cumsum(npx) - npx
            j = np.arange(rep.size) - starts[rep] + 1
            lvl = self.ref[pix][rep] + sgn[rep] * j * thp[rep]
            with np.errstate(divide="ignore", invalid="ignore"):
                frac = np.where(span[rep] != 0, (lvl - Lp[rep]) / span[rep], 1.0)
            frac = np.clip(frac, 0.0, 1.0)
            te = t0 + frac * dt
            keep = np.ones(rep.size, bool)
            if c.refractory > 0:
                last_p = self.last[pix][rep]
                keep = te - last_p >= c.refractory
                # within one step crossings are equally spaced; thin bursts faster than refractory
                with np.errstate(divide="ignore", invalid="ignore"):
                    spacing = np.where(span != 0, thp / np.abs(span) * dt, dt)
                m = np.maximum(1, np.ceil(c.refractory / np.maximum(spacing, 1e-15) - 1e-9)).astype(np.int64)
                kidx = np.nonzero(keep)[0]
                if kidx.size:
                    first_j = np.full(pix.size, np.iinfo(np.int64).max)
                    np.minimum.at(first_j, rep[kidx], j[kidx])
                    keep &= ((j - first_j[rep]) % m[rep]) == 0
            sel = np.nonzero(keep)[0]
            if sel.size:
                e = np.zeros(sel.size, EVENT_DTYPE)
                gp = pix[rep[sel]]
                e["x"] = gp % c.width
                e["y"] = gp // c.width
                e["t"] = np.round(te[sel] * 1e6).astype(np.int64)
                e["p"] = on[gp].astype(np.uint8)
                e["src"] = SRC_SIGNAL
                parts.append(e)
                # last kept event time per pixel
                np.maximum.at(self.last, gp, te[sel])
            self.ref[pix] += sgn * npx * thp

        # shot noise
        if c.shot_rate > 0:
            k = self.rng.poisson(c.shot_rate * self.N * dt)
            if k:
                idx = self.rng.integers(0, self.N, k)
                e = np.zeros(k, EVENT_DTYPE)
                e["x"], e["y"] = idx % c.width, idx // c.width
                e["t"] = np.round((t0 + self.rng.random(k) * dt) * 1e6).astype(np.int64)
                e["p"] = self.rng.integers(0, 2, k).astype(np.uint8)
                e["inst"], e["cls"], e["src"] = -1, -1, SRC_SHOT
                parts.append(e)
        # hot pixels
        if self.hot_idx.size:
            k = self.rng.poisson(c.hot_rate * dt, self.hot_idx.size)
            if k.sum():
                idx = np.repeat(self.hot_idx, k)
                e = np.zeros(idx.size, EVENT_DTYPE)
                e["x"], e["y"] = idx % c.width, idx // c.width
                e["t"] = np.round((t0 + self.rng.random(idx.size) * dt) * 1e6).astype(np.int64)
                e["p"] = (self.rng.random(idx.size) < 0.8).astype(np.uint8)
                e["inst"], e["cls"], e["src"] = -1, -1, SRC_HOT
                parts.append(e)

        self.prev = L
        self.t = t1
        if not parts:
            return np.zeros(0, EVENT_DTYPE)
        out = np.concatenate(parts)
        return out[np.argsort(out["t"], kind="stable")]
