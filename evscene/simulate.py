"""Run a scene through the sensor model and produce labelled events.

Each simulation step renders the scene, feeds the intensity to :class:`DVSSensor`
and labels the new events with the instance and class of the object under the
pixel. If the pixel is background now but was covered at the previous step (the
trailing edge of a moving object), the previous step's label is used. Noise events
keep ``inst = cls = -1``.

At ``label_hz`` the driver also records, per labelled object, a tight bounding
box from the instance map, its pixel area and its true state (position, velocity,
angle, plus object-specific fields), and any scenario-specific extras.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable

import numpy as np
from scipy import ndimage

from .events import EventArray, EVENT_DTYPE, SRC_SIGNAL
from .scene import Scene
from .sensor import DVSSensor, SensorConfig, make_config


@dataclass
class SimResult:
    events: EventArray
    labels: dict
    meta: dict
    frames: np.ndarray | None = None        # uint8 tone-mapped intensity frames at label times
    frame_times_us: np.ndarray | None = None

    def __repr__(self):
        return (f"SimResult({self.events!r}, {len(self.labels['frames'])} label frames, "
                f"classes={self.labels['classes']})")


def tone_range(intensity: np.ndarray) -> tuple[float, float]:
    """Robust log range (1st-99.5th percentile) of a frame, widened a little; used for all frames of a run."""
    L = np.log(np.maximum(intensity, 1e-3))
    lo, hi = np.percentile(L, [1, 99.5])
    pad = max(0.3, 0.15 * (hi - lo))
    return float(np.exp(lo - pad)), float(np.exp(hi + pad))


def tone_map(intensity: np.ndarray, lo: float = 0.5, hi: float = 2000.0) -> np.ndarray:
    """Log tone mapping of linear intensity to uint8 (a 'frame camera' view)."""
    v = (np.log(np.maximum(intensity, lo)) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return np.clip(v * 255.0, 0, 255).astype(np.uint8)


def simulate(scene: Scene, sensor: SensorConfig | str | None = "evk4", fps: float = 1000.0,
             label_hz: float = 100.0, keep_frames: bool = False, seed: int | None = None,
             label_memory_s: float = 0.02,
             progress: Callable[[float], None] | None = None) -> SimResult:
    """Simulate ``scene`` and return labelled events.

    Parameters
    ----------
    scene : Scene
    sensor : SensorConfig, preset name or None (None = "evk4"). Width/height are taken from the scene camera.
    fps : rendering rate. Event timestamps are interpolated between renders; higher is more accurate
          for fast motion. 1000 is a good default; use 2000-5000 for fast spinning or flicker.
    label_hz : rate of bounding-box / state labels.
    keep_frames : also return tone-mapped intensity frames at the label times.
    seed : overrides the sensor seed (noise and mismatch).
    label_memory_s : how far back to look for the object that last covered a pixel when an event
          fires on background (trailing edges, delayed by the photoreceptor low-pass in the dark).
    """
    W, H = scene.camera.width, scene.camera.height
    if sensor is None or isinstance(sensor, str):
        cfg = make_config(sensor or "evk4", width=W, height=H)
    else:
        cfg = SensorConfig(**{**sensor.to_dict(), "width": W, "height": H})
    if seed is not None:
        cfg.seed = int(seed)
    dvs = DVSSensor(cfg)

    n_steps = int(round(scene.duration * fps))
    dt = 1.0 / fps
    label_every = max(1, int(round(fps / label_hz)))
    parts, frames_out, label_frames, frame_t = [], [], [], []
    wall0 = time.time()

    img, inst_prev, cls_prev = scene.render(0.0)
    from collections import deque
    hist = deque([(inst_prev, cls_prev)], maxlen=max(1, int(round(label_memory_s * fps))))
    dvs.reset(img, 0.0)
    tr = tone_range(img)
    _record = lambda k, t, img, inst: _label_frame(scene, k, t, img, inst, keep_frames, label_frames, frames_out, frame_t, tr)
    _record(0, 0.0, img, inst_prev)

    prefetch = getattr(scene, "prefetch", None)       # 3D scenes render in batches
    chunk = 32
    for k in range(1, n_steps + 1):
        t = k * dt
        if prefetch and (k - 1) % chunk == 0:
            prefetch([j * dt for j in range(k, min(n_steps, k + chunk - 1) + 1)])
        img, inst, cls = scene.render(t)
        ev = dvs.step(img, t)
        if len(ev):
            sig = ev["src"] == SRC_SIGNAL
            ys, xs = ev["y"][sig].astype(np.intp), ev["x"][sig].astype(np.intp)
            li, lc = inst[ys, xs], cls[ys, xs]
            todo = np.nonzero(li == 0)[0]
            for hi_, hc_ in reversed(hist):          # most recent first
                if not todo.size:
                    break
                vi = hi_[ys[todo], xs[todo]]
                hit = vi != 0
                li[todo[hit]] = vi[hit]
                lc[todo[hit]] = hc_[ys[todo[hit]], xs[todo[hit]]]
                todo = todo[~hit]
            ev["inst"][sig] = li
            ev["cls"][sig] = lc
            parts.append(ev)
        hist.append((inst, cls))
        if k % label_every == 0:
            _record(k, t, img, inst)
        if progress and k % 50 == 0:
            progress(k / n_steps)

    events = EventArray.concatenate(parts, W, H)
    labels = {
        "classes": list(scene.classes),
        "class_ids": {c: i + 1 for i, c in enumerate(scene.classes)},
        "label_hz": fps / label_every,
        "time_unit": "us",
        "bbox_format": "xyxy (x0, y0 inclusive; x1, y1 exclusive), pixels",
        "frames": label_frames,
    }
    meta = {
        "evscene_version": __import__("evscene").__version__,
        "scene": scene.to_dict(),
        "sensor": cfg.to_dict(),
        "fps": fps,
        "duration_s": scene.duration,
        "width": W, "height": H,
        "n_events": int(len(events)),
        "n_signal": int((events.src == SRC_SIGNAL).sum()) if len(events) else 0,
        "wall_time_s": round(time.time() - wall0, 3),
    }
    fr = np.stack(frames_out) if keep_frames and frames_out else None
    return SimResult(events, labels, meta, fr, np.asarray(frame_t, np.int64) if keep_frames else None)


def _label_frame(scene, k, t, img, inst, keep_frames, label_frames, frames_out, frame_t, tr=(0.5, 2000.0)):
    t_us = int(round(t * 1e6))
    objs = []
    states = {s["instance_id"]: s for s in scene.object_states(t)}
    n = int(inst.max()) if inst.size else 0
    slices = ndimage.find_objects(inst, max_label=n) if n > 0 else []
    areas = np.bincount(inst.ravel(), minlength=n + 1) if n > 0 else np.zeros(1, int)
    for iid, st in states.items():
        sl = slices[iid - 1] if iid - 1 < len(slices) else None
        rec = {"instance_id": iid, "class": st["class"], "class_id": st["class_id"], "name": st["name"]}
        if sl is not None:
            rec["bbox"] = [int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)]
            rec["area_px"] = int(areas[iid])
        else:
            rec["bbox"] = None
            rec["area_px"] = 0
        rec["state"] = {kk: (float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v)
                        for kk, v in st.items() if kk not in ("instance_id", "class", "class_id", "name")}
        objs.append(rec)
    entry = {"t_us": t_us, "objects": objs}
    extra = scene.extra_labels(t)
    if extra:
        entry["extra"] = extra
    label_frames.append(entry)
    if keep_frames:
        frames_out.append(tone_map(img, *tr))
        frame_t.append(t_us)
