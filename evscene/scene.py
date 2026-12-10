"""Scene description and rendering.

A :class:`Scene` combines a static background, objects with trajectories,
lighting and a camera. :meth:`Scene.render` returns, for time ``t``:

* ``intensity`` - linear scene intensity (float32, H×W, arbitrary units)
* ``inst``      - instance id per pixel (int32; 0 = background or unlabelled)
* ``cls``       - class id per pixel (int16; 0 = background)

Scenes can be built in Python or loaded from a plain dict / YAML file
(:meth:`Scene.from_dict`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Callable

import cv2
import numpy as np

from .objects import SceneObject, object_from_dict, value_noise


@dataclass
class Background:
    """Static background: base intensity, vertical gradient, texture and fixed rectangles."""
    intensity: float = 60.0
    gradient: float = 0.0          # relative change from top to bottom (e.g. 0.3 = 30 % brighter at the bottom)
    texture_amp: float = 0.0       # relative texture amplitude
    texture_scale: float = 12.0
    structures: list = field(default_factory=list)  # [{"box": [x0, y0, x1, y1], "intensity": v}, ...]
    seed: int = 0

    def render(self, w: int, h: int) -> np.ndarray:
        img = np.full((h, w), self.intensity, np.float32)
        if self.gradient:
            img *= (1.0 + self.gradient * np.linspace(0, 1, h, dtype=np.float32))[:, None]
        if self.texture_amp:
            img *= 1.0 + self.texture_amp * value_noise(h, w, self.texture_scale, np.random.default_rng(self.seed))
        for s in self.structures:
            x0, y0, x1, y1 = (int(round(v)) for v in s["box"])
            img[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = s["intensity"]
        return np.maximum(img, 0)


@dataclass
class Lighting:
    """Global illumination: scale, optional slow change and mains flicker."""
    gain: float = 1.0
    flicker_hz: float = 0.0        # e.g. 100 Hz for fluorescent lamps on 50 Hz mains
    flicker_depth: float = 0.0     # relative modulation depth (0-1)
    ramp: float = 0.0              # relative gain change per second (e.g. a cloud passing)

    def factor(self, t: float) -> float:
        f = self.gain * (1.0 + self.ramp * t)
        if self.flicker_hz and self.flicker_depth:
            f *= 1.0 + self.flicker_depth * math.sin(2 * math.pi * self.flicker_hz * t)
        return max(f, 0.0)


@dataclass
class Camera:
    """Sensor geometry and ego-motion (image-plane shift in pixels)."""
    width: int = 320
    height: int = 240
    shake_amp: float = 0.0         # vibration amplitude (px)
    shake_hz: float = 15.0
    pan_vx: float = 0.0            # constant pan (px/s)
    pan_vy: float = 0.0
    metres_per_pixel: float | None = None   # scale for metric labels, if known

    def shift(self, t: float) -> tuple[float, float]:
        dx = self.pan_vx * t + self.shake_amp * math.sin(2 * math.pi * self.shake_hz * t)
        dy = self.pan_vy * t + self.shake_amp * math.sin(2 * math.pi * self.shake_hz * 1.37 * t + 1.1)
        return dx, dy


class Scene:
    """A renderable scenario."""

    def __init__(self, camera: Camera | None = None, background: Background | None = None,
                 lighting: Lighting | None = None, objects: list[SceneObject] | None = None,
                 duration: float = 2.0, name: str = "scene",
                 annotator: Callable[["Scene", float], dict] | None = None, info: dict | None = None):
        self.camera = camera or Camera()
        self.background = background or Background()
        self.lighting = lighting or Lighting()
        self.objects: list[SceneObject] = []
        self.duration = float(duration)
        self.name = name
        self.annotator = annotator          # extra per-time labels (e.g. separation distance)
        self.info = info or {}              # free-form metadata (pack name, parameters, seed)
        self.classes: list[str] = []        # index + 1 = class id
        self._bg = None
        for o in objects or []:
            self.add(o)

    # ------------------------------------------------------------- building
    def add(self, obj: SceneObject) -> SceneObject:
        self.objects.append(obj)
        if obj.labelled and obj.cls not in self.classes:
            self.classes.append(obj.cls)
        return obj

    def class_id(self, name: str) -> int:
        return self.classes.index(name) + 1 if name in self.classes else 0

    def instance_ids(self) -> dict[int, SceneObject]:
        return {i + 1: o for i, o in enumerate(self.objects) if o.labelled}

    # ------------------------------------------------------------ rendering
    def _background(self) -> np.ndarray:
        if self._bg is None:
            self._bg = self.background.render(self.camera.width, self.camera.height)
        return self._bg

    def render(self, t: float):
        W, H = self.camera.width, self.camera.height
        img = self._background().copy()
        inst = np.zeros((H, W), np.int32)
        cls = np.zeros((H, W), np.int16)
        mask = np.zeros((H, W), np.uint8)
        order = sorted(range(len(self.objects)), key=lambda i: self.objects[i].z)
        for i in order:
            o = self.objects[i]
            if not o.visible(t):
                continue
            mask[:] = 0
            o.draw_mask(mask, t)
            x, y, w, h = cv2.boundingRect(mask)
            if w == 0 or h == 0:
                continue
            m = mask[y:y + h, x:x + w]
            a = m.astype(np.float32) * (1.0 / 255.0)
            ys, xs = np.mgrid[y:y + h, x:x + w]
            val = o.brightness(t, ys.astype(np.float64), xs.astype(np.float64))
            roi = img[y:y + h, x:x + w]
            img[y:y + h, x:x + w] = roi * (1.0 - a) + np.asarray(val, np.float32) * a
            cover = m > 8          # any noticeable coverage: partially covered edge pixels also fire
            if o.labelled:
                inst[y:y + h, x:x + w][cover] = i + 1
                cls[y:y + h, x:x + w][cover] = self.class_id(o.cls)
            else:
                inst[y:y + h, x:x + w][cover] = 0
                cls[y:y + h, x:x + w][cover] = 0
        img *= self.lighting.factor(t)
        dx, dy = self.camera.shift(t)
        if dx or dy:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            inst = cv2.warpAffine(inst.astype(np.float32), M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).astype(np.int32)
            cls = cv2.warpAffine(cls.astype(np.float32), M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).astype(np.int16)
        return np.maximum(img, 0.0), inst, cls

    # ------------------------------------------------------------- labels
    def object_states(self, t: float) -> list[dict]:
        """True state of every labelled object at time t (image coordinates, camera shift applied)."""
        dx, dy = self.camera.shift(t)
        out = []
        for iid, o in self.instance_ids().items():
            st = o.state(t)
            st = {k: v for k, v in st.items()}
            if "x" in st:
                st["x"] += dx; st["y"] += dy
            st.update({"instance_id": iid, "class": o.cls, "class_id": self.class_id(o.cls),
                       "name": o.name, "visible": bool(o.visible(t))})
            out.append(st)
        return out

    def extra_labels(self, t: float) -> dict:
        return self.annotator(self, t) if self.annotator else {}

    # -------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        return {"name": self.name, "duration": self.duration, "camera": asdict(self.camera),
                "background": asdict(self.background), "lighting": asdict(self.lighting),
                "objects": [o.to_dict() for o in self.objects], "classes": self.classes, "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        s = cls(camera=Camera(**d.get("camera", {})), background=Background(**d.get("background", {})),
                lighting=Lighting(**d.get("lighting", {})), duration=d.get("duration", 2.0),
                name=d.get("name", "scene"), info=d.get("info"))
        for od in d.get("objects", []):
            s.add(object_from_dict(od))
        return s

    @classmethod
    def from_yaml(cls, path: str) -> "Scene":
        import yaml
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))
