"""Scene objects.

An object knows how to draw its anti-aliased coverage mask at time ``t`` and how
bright it is (linear intensity, arbitrary units). Brightness can carry a texture
that moves with the object, so moving objects also produce events from their
interior, as real ones do.

All drawing uses OpenCV with 4 bits of sub-pixel precision and anti-aliasing, so
slow sub-pixel motion produces smooth, correctly timed events.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import cv2
import numpy as np

from .trajectory import Trajectory, Static, trajectory_from_dict

_SHIFT = 4
_S = 1 << _SHIFT


def _pts(xy) -> np.ndarray:
    return np.round(np.asarray(xy, float) * _S).astype(np.int32)


def value_noise(h: int, w: int, scale: float, rng: np.random.Generator, octaves: int = 3) -> np.ndarray:
    """Smooth random texture in [-1, 1] built from upsampled random grids."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        s = max(1.0, scale / (2 ** o))
        gh, gw = max(2, int(h / s) + 2), max(2, int(w / s) + 2)
        g = rng.standard_normal((gh, gw)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.5
    out /= total
    m = np.abs(out).max() or 1.0
    return out / m


class SceneObject:
    """Base class. Subclasses implement :meth:`draw_mask`."""

    kind = "object"

    def __init__(self, cls: str = "object", trajectory: Trajectory | None = None, intensity: float = 200.0,
                 z: int = 0, texture_amp: float = 0.0, texture_scale: float = 8.0, labelled: bool = True,
                 name: str | None = None, seed: int = 0):
        self.cls = cls
        self.trajectory = trajectory or Static(0, 0)
        self.intensity = float(intensity)
        self.z = z
        self.texture_amp = float(texture_amp)
        self.texture_scale = float(texture_scale)
        self.labelled = labelled
        self.name = name or cls
        self.seed = seed
        self._tex = None

    # ------------------------------------------------------------- interface
    def visible(self, t: float) -> bool:
        return self.trajectory.visible(t)

    def pose(self, t: float):
        return self.trajectory.pose(t)

    def velocity(self, t: float):
        return self.trajectory.velocity(t)

    def draw_mask(self, mask: np.ndarray, t: float) -> None:
        raise NotImplementedError

    def brightness(self, t: float, ys: np.ndarray, xs: np.ndarray) -> np.ndarray | float:
        """Intensity for the pixels (ys, xs) covered by the object."""
        if self.texture_amp <= 0:
            return self.intensity
        if self._tex is None:
            self._tex = value_noise(256, 256, self.texture_scale, np.random.default_rng(self.seed + 991))
        x, y, _ = self.pose(t)
        tx = np.floor(xs - x).astype(np.int64) % 256
        ty = np.floor(ys - y).astype(np.int64) % 256
        return self.intensity * (1.0 + self.texture_amp * self._tex[ty, tx])

    def state(self, t: float) -> dict:
        x, y, a = self.pose(t)
        vx, vy = self.velocity(t)
        return {"x": x, "y": y, "angle": a, "vx": vx, "vy": vy}

    def to_dict(self) -> dict:
        d = {"type": self.kind, "cls": self.cls, "intensity": self.intensity, "z": self.z,
             "texture_amp": self.texture_amp, "texture_scale": self.texture_scale,
             "labelled": self.labelled, "name": self.name, "trajectory": self.trajectory.to_dict()}
        d.update(self._params())
        return d

    def _params(self) -> dict:
        return {}


# ----------------------------------------------------------------- primitives
class Circle(SceneObject):
    kind = "circle"

    def __init__(self, radius: float, **kw):
        super().__init__(**kw)
        self.radius = float(radius)

    def draw_mask(self, mask, t):
        x, y, _ = self.pose(t)
        cv2.circle(mask, tuple(_pts((x, y))), int(round(self.radius * _S)), 255, -1, cv2.LINE_AA, _SHIFT)

    def _params(self):
        return {"radius": self.radius}


class Ellipse(SceneObject):
    kind = "ellipse"

    def __init__(self, rx: float, ry: float, **kw):
        super().__init__(**kw)
        self.rx, self.ry = float(rx), float(ry)

    def draw_mask(self, mask, t):
        x, y, a = self.pose(t)
        cv2.ellipse(mask, tuple(_pts((x, y))), (int(self.rx * _S), int(self.ry * _S)), math.degrees(a), 0, 360, 255, -1, cv2.LINE_AA, _SHIFT)

    def _params(self):
        return {"rx": self.rx, "ry": self.ry}


class Polygon(SceneObject):
    """Polygon given in object coordinates (centred at the pose), rotated by the pose angle."""
    kind = "polygon"

    def __init__(self, points: Sequence[Sequence[float]], **kw):
        super().__init__(**kw)
        self.points = np.asarray(points, float)

    def world_points(self, t):
        x, y, a = self.pose(t)
        c, s = math.cos(a), math.sin(a)
        P = self.points
        return np.stack([x + c * P[:, 0] - s * P[:, 1], y + s * P[:, 0] + c * P[:, 1]], 1)

    def draw_mask(self, mask, t):
        cv2.fillPoly(mask, [_pts(self.world_points(t))], 255, cv2.LINE_AA, _SHIFT)

    def _params(self):
        return {"points": self.points.tolist()}


class Rect(Polygon):
    kind = "rect"

    def __init__(self, w: float, h: float, **kw):
        self.w, self.h = float(w), float(h)
        super().__init__([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], **kw)

    def _params(self):
        return {"w": self.w, "h": self.h}


class Battery(SceneObject):
    """Cylindrical cell seen from above (rounded rectangle with a terminal), or a coin cell."""
    kind = "battery"

    def __init__(self, length: float, diameter: float, coin: bool = False, **kw):
        super().__init__(**kw)
        self.length, self.diameter, self.coin = float(length), float(diameter), coin

    def draw_mask(self, mask, t):
        x, y, a = self.pose(t)
        if self.coin:
            cv2.circle(mask, tuple(_pts((x, y))), int(self.diameter / 2 * _S), 255, -1, cv2.LINE_AA, _SHIFT)
            return
        c, s = math.cos(a), math.sin(a)
        half = self.length / 2 - self.diameter / 2
        p0, p1 = (x - c * half, y - s * half), (x + c * half, y + s * half)
        cv2.line(mask, tuple(_pts(p0)), tuple(_pts(p1)), 255, max(1, int(round(self.diameter))), cv2.LINE_AA, _SHIFT)
        tip = (x + c * (self.length / 2 + self.diameter * 0.12), y + s * (self.length / 2 + self.diameter * 0.12))
        cv2.circle(mask, tuple(_pts(tip)), int(self.diameter * 0.18 * _S), 255, -1, cv2.LINE_AA, _SHIFT)

    def _params(self):
        return {"length": self.length, "diameter": self.diameter, "coin": self.coin}


# ------------------------------------------------------------ articulated
class Human(SceneObject):
    """Side-view walking person. ``height`` in pixels; the walk cycle follows the distance travelled."""
    kind = "human"

    def __init__(self, height: float = 60.0, stride: float | None = None, **kw):
        kw.setdefault("cls", "person")
        super().__init__(**kw)
        self.height = float(height)
        self.stride = float(stride) if stride else 0.8 * self.height

    def _phase(self, t):
        # distance travelled up to t, sampled coarsely (accurate enough for gait)
        n = 24
        if not math.isfinite(self.trajectory.t_start):
            t0 = t - 4.0
        else:
            t0 = self.trajectory.t_start
        ts = np.linspace(t0, t, n)
        pts = np.array([self.pose(u)[:2] for u in ts])
        dist = np.sum(np.hypot(*np.diff(pts, axis=0).T))
        return 2 * math.pi * dist / self.stride

    def draw_mask(self, mask, t):
        x, y, _ = self.pose(t)       # (x, y) = position of the feet midpoint
        H = self.height
        ph = self._phase(t)
        lw = max(2, int(round(H * 0.11)))
        hip = (x, y - 0.5 * H)
        neck = (x, y - 0.83 * H)
        head = (x, y - 0.92 * H)
        swing = 0.45 * math.sin(ph)
        leg = 0.5 * H
        f1 = (hip[0] + leg * math.sin(swing), y)
        f2 = (hip[0] - leg * math.sin(swing), y)
        arm = 0.33 * H
        h1 = (neck[0] - arm * math.sin(swing) * 0.9, neck[1] + arm * math.cos(swing * 0.9))
        h2 = (neck[0] + arm * math.sin(swing) * 0.9, neck[1] + arm * math.cos(swing * 0.9))
        for a, b in ((hip, f1), (hip, f2), (hip, neck), (neck, h1), (neck, h2)):
            cv2.line(mask, tuple(_pts(a)), tuple(_pts(b)), 255, lw, cv2.LINE_AA, _SHIFT)
        cv2.line(mask, tuple(_pts(hip)), tuple(_pts(neck)), 255, int(lw * 1.7), cv2.LINE_AA, _SHIFT)
        cv2.circle(mask, tuple(_pts(head)), int(0.09 * H * _S), 255, -1, cv2.LINE_AA, _SHIFT)

    def bbox_hint(self, t):
        x, y, _ = self.pose(t)
        return x - 0.35 * self.height, y - self.height, x + 0.35 * self.height, y

    def _params(self):
        return {"height": self.height, "stride": self.stride}


class RobotArm(SceneObject):
    """Planar arm seen from above or the side: links of given lengths, joint angles from callables (rad)."""
    kind = "robot_arm"

    def __init__(self, links: Sequence[float], joints: Sequence[Callable[[float], float]], width: float = 10.0, **kw):
        kw.setdefault("cls", "robot")
        super().__init__(**kw)
        self.links = [float(l) for l in links]
        self.joints = list(joints)
        self.width = float(width)

    def joint_positions(self, t):
        x, y, a = self.pose(t)
        pts = [(x, y)]
        ang = a
        for L, q in zip(self.links, self.joints):
            ang += q(t)
            x, y = x + L * math.cos(ang), y + L * math.sin(ang)
            pts.append((x, y))
        return pts

    def draw_mask(self, mask, t):
        pts = self.joint_positions(t)
        w = self.width
        for i in range(len(pts) - 1):
            cv2.line(mask, tuple(_pts(pts[i])), tuple(_pts(pts[i + 1])), 255, max(1, int(round(w * (1 - 0.15 * i)))), cv2.LINE_AA, _SHIFT)
        for i, p in enumerate(pts):
            cv2.circle(mask, tuple(_pts(p)), int(w * (0.7 if i else 1.0) * _S), 255, -1, cv2.LINE_AA, _SHIFT)

    def state(self, t):
        st = super().state(t)
        pts = self.joint_positions(t)
        h = 1e-3
        pa, pb = self.joint_positions(t - h)[-1], self.joint_positions(t + h)[-1]
        st.update({"tool_x": pts[-1][0], "tool_y": pts[-1][1],
                   "tool_vx": (pb[0] - pa[0]) / (2 * h), "tool_vy": (pb[1] - pa[1]) / (2 * h),
                   "joints": [list(map(float, p)) for p in pts]})
        return st

    def _params(self):
        return {"links": self.links, "width": self.width}


class Forklift(SceneObject):
    """Side-view forklift: body, mast and forks. ``length`` in pixels; faces +x (or -x with flip)."""
    kind = "forklift"

    def __init__(self, length: float = 80.0, flip: bool = False, **kw):
        kw.setdefault("cls", "forklift")
        super().__init__(**kw)
        self.length, self.flip = float(length), flip

    def draw_mask(self, mask, t):
        x, y, _ = self.pose(t)
        L = self.length
        s = -1 if self.flip else 1
        def P(dx, dy):
            return (x + s * dx, y + dy)
        body = [P(-L / 2, -0.15 * L), P(0.25 * L, -0.15 * L), P(0.25 * L, -0.55 * L), P(-0.2 * L, -0.55 * L), P(-L / 2, -0.4 * L)]
        cv2.fillPoly(mask, [_pts(body)], 255, cv2.LINE_AA, _SHIFT)
        cv2.line(mask, tuple(_pts(P(0.3 * L, -0.05 * L))), tuple(_pts(P(0.3 * L, -0.95 * L))), 255, max(2, int(0.05 * L)), cv2.LINE_AA, _SHIFT)
        cv2.line(mask, tuple(_pts(P(0.3 * L, -0.08 * L))), tuple(_pts(P(0.6 * L, -0.08 * L))), 255, max(1, int(0.03 * L)), cv2.LINE_AA, _SHIFT)
        for dx in (-0.3 * L, 0.12 * L):
            cv2.circle(mask, tuple(_pts(P(dx, -0.1 * L))), int(0.1 * L * _S), 255, -1, cv2.LINE_AA, _SHIFT)

    def _params(self):
        return {"length": self.length, "flip": self.flip}


# --------------------------------------------------------- scene elements
class ScrollingRegion(SceneObject):
    """Rectangle with a texture that scrolls at (vx, vy) px/s, e.g. a conveyor belt. Unlabelled by default."""
    kind = "scrolling_region"

    def __init__(self, x0: float, y0: float, x1: float, y1: float, vx: float = 0.0, vy: float = 0.0,
                 stripe_period: float = 0.0, **kw):
        kw.setdefault("cls", "belt")
        kw.setdefault("labelled", False)
        kw.setdefault("z", -10)
        super().__init__(**kw)
        self.box = (float(x0), float(y0), float(x1), float(y1))
        self.vx, self.vy = float(vx), float(vy)
        self.stripe_period = float(stripe_period)

    def draw_mask(self, mask, t):
        x0, y0, x1, y1 = self.box
        cv2.rectangle(mask, tuple(_pts((x0, y0))), tuple(_pts((x1, y1))), 255, -1, cv2.LINE_8, _SHIFT)

    def brightness(self, t, ys, xs):
        u = xs - self.vx * t
        v = ys - self.vy * t
        val = np.full(xs.shape, self.intensity, np.float64)
        if self.stripe_period > 0:
            val *= 1.0 + 0.25 * np.sign(np.sin(2 * np.pi * u / self.stripe_period))
        if self.texture_amp > 0:
            if self._tex is None:
                self._tex = value_noise(256, 256, self.texture_scale, np.random.default_rng(self.seed + 17))
            val *= 1.0 + self.texture_amp * self._tex[np.floor(v).astype(np.int64) % 256, np.floor(u).astype(np.int64) % 256]
        return val

    def state(self, t):
        return {"vx": self.vx, "vy": self.vy}

    def _params(self):
        x0, y0, x1, y1 = self.box
        return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "vx": self.vx, "vy": self.vy, "stripe_period": self.stripe_period}


class FlickerLight(SceneObject):
    """Round light source switching between ``off_intensity`` and ``intensity``.

    Either a square wave at ``freq`` Hz with ``duty`` cycle, or (if ``code`` is given)
    a repeating on/off bit pattern sent at ``bit_rate`` bits per second.
    """
    kind = "flicker_light"

    def __init__(self, radius: float, freq: float = 100.0, duty: float = 0.5, off_intensity: float = 5.0,
                 code: Sequence[int] | None = None, bit_rate: float = 100.0, phase: float = 0.0, **kw):
        kw.setdefault("cls", "light")
        super().__init__(**kw)
        self.radius, self.freq, self.duty = float(radius), float(freq), float(duty)
        self.off_intensity = float(off_intensity)
        self.code = list(code) if code is not None else None
        self.bit_rate, self.phase = float(bit_rate), float(phase)

    def is_on(self, t):
        if self.code:
            k = int(math.floor((t + self.phase) * self.bit_rate)) % len(self.code)
            return bool(self.code[k])
        return ((t * self.freq + self.phase) % 1.0) < self.duty

    def draw_mask(self, mask, t):
        x, y, _ = self.pose(t)
        cv2.circle(mask, tuple(_pts((x, y))), int(self.radius * _S), 255, -1, cv2.LINE_AA, _SHIFT)

    def brightness(self, t, ys, xs):
        return self.intensity if self.is_on(t) else self.off_intensity

    def state(self, t):
        st = super().state(t)
        st.update({"on": self.is_on(t), "freq": self.freq if not self.code else None})
        return st

    def _params(self):
        return {"radius": self.radius, "freq": self.freq, "duty": self.duty, "off_intensity": self.off_intensity,
                "code": self.code, "bit_rate": self.bit_rate, "phase": self.phase}


class PersonTopDown(SceneObject):
    """Person seen from above: shoulders (ellipse) and head, oriented along the walking direction.
    ``shoulder_width`` in pixels. With ``face_motion`` the heading follows the velocity."""
    kind = "person_topdown"

    def __init__(self, shoulder_width: float = 30.0, face_motion: bool = True, **kw):
        kw.setdefault("cls", "person")
        super().__init__(**kw)
        self.shoulder_width = float(shoulder_width)
        self.face_motion = face_motion

    def heading(self, t):
        if self.face_motion:
            vx, vy = self.velocity(t)
            if vx * vx + vy * vy > 1e-6:
                return math.atan2(vy, vx)
        return self.pose(t)[2]

    def draw_mask(self, mask, t):
        x, y, _ = self.pose(t)
        a = self.heading(t)
        w = self.shoulder_width
        # body ellipse: long axis across the shoulders (perpendicular to heading)
        cv2.ellipse(mask, tuple(_pts((x, y))), (int(w / 2 * _S), int(w * 0.28 * _S)), math.degrees(a) + 90, 0, 360, 255, -1, cv2.LINE_AA, _SHIFT)
        hx, hy = x + 0.08 * w * math.cos(a), y + 0.08 * w * math.sin(a)
        cv2.circle(mask, tuple(_pts((hx, hy))), int(w * 0.2 * _S), 255, -1, cv2.LINE_AA, _SHIFT)
        # arms swing slightly (gives events even when walking straight)
        sw = 0.18 * w * math.sin(2 * math.pi * 1.8 * t)
        for side in (-1, 1):
            px, py = x + side * 0.45 * w * math.cos(a + math.pi / 2), y + side * 0.45 * w * math.sin(a + math.pi / 2)
            ex, ey = px + side * sw * math.cos(a), py + side * sw * math.sin(a)
            cv2.circle(mask, tuple(_pts((ex, ey))), int(w * 0.09 * _S), 255, -1, cv2.LINE_AA, _SHIFT)

    def _params(self):
        return {"shoulder_width": self.shoulder_width, "face_motion": self.face_motion}


OBJECTS = {c.kind: c for c in (Circle, Ellipse, Polygon, Rect, Battery, Human, PersonTopDown, Forklift, ScrollingRegion, FlickerLight)}


def object_from_dict(d: dict) -> SceneObject:
    """Build an object from a plain dict (YAML/JSON). RobotArm needs callables and is Python-only."""
    d = dict(d)
    kind = d.pop("type")
    if kind not in OBJECTS:
        raise KeyError(f"unknown object type {kind!r}; choose from {sorted(OBJECTS)}")
    if "trajectory" in d and isinstance(d["trajectory"], dict):
        d["trajectory"] = trajectory_from_dict(d["trajectory"])
    return OBJECTS[kind](**d)
