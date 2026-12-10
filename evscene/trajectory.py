"""Trajectories: where an object is at time t.

Every trajectory implements ``pose(t) -> (x, y, angle)`` in pixels / radians and
``visible(t) -> bool``. Velocities are obtained by central differences, so any
trajectory (including user callables) gets correct velocity labels for free.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


class Trajectory:
    t_start: float = -math.inf
    t_end: float = math.inf

    def pose(self, t: float) -> tuple[float, float, float]:
        raise NotImplementedError

    def visible(self, t: float) -> bool:
        return self.t_start <= t <= self.t_end

    def velocity(self, t: float, h: float = 1e-4) -> tuple[float, float]:
        x0, y0, _ = self.pose(t - h)
        x1, y1, _ = self.pose(t + h)
        return (x1 - x0) / (2 * h), (y1 - y0) / (2 * h)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if not callable(v)}
        d["type"] = type(self).__name__.lower()
        return d


@dataclass
class Static(Trajectory):
    x: float
    y: float
    angle: float = 0.0
    t_start: float = -math.inf
    t_end: float = math.inf

    def pose(self, t):
        return self.x, self.y, self.angle


@dataclass
class Linear(Trajectory):
    """Constant velocity from (x0, y0) at time t0."""
    x0: float
    y0: float
    vx: float
    vy: float
    angle: float = 0.0
    omega: float = 0.0      # rotation rate (rad/s)
    t0: float = 0.0
    t_start: float = -math.inf
    t_end: float = math.inf

    def pose(self, t):
        dt = t - self.t0
        return self.x0 + self.vx * dt, self.y0 + self.vy * dt, self.angle + self.omega * dt


@dataclass
class Waypoints(Trajectory):
    """Piecewise-linear path through (t, x, y) points; holds the end pose outside the range.
    With ``face_motion`` the angle follows the direction of travel."""
    points: Sequence[Sequence[float]]
    face_motion: bool = False
    angle: float = 0.0
    loop: bool = False
    t_start: float = -math.inf
    t_end: float = math.inf

    def __post_init__(self):
        p = np.asarray(self.points, float)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
            raise ValueError("points must be a list of at least two (t, x, y) rows")
        if np.any(np.diff(p[:, 0]) <= 0):
            raise ValueError("waypoint times must increase")
        self._p = p

    def pose(self, t):
        p = self._p
        if self.loop:
            t = p[0, 0] + (t - p[0, 0]) % (p[-1, 0] - p[0, 0])
        x = float(np.interp(t, p[:, 0], p[:, 1]))
        y = float(np.interp(t, p[:, 0], p[:, 2]))
        a = self.angle
        if self.face_motion:
            k = int(np.clip(np.searchsorted(p[:, 0], t) , 1, len(p) - 1))
            a = math.atan2(p[k, 2] - p[k - 1, 2], p[k, 1] - p[k - 1, 1])
        return x, y, a

    def to_dict(self):
        return {"type": "waypoints", "points": self._p.tolist(), "face_motion": self.face_motion,
                "angle": self.angle, "loop": self.loop, "t_start": self.t_start, "t_end": self.t_end}


@dataclass
class Circular(Trajectory):
    cx: float
    cy: float
    radius: float
    omega: float            # rad/s
    phase: float = 0.0
    spin: bool = False      # rotate the object with the motion
    t_start: float = -math.inf
    t_end: float = math.inf

    def pose(self, t):
        a = self.phase + self.omega * t
        return self.cx + self.radius * math.cos(a), self.cy + self.radius * math.sin(a), (a if self.spin else 0.0)


@dataclass
class Oscillate(Trajectory):
    """Sinusoidal motion around (cx, cy): amplitude (ax, ay) pixels at frequency f (Hz)."""
    cx: float
    cy: float
    ax: float
    ay: float
    f: float
    phase: float = 0.0
    angle: float = 0.0
    t_start: float = -math.inf
    t_end: float = math.inf

    def pose(self, t):
        s = math.sin(2 * math.pi * self.f * t + self.phase)
        return self.cx + self.ax * s, self.cy + self.ay * s, self.angle


class FromFunction(Trajectory):
    """Wrap any callable ``f(t) -> (x, y, angle)``."""

    def __init__(self, f: Callable[[float], tuple[float, float, float]], t_start=-math.inf, t_end=math.inf):
        self.f, self.t_start, self.t_end = f, t_start, t_end

    def pose(self, t):
        return self.f(t)

    def to_dict(self):
        return {"type": "function", "t_start": self.t_start, "t_end": self.t_end}


TRAJECTORIES = {"static": Static, "linear": Linear, "waypoints": Waypoints, "circular": Circular, "oscillate": Oscillate}


def trajectory_from_dict(d: dict) -> Trajectory:
    d = dict(d)
    kind = d.pop("type")
    if kind not in TRAJECTORIES:
        raise KeyError(f"unknown trajectory type {kind!r}; choose from {sorted(TRAJECTORIES)}")
    return TRAJECTORIES[kind](**d)
