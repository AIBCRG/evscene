"""Cobot safety: a person moving near a collaborative robot, top-down view of the cell.

Per label time the pack records metric safety quantities that are hard to obtain from
real recordings: the separation distance between the person and the closest point of
the robot, the person's speed, the robot tool speed, the closing speed, time to
collision (TTC) and a zone.

The zone thresholds (default 0.5 m stop, 1.2 m slow-down) are illustrative and
configurable. They are not a substitute for a speed-and-separation-monitoring
calculation under ISO 10218 / ISO/TS 15066.
"""
from __future__ import annotations

import math

import numpy as np

from ..scene import Scene, Camera, Background, Lighting
from ..objects import RobotArm, PersonTopDown, Rect
from ..trajectory import Static, Waypoints
from . import register, uniform


def _seg_dist(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    u = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + u * dx), py - (ay + u * dy))


def _make_annotator(stop_m, slow_m, body_radius_m):
    def annotate(scene: Scene, t: float) -> dict:
        mpp = scene.camera.metres_per_pixel
        robot = next(o for o in scene.objects if o.cls == "robot")
        person = next(o for o in scene.objects if o.cls == "person")
        h = 1e-3

        def sep(tt):
            pts = robot.joint_positions(tt)
            p = person.pose(tt)[:2]
            d = min(_seg_dist(p, pts[i], pts[i + 1]) for i in range(len(pts) - 1))
            return max(0.0, d * mpp - body_radius_m - robot.width / 2 * mpp)

        d = sep(t)
        closing = -(sep(t + h) - sep(t - h)) / (2 * h)            # m/s, positive when approaching
        vx, vy = person.velocity(t)
        st = robot.state(t)
        ttc = d / closing if closing > 0.01 else None    # only for a real approach (> 1 cm/s)
        zone = "stop" if d < stop_m else "slow" if d < slow_m else "free"
        return {"separation_m": round(d, 4), "closing_speed_m_s": round(closing, 4), "ttc_s": None if ttc is None else round(ttc, 4),
                "person_speed_m_s": round(math.hypot(vx, vy) * mpp, 4),
                "tool_speed_m_s": round(math.hypot(st["tool_vx"], st["tool_vy"]) * mpp, 4), "zone": zone}
    return annotate


@register("cobot_safety",
          "Person approaching, passing or leaving a moving robot arm; top-down; metric separation, TTC and zone labels.",
          classes=["robot", "person"],
          defaults=dict(width=320, height=240, duration=3.0, metres_per_pixel=0.012, stop_m=0.5, slow_m=1.2,
                        robot_speed=(0.5, 1.5), person_speed=(0.5, 1.6)),
          extras=["separation_m", "closing_speed_m_s", "ttc_s", "person_speed_m_s", "tool_speed_m_s", "zone"],
          domain="human-robot collaboration safety")
def build(rng, width, height, duration, metres_per_pixel, stop_m, slow_m, robot_speed, person_speed):
    mpp = metres_per_pixel
    px = lambda m: m / mpp
    # cell: floor, workbench, safety-marking stripes
    bx, by = uniform(rng, 0.6, 0.75) * width, uniform(rng, 0.35, 0.65) * height
    bench = {"box": [bx + px(0.15), by - px(0.5), bx + px(0.75), by + px(0.5)], "intensity": uniform(rng, 70, 110)}
    bg = Background(uniform(rng, 35, 55), texture_amp=uniform(rng, 0.05, 0.2), texture_scale=6,
                    structures=[bench], seed=int(rng.integers(1 << 30)))
    s = Scene(Camera(width, height, metres_per_pixel=mpp), bg,
              Lighting(gain=uniform(rng, 0.6, 1.6), flicker_hz=100.0 if rng.random() < 0.3 else 0.0, flicker_depth=0.05),
              duration=duration, name="cobot_safety", annotator=_make_annotator(stop_m, slow_m, 0.25),
              info={"zone_thresholds_m": {"stop": stop_m, "slow": slow_m}, "note": "illustrative thresholds"})

    w = uniform(rng, *robot_speed)
    ph = [uniform(rng, 0, 6.28) for _ in range(3)]
    amps = [uniform(rng, 0.6, 1.4), uniform(rng, 0.5, 1.2), uniform(rng, 0.4, 1.0)]
    base_angle = math.pi + uniform(rng, -0.5, 0.5)           # arm reaches toward the open side of the cell
    joints = [lambda t, a=amps[0], p=ph[0]: a * math.sin(w * t + p),
              lambda t, a=amps[1], p=ph[1]: a * math.sin(1.3 * w * t + p),
              lambda t, a=amps[2], p=ph[2]: a * math.sin(1.7 * w * t + p)]
    s.add(RobotArm([px(0.45), px(0.35), px(0.15)], joints, width=px(0.09), trajectory=Static(bx, by, base_angle),
                   intensity=uniform(rng, 160, 260), texture_amp=0.05, z=5, name="robot", seed=int(rng.integers(1 << 30))))

    # person behaviour: approach and leave, pass by, or approach and stop near the robot
    beh = rng.choice(["approach_leave", "pass_by", "approach_stop"])
    v = px(uniform(rng, *person_speed))
    start = (uniform(rng, -0.05, 0.15) * width, uniform(rng, 0.1, 0.9) * height)
    near = (bx - px(uniform(rng, 0.3, 1.0)), by + px(uniform(rng, -0.6, 0.6)))
    if beh == "pass_by":
        end = (uniform(rng, 0.3, 0.5) * width, height + px(0.4) if rng.random() < 0.5 else -px(0.4))
        T = math.dist(start, end) / v
        pts = [(0.0, *start), (T, *end)]
    else:
        T1 = math.dist(start, near) / v
        dwell = uniform(rng, 0.2, 0.8)
        if beh == "approach_leave":
            pts = [(0.0, *start), (T1, *near), (T1 + dwell, *near), (2 * T1 + dwell, *start)]
        else:
            pts = [(0.0, *start), (T1, *near), (T1 + 10.0, *near)]
    s.add(PersonTopDown(shoulder_width=px(0.45), trajectory=Waypoints(pts), intensity=uniform(rng, 4, 260),
                        texture_amp=uniform(rng, 0, 0.25), z=10, name="person", seed=int(rng.integers(1 << 30))))
    s.info["behaviour"] = str(beh)
    return s
