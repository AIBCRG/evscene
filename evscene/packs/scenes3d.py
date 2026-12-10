"""Realistic 3D scenario packs (three.js renderer).

* ``industrial_person_3d``: warehouse aisle with racks, workers (hard hats, vests,
  pauses) and a forklift; true 3D person-forklift distance.
* ``cobot_safety_3d``: work cell with a 6-axis cobot and a person; separation,
  closing speed, TTC and zone computed between 3D body capsules and robot links.

Both need the 3D backend (``pip install evscene[3d]``, ``playwright install chromium``).
"""
from __future__ import annotations

import math

import numpy as np

from ..render3d import Scene3D
from . import register, uniform
from .geometry import capsule_separation, human_segments, robot_segments

SKIN = [[0.95, 0.76, 0.62], [0.85, 0.64, 0.5], [0.72, 0.52, 0.4], [0.55, 0.38, 0.28], [0.38, 0.26, 0.19], [0.27, 0.18, 0.13]]
SHIRT = [[0.15, 0.2, 0.35], [0.6, 0.1, 0.1], [0.12, 0.35, 0.18], [0.85, 0.85, 0.82], [0.1, 0.1, 0.1], [0.3, 0.3, 0.32], [0.55, 0.4, 0.2]]
PANTS = [[0.12, 0.13, 0.16], [0.2, 0.25, 0.4], [0.25, 0.22, 0.18], [0.08, 0.08, 0.09], [0.3, 0.32, 0.35]]
VEST = [[0.95, 0.75, 0.05], [0.98, 0.42, 0.05], [0.7, 0.95, 0.1]]
HAT = [[0.95, 0.85, 0.1], [0.95, 0.95, 0.95], [0.15, 0.35, 0.8], [0.9, 0.3, 0.05]]


def _pick(rng, pal):
    return [float(v) for v in pal[int(rng.integers(len(pal)))]]


AVATARS = ["Construction_Male_01", "Construction_Female_01", "Business_Male_01"]
AVATAR_P = [0.42, 0.42, 0.16]
AVATAR_HEIGHT = {"Construction_Male_01": (1.75, 1.92), "Construction_Female_01": (1.62, 1.80), "Business_Male_01": (1.72, 1.88)}


def _avatar(rng, aid, name, path=None, behaviour="idle", position=None, yaw=None):
    """Photo-textured Rocketbox avatar animated with motion capture (walk + idle / look-around / bench work)."""
    av = str(rng.choice(AVATARS, p=AVATAR_P))
    a = {"id": aid, "kind": "avatar", "cls": "person", "name": name,
         "params": {"avatar": av, "height": uniform(rng, *AVATAR_HEIGHT[av]), "behaviour": behaviour, "phase": uniform(rng, 0, 1)}}
    if path is not None:
        a["path"] = path
    else:
        a["position"], a["yaw"] = position, yaw
    return a


def _person(rng, aid, name, path, hardhat_prob=0.6, vest_prob=0.6, realistic=False, behaviour="idle"):
    if realistic:
        return _avatar(rng, aid, name, path, behaviour)
    return {"id": aid, "kind": "human", "cls": "person", "name": name, "path": path,
            "params": {"height": uniform(rng, 1.55, 1.92), "build": uniform(rng, 0.9, 1.15), "skin": _pick(rng, SKIN),
                       "shirt": _pick(rng, SHIRT), "pants": _pick(rng, PANTS), "short_sleeves": bool(rng.random() < 0.3),
                       "hardhat": bool(rng.random() < hardhat_prob), "hardhat_color": _pick(rng, HAT),
                       "vest": bool(rng.random() < vest_prob), "vest_color": _pick(rng, VEST)}}


def _lamps(rng, flicker_hz, depth, xs=(-4.5, 0, 4.5), zs=(-2.5, 2.0)):
    return [{"pos": [x + uniform(rng, -0.3, 0.3), 5.6, z], "intensity": uniform(rng, 6, 12), "flicker_hz": flicker_hz,
             "flicker_depth": depth, "phase": 0.0} for x in xs for z in zs]


# ------------------------------------------------------------------ warehouse
def _warehouse_annotator(scene, t):
    st = scene.states(t)
    people = [s for s in st if s["cls"] == "person"]
    lifts = [s for s in st if s["cls"] == "forklift"]
    moving = sum(s["speed"] > 0.1 for s in people)
    d = None
    if people and lifts:
        d = min(math.hypot(p["world"][0] - f["world"][0], p["world"][2] - f["world"][2]) for p in people for f in lifts)
    return {"people_moving": moving, "people_total": len(people),
            "min_person_forklift_m": None if d is None else round(d, 3)}


@register("industrial_person_3d",
          "Realistic 3D warehouse aisle: workers (hard hats, vests, pauses), a forklift, racks, shadows, 100 Hz lamps.",
          classes=["person", "forklift"],
          defaults=dict(width=320, height=240, duration=2.0, max_people=3, forklift_prob=0.6, flicker_prob=0.6,
                        shake_prob=0.3, allow_stops=True, shadows=True, realistic=True),
          extras=["people_moving", "people_total", "min_person_forklift_m"], domain="industrial safety (3D)")
def build_warehouse(rng, width, height, duration, max_people, forklift_prob, flicker_prob, shake_prob, allow_stops, shadows, realistic):
    flicker = 100.0 if rng.random() < flicker_prob else 0.0
    spec = {
        "seed": int(rng.integers(1 << 30)),
        "camera": {"width": width, "height": height, "fov": uniform(rng, 48, 66),
                   "position": [uniform(rng, -1.5, 1.5), uniform(rng, 2.0, 3.6), uniform(rng, 7.0, 9.5)],
                   "target": [uniform(rng, -0.8, 0.8), uniform(rng, 0.8, 1.3), 0.0],
                   "shake": uniform(rng, 0.0002, 0.0008) if rng.random() < shake_prob else 0.0, "shake_hz": uniform(rng, 8, 20)},
        "environment": {"type": "warehouse", "racks": [{"z": -5.0, "x0": -10.8, "x1": 10.8, "levels": int(rng.integers(3, 5))}],
                        "lanes": [-2.2, 2.2], "fog": [12, 35], "floor_tint": [int(110 + 30 * rng.random())] * 3},
        "lighting": {"ambient": uniform(rng, 0.25, 0.8), "key": uniform(rng, 0.6, 1.8), "flicker_hz": flicker,
                     "flicker_depth": uniform(rng, 0.02, 0.08), "lamps": _lamps(rng, flicker, uniform(rng, 0.03, 0.12))},
        "exposure": uniform(rng, 60, 160), "shadows": bool(shadows), "actors": [],
    }
    n = int(rng.integers(1, max_people + 1))
    for i in range(n):
        z = uniform(rng, -3.5, 4.0)
        ltr = rng.random() < 0.5
        x0, x1 = (-8.0, 8.0) if ltr else (8.0, -8.0)
        v = uniform(rng, 0.8, 1.6)
        T = abs(x1 - x0) / v
        x_mid = uniform(rng, -3.5, 3.5)                    # in view at the middle of the sample
        t0 = duration / 2 - abs(x_mid - x0) / v
        if allow_stops and rng.random() < 0.5:
            u = uniform(rng, 0.35, 0.65)
            xs = x0 + (x1 - x0) * u
            pause = uniform(rng, 0.3, 1.0) * duration
            path = [[t0, x0, z], [t0 + T * u, xs, z], [t0 + T * u + pause, xs, z], [t0 + T + pause, x1, z]]
        else:
            zz = z + uniform(rng, -1.0, 1.0)
            path = [[t0, x0, z], [t0 + T, x1, zz]]
        spec["actors"].append(_person(rng, i + 1, f"worker{i + 1}", path, realistic=realistic,
                                      behaviour=str(rng.choice(["idle", "look"]))))
    if rng.random() < forklift_prob:
        z = uniform(rng, 0.5, 4.5)
        v = uniform(rng, 1.5, 3.0)
        ltr = rng.random() < 0.5
        x0, x1 = (-10.0, 10.0) if ltr else (10.0, -10.0)
        t0 = duration / 2 - abs(uniform(rng, -4.0, 4.0) - x0) / v
        spec["actors"].append({"id": n + 1, "kind": "forklift", "cls": "forklift", "name": "forklift",
                               "params": {"length": uniform(rng, 2.3, 2.9), "load": bool(rng.random() < 0.6), "lift": uniform(rng, 0.05, 0.6),
                                          "color": _pick(rng, [[0.95, 0.65, 0.05], [0.9, 0.15, 0.1], [0.2, 0.5, 0.2]])},
                               "path": [[t0, x0, z], [t0 + 20.0 / v, x1, z]]})
    return Scene3D(spec, duration=duration, name="industrial_person_3d", annotator=_warehouse_annotator)


# ------------------------------------------------------------------- cobot
def _cobot_annotator_factory(stop_m, slow_m, h=0.02):
    def sep(scene, t):
        st = scene.states(t)
        r = next(s for s in st if s["cls"] == "robot")
        p = next(s for s in st if s["cls"] == "person")
        return capsule_separation(human_segments(p["keypoints"]), robot_segments(r["keypoints"])), p, r

    def annotate(scene, t):
        d, p, r = sep(scene, t)
        d0, _, r0 = sep(scene, t - h)
        d1, _, r1 = sep(scene, t + h)
        closing = -(d1 - d0) / (2 * h)
        tool = np.subtract(r1["keypoints"]["tool"], r0["keypoints"]["tool"]) / (2 * h)
        ttc = d / closing if closing > 0.01 else None
        return {"separation_m": round(d, 4), "closing_speed_m_s": round(closing, 4), "ttc_s": None if ttc is None else round(ttc, 4),
                "person_speed_m_s": round(p["speed"], 4), "tool_speed_m_s": round(float(np.linalg.norm(tool)), 4),
                "zone": "stop" if d < stop_m else "slow" if d < slow_m else "free"}
    return annotate


@register("cobot_safety_3d",
          "Realistic 3D work cell: 6-axis cobot and a person approaching, passing or stopping near it; 3D separation, TTC, zone.",
          classes=["robot", "person"],
          defaults=dict(width=320, height=240, duration=3.0, stop_m=0.5, slow_m=1.2, person_speed=(0.6, 1.6),
                        flicker_prob=0.4, shadows=True, realistic=True),
          extras=["separation_m", "closing_speed_m_s", "ttc_s", "person_speed_m_s", "tool_speed_m_s", "zone"],
          domain="human-robot collaboration safety (3D)")
def build_cobot(rng, width, height, duration, stop_m, slow_m, person_speed, flicker_prob, shadows, realistic):
    flicker = 100.0 if rng.random() < flicker_prob else 0.0
    ang = uniform(rng, -0.7, 0.7)          # camera in front of the cell (the fence is at the back, -z)
    dist = uniform(rng, 3.4, 4.6)
    spec = {
        "seed": int(rng.integers(1 << 30)),
        "camera": {"width": width, "height": height, "fov": uniform(rng, 50, 62),
                   "position": [dist * math.sin(ang), uniform(rng, 2.2, 3.2), dist * math.cos(ang)],
                   "target": [0.0, uniform(rng, 0.6, 1.0), 0.0], "shake": 0.0},
        "environment": {"type": "workcell", "zone_center": [0, 0], "zone_half": uniform(rng, 1.3, 1.8), "bench_dx": uniform(rng, 0.9, 1.4),
                        "fence_dz": uniform(rng, 2.3, 3.0), "floor_tint": [int(95 + 30 * rng.random()), int(100 + 30 * rng.random()), int(108 + 25 * rng.random())]},
        "lighting": {"ambient": uniform(rng, 0.3, 0.8), "key": uniform(rng, 0.8, 1.8), "flicker_hz": flicker,
                     "flicker_depth": uniform(rng, 0.03, 0.1), "lamps": _lamps(rng, flicker, 0.06, xs=(-2.5, 2.5), zs=(-1.5, 2.0))},
        "exposure": uniform(rng, 60, 160), "shadows": bool(shadows),
        "actors": [],
    }
    yaw = uniform(rng, -math.pi, math.pi)
    if realistic:   # real UR5e (MuJoCo Menagerie meshes and kinematics)
        spec["actors"].append({"id": 1, "kind": "ur5e", "cls": "robot", "name": "ur5e", "position": [0.0, 0.0], "yaw": yaw,
                               "params": {"pedestal": uniform(rng, 0.7, 0.85),
                                          "motion": {"center": [uniform(rng, -1, 1), -1.3, 1.7, -1.97, -1.57, 0.0],
                                                     "amp": [uniform(rng, 0.5, 1.3), uniform(rng, 0.2, 0.4), uniform(rng, 0.3, 0.55), 0.4, 0.5, 1.0],
                                                     "freq": [uniform(rng, 0.1, 0.3), uniform(rng, 0.15, 0.35), uniform(rng, 0.2, 0.4), 0.3, 0.2, 0.4],
                                                     "phase": [uniform(rng, 0, 6.28) for _ in range(6)], "grip_freq": uniform(rng, 0.2, 0.5)}}})
    else:
        spec["actors"].append({"id": 1, "kind": "robot", "cls": "robot", "name": "cobot", "position": [0.0, 0.0], "yaw": yaw,
                    "params": {"pedestal": uniform(rng, 0.6, 0.85), "scale": uniform(rng, 0.85, 1.1),
                               "motion": {"center": [uniform(rng, -1, 1), -0.6, 1.3, -0.7, 0.0, 0.0],
                                          "amp": [uniform(rng, 0.5, 1.4), uniform(rng, 0.2, 0.45), uniform(rng, 0.3, 0.6), 0.4, 0.6, 1.0],
                                          "freq": [uniform(rng, 0.1, 0.3), uniform(rng, 0.15, 0.35), uniform(rng, 0.2, 0.4), 0.3, 0.2, 0.4],
                                          "phase": [uniform(rng, 0, 6.28) for _ in range(6)]}}})
    beh = str(rng.choice(["approach_leave", "pass_by", "approach_stop", "work_at_bench"], p=[0.3, 0.25, 0.25, 0.2]))
    v = uniform(rng, *person_speed)
    a0 = uniform(rng, -0.25, math.pi + 0.25)   # enter from the open front and sides, never through the fence
    start = (4.0 * math.cos(a0), 4.0 * math.sin(a0))
    near_r = uniform(rng, 0.5, 1.5)
    an = a0 + uniform(rng, -0.4, 0.4)
    near = (near_r * math.cos(an), near_r * math.sin(an))
    if beh == "work_at_bench":
        # operator stands at the bench next to the robot, doing bench work (motion-capture clip)
        bx = spec["environment"]["bench_dx"]
        pos = [bx + uniform(rng, -0.4, 0.4), uniform(rng, 0.35, 0.6)]
        path = [[0.0, *pos], [duration + 60.0, *pos]]
    elif beh == "pass_by":
        a1 = math.pi - a0 + uniform(rng, -0.3, 0.3)     # leave on the other side, through the front
        end = (4.0 * math.cos(a1), 4.0 * math.sin(a1))
        mid = (uniform(rng, -0.8, 0.8), uniform(rng, 0.9, 2.0))
        T1 = math.dist(start, mid) / v; T2 = math.dist(mid, end) / v
        path = [[0.0, *start], [T1, *mid], [T1 + T2, *end]]
    else:
        T1 = math.dist(start, near) / v
        dwell = uniform(rng, 0.3, 1.0)
        path = [[0.0, *start], [T1, *near], [T1 + dwell, *near]]
        path.append([2 * T1 + dwell, *start] if beh == "approach_leave" else [T1 + 30.0, *near])
    if realistic and beh == "work_at_bench":
        spec["actors"].append(_avatar(rng, 2, "operator", behaviour="work", position=pos, yaw=math.pi))
    else:
        spec["actors"].append(_person(rng, 2, "operator", path, hardhat_prob=0.3, vest_prob=0.4, realistic=realistic,
                                      behaviour=str(rng.choice(["idle", "look"]))))
    return Scene3D(spec, duration=duration, name="cobot_safety_3d", annotator=_cobot_annotator_factory(stop_m, slow_m),
                   info={"zone_thresholds_m": {"stop": stop_m, "slow": slow_m}, "behaviour": beh, "note": "illustrative thresholds"})
