"""Industrial person detection: workers and forklifts in a warehouse aisle, side view.

Realistic difficulties included on purpose:
* workers stop and stand still (an event camera then sees almost nothing),
* people at different depths (scale), dark and bright clothing,
* fluorescent flicker at 100 Hz and camera vibration,
* a forklift crossing that partially occludes workers.
"""
from __future__ import annotations

import math

from ..scene import Scene, Camera, Background, Lighting
from ..objects import Human, Forklift, Rect
from ..trajectory import Waypoints, Linear
from . import register, uniform


def _walk_path(rng, width, y_feet, speed_px, duration, allow_stops):
    """Waypoints crossing the image, optionally with a standing pause."""
    left_to_right = rng.random() < 0.5
    margin = 0.15 * width
    x0 = -margin if left_to_right else width + margin
    x1 = width + margin if left_to_right else -margin
    t0 = uniform(rng, -0.3 * duration, 0.3 * duration)
    dist = abs(x1 - x0)
    T = dist / speed_px
    if allow_stops and rng.random() < 0.5:
        stop_at = uniform(rng, 0.3, 0.7)
        pause = uniform(rng, 0.2, 0.6) * duration
        xs = x0 + (x1 - x0) * stop_at
        pts = [(t0, x0, y_feet), (t0 + T * stop_at, xs, y_feet), (t0 + T * stop_at + pause, xs, y_feet), (t0 + T + pause, x1, y_feet)]
    else:
        pts = [(t0, x0, y_feet), (t0 + T, x1, y_feet)]
    return Waypoints(pts)


def _people_moving(scene, t):
    moving = 0
    for o in scene.objects:
        if o.cls == "person":
            vx, vy = o.velocity(t)
            moving += int(math.hypot(vx, vy) > 5)
    return {"people_moving": moving, "people_total": sum(o.cls == "person" for o in scene.objects)}


@register("industrial_person",
          "Workers (some pausing) and a forklift in a warehouse aisle, side view, with flicker and vibration.",
          classes=["person", "forklift"],
          defaults=dict(width=320, height=240, duration=2.0, max_people=3, forklift_prob=0.6, allow_stops=True,
                        flicker_prob=0.5, shake_prob=0.3),
          extras=["people_moving", "people_total"], domain="industrial safety")
def build(rng, width, height, duration, max_people, forklift_prob, allow_stops, flicker_prob, shake_prob):
    floor_y = 0.62 * height
    structures = []
    # shelving racks along the back wall
    x = uniform(rng, -20, 10)
    while x < width:
        w = uniform(rng, 40, 70)
        structures.append({"box": [x, 0.12 * height, x + w, floor_y], "intensity": uniform(rng, 25, 45)})
        for k in range(1, 4):
            yy = 0.12 * height + k * (floor_y - 0.12 * height) / 4
            structures.append({"box": [x, yy - 2, x + w, yy + 2], "intensity": uniform(rng, 70, 110)})
        x += w + uniform(rng, 6, 20)
    structures.append({"box": [0, floor_y, width, height], "intensity": uniform(rng, 45, 70)})
    bg = Background(uniform(rng, 30, 50), gradient=0.2, texture_amp=uniform(rng, 0.05, 0.2), structures=structures,
                    seed=int(rng.integers(1 << 30)))
    light = Lighting(gain=uniform(rng, 0.5, 2.0),
                     flicker_hz=100.0 if rng.random() < flicker_prob else 0.0, flicker_depth=uniform(rng, 0.03, 0.15))
    cam = Camera(width, height, shake_amp=uniform(rng, 0.2, 1.0) if rng.random() < shake_prob else 0.0,
                 shake_hz=uniform(rng, 8, 25), metres_per_pixel=None)
    s = Scene(cam, bg, light, duration=duration, name="industrial_person", annotator=_people_moving)

    n = int(rng.integers(1, max_people + 1))
    for i in range(n):
        y_feet = uniform(rng, floor_y + 0.08 * height, height - 4)
        depth = (y_feet - floor_y) / (height - floor_y)          # 0 far ... 1 near
        h_px = (0.32 + 0.3 * depth) * height
        mpp = 1.75 / h_px                                           # metres per pixel at that depth
        speed = uniform(rng, 0.7, 1.6) / mpp
        dark = rng.random() < 0.5
        s.add(Human(height=h_px, cls="person", trajectory=_walk_path(rng, width, y_feet, speed, duration, allow_stops),
                    intensity=uniform(rng, 4, 15) if dark else uniform(rng, 120, 260), texture_amp=uniform(rng, 0.0, 0.3),
                    z=int(10 + depth * 10), name=f"worker{i + 1}", seed=int(rng.integers(1 << 30))))

    if rng.random() < forklift_prob:
        y = uniform(rng, floor_y + 0.15 * height, height - 2)
        depth = (y - floor_y) / (height - floor_y)
        L = (0.3 + 0.25 * depth) * width
        mpp = 2.5 / L
        v = uniform(rng, 1.5, 3.0) / mpp * (1 if rng.random() < 0.5 else -1)
        x0 = -L if v > 0 else width + L
        s.add(Forklift(length=L, flip=v < 0, trajectory=Linear(x0, y, v, 0, t0=uniform(rng, -0.2, 0.4) * duration),
                       intensity=uniform(rng, 150, 250), texture_amp=0.1, z=int(10 + depth * 10), name="forklift",
                       seed=int(rng.integers(1 << 30))))
    return s
