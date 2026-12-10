"""Conveyor sorting: batteries mixed with other waste on a moving belt, top-down view.

Targets battery detection for recycling: AA/AAA-type cylinders, coin cells and pouch
cells among cans, bottle caps and plastic pieces. The belt itself is textured and
moves, so a detector must separate object events from belt events.
"""
from __future__ import annotations

import math

from ..scene import Scene, Camera, Background, Lighting
from ..objects import Battery, Circle, Rect, Polygon, ScrollingRegion
from ..trajectory import Linear
from . import register, uniform

ITEM_CLASSES = ["battery_cylinder", "battery_coin", "battery_pouch", "can", "bottle_cap", "plastic"]
BATTERY_CLASSES = {"battery_cylinder", "battery_coin", "battery_pouch"}


def _batteries_in_view(scene, t):
    W = scene.camera.width
    vis = [o for o in scene.objects if o.labelled and o.visible(t) and 0 <= o.pose(t)[0] <= W]
    nb = sum(o.cls in BATTERY_CLASSES for o in vis)
    return {"batteries_in_view": nb, "items_in_view": len(vis)}


@register("conveyor_sorting",
          "Batteries (cylinder, coin, pouch) and other waste on a moving textured belt, top-down, with vibration.",
          classes=ITEM_CLASSES,
          defaults=dict(width=320, height=240, duration=2.0, belt_speed=(0.2, 0.8), items_per_second=(2, 6),
                        battery_fraction=0.4, metres_per_pixel=0.002, shake_prob=0.5),
          extras=["batteries_in_view", "items_in_view"], domain="recycling / industrial inspection")
def build(rng, width, height, duration, belt_speed, items_per_second, battery_fraction, metres_per_pixel, shake_prob):
    mpp = metres_per_pixel
    v = uniform(rng, *belt_speed) / mpp                       # belt speed in px/s
    y0, y1 = 0.12 * height, 0.88 * height
    bg = Background(uniform(rng, 15, 30), structures=[{"box": [0, 0, width, y0 - 4], "intensity": uniform(rng, 60, 90)},
                                                      {"box": [0, y1 + 4, width, height], "intensity": uniform(rng, 60, 90)}],
                    seed=int(rng.integers(1 << 30)))
    s = Scene(Camera(width, height, shake_amp=uniform(rng, 0.2, 0.8) if rng.random() < shake_prob else 0.0,
                     shake_hz=uniform(rng, 20, 60), metres_per_pixel=mpp),
              bg, Lighting(gain=uniform(rng, 0.6, 1.6), flicker_hz=100.0 if rng.random() < 0.3 else 0.0, flicker_depth=0.05),
              duration=duration, name="conveyor_sorting", annotator=_batteries_in_view,
              info={"class_groups": {"battery": sorted(BATTERY_CLASSES), "other": [c for c in ITEM_CLASSES if c not in BATTERY_CLASSES]},
                    "belt_speed_m_s": v * mpp})
    s.add(ScrollingRegion(0, y0, width, y1, vx=v, intensity=uniform(rng, 35, 60), texture_amp=uniform(rng, 0.1, 0.35),
                          texture_scale=uniform(rng, 3, 8), seed=int(rng.integers(1 << 30))))

    rate = uniform(rng, *items_per_second)
    t = uniform(rng, -1.0, 0.0) * (width / v)                  # start with items already on the belt
    k = 0
    while t < duration:
        is_bat = rng.random() < battery_fraction
        cls = rng.choice(sorted(BATTERY_CLASSES)) if is_bat else rng.choice([c for c in ITEM_CLASSES if c not in BATTERY_CLASSES])
        cls = str(cls)
        y = uniform(rng, y0 + 18, y1 - 18)
        drift = uniform(rng, -0.05, 0.05) * v
        tr = Linear(-40, y, v * uniform(rng, 0.95, 1.0), drift, angle=uniform(rng, 0, 2 * math.pi),
                    omega=uniform(rng, -0.8, 0.8), t0=t, t_start=t, t_end=t + (width + 80) / v)
        kw = dict(cls=cls, trajectory=tr, z=k, name=f"{cls}_{k}", seed=int(rng.integers(1 << 30)))
        mm = lambda metres: metres / mpp                          # metres -> pixels
        if cls == "battery_cylinder":
            o = Battery(length=mm(uniform(rng, 0.044, 0.05)), diameter=mm(uniform(rng, 0.010, 0.0145)),
                        intensity=uniform(rng, 150, 320), texture_amp=0.08, **kw)
        elif cls == "battery_coin":
            o = Battery(length=0, diameter=mm(uniform(rng, 0.016, 0.024)), coin=True, intensity=uniform(rng, 220, 380), **kw)
        elif cls == "battery_pouch":
            o = Rect(mm(uniform(rng, 0.05, 0.08)), mm(uniform(rng, 0.03, 0.05)), intensity=uniform(rng, 90, 200), texture_amp=0.05, **kw)
        elif cls == "can":
            o = Circle(mm(uniform(rng, 0.03, 0.033)), intensity=uniform(rng, 200, 400), texture_amp=0.25, **kw)
        elif cls == "bottle_cap":
            o = Circle(mm(uniform(rng, 0.014, 0.019)), intensity=uniform(rng, 5, 250), **kw)
        else:
            n = int(rng.integers(5, 9)); r0 = mm(uniform(rng, 0.015, 0.035))
            pts = [[r0 * uniform(rng, 0.5, 1.0) * math.cos(2 * math.pi * j / n), r0 * uniform(rng, 0.5, 1.0) * math.sin(2 * math.pi * j / n)] for j in range(n)]
            o = Polygon(pts, intensity=uniform(rng, 5, 260), texture_amp=uniform(rng, 0, 0.2), **kw)
        s.add(o)
        t += rng.exponential(1.0 / rate)
        k += 1
    return s
