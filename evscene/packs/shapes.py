"""Moving shapes: a small, fast pack for tutorials, tests and algorithm debugging."""
from __future__ import annotations

import math

from ..scene import Scene, Camera, Background, Lighting
from ..objects import Circle, Rect, Ellipse, Polygon
from ..trajectory import Linear, Circular, Oscillate
from . import register, uniform


@register("shapes", "Random circles, rectangles and triangles moving over a textured background.",
          classes=["circle", "rectangle", "triangle"],
          defaults=dict(width=240, height=180, duration=1.0, n_objects=4),
          domain="generic / tutorials")
def build(rng, width, height, duration, n_objects):
    s = Scene(Camera(width, height), Background(uniform(rng, 30, 80), gradient=uniform(rng, -0.2, 0.2),
                                                texture_amp=uniform(rng, 0.0, 0.3), seed=int(rng.integers(1 << 30))),
              Lighting(gain=uniform(rng, 0.6, 1.5)), duration=duration, name="shapes")
    for i in range(n_objects):
        kind = rng.choice(["circle", "rectangle", "triangle"])
        size = uniform(rng, 0.06, 0.14) * min(width, height)
        bright = rng.random() < 0.5
        inten = uniform(rng, 150, 300) if bright else uniform(rng, 3, 20)
        m = rng.integers(3)
        if m == 0:
            ang = uniform(rng, 0, 2 * math.pi); sp = uniform(rng, 40, 250)
            tr = Linear(uniform(rng, 0.1, 0.9) * width, uniform(rng, 0.1, 0.9) * height,
                        sp * math.cos(ang), sp * math.sin(ang), omega=uniform(rng, -3, 3))
        elif m == 1:
            tr = Circular(uniform(rng, 0.3, 0.7) * width, uniform(rng, 0.3, 0.7) * height,
                          uniform(rng, 0.1, 0.3) * min(width, height), uniform(rng, -6, 6), uniform(rng, 0, 6.28), spin=True)
        else:
            tr = Oscillate(uniform(rng, 0.2, 0.8) * width, uniform(rng, 0.2, 0.8) * height,
                           uniform(rng, 10, 60), uniform(rng, 0, 40), uniform(rng, 0.5, 3))
        kw = dict(cls=str(kind), trajectory=tr, intensity=inten, texture_amp=uniform(rng, 0, 0.3), z=i,
                  seed=int(rng.integers(1 << 30)))
        if kind == "circle":
            s.add(Circle(size / 2, **kw))
        elif kind == "rectangle":
            s.add(Rect(size * uniform(rng, 0.7, 1.6), size * uniform(rng, 0.5, 1.0), **kw))
        else:
            s.add(Polygon([[0, -size / 1.6], [size / 1.8, size / 2.2], [-size / 1.8, size / 2.2]], **kw))
    return s
