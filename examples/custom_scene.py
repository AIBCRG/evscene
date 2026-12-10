"""Build a scene in Python, including an articulated robot arm (not available in YAML).

Run:  python examples/custom_scene.py
"""
import math

from evscene.scene import Scene, Camera, Background, Lighting
from evscene.objects import RobotArm, Battery, ScrollingRegion
from evscene.trajectory import Static, Linear
from evscene.simulate import simulate
from evscene.io import save_result

s = Scene(Camera(320, 240, metres_per_pixel=0.003), Background(30), Lighting(gain=1.2), duration=2.0, name="pick_and_place")
s.add(ScrollingRegion(0, 140, 320, 220, vx=120, intensity=50, texture_amp=0.25))          # belt
s.add(RobotArm([90, 70], [lambda t: 0.8 * math.sin(2 * t), lambda t: 1.2 * math.sin(3 * t + 1)],
               width=14, trajectory=Static(160, 40, math.pi / 2), intensity=220))
for k in range(4):
    s.add(Battery(length=40, diameter=12, cls="battery", intensity=260,
                  trajectory=Linear(-30, 180, 120, 0, t0=0.45 * k, omega=0.3)))

res = simulate(s, "evk4")
print(res)
save_result(res, "out/pick_and_place", formats=("npz", "coco"))
