"""Generate a labelled sample from a pack, inspect it and save a preview.

Run:  python examples/quickstart.py
"""
import numpy as np

from evscene import packs
from evscene.simulate import simulate
from evscene.io import save_result
from evscene.viz import save_preview_video

scene = packs.build("cobot_safety", seed=3, duration=3.0)
res = simulate(scene, sensor="evk4", fps=1000, label_hz=50, keep_frames=True)
ev = res.events

print(res)
print("events per class:", {c: int((ev.cls == i).sum()) for c, i in res.labels["class_ids"].items()})
print("noise events:", int((ev.src != 0).sum()))

closest = min(res.labels["frames"], key=lambda f: f["extra"]["separation_m"])
print(f"closest approach {closest['extra']['separation_m']:.2f} m at t = {closest['t_us'] / 1e6:.2f} s "
      f"(zone: {closest['extra']['zone']}, TTC: {closest['extra']['ttc_s']})")

save_result(res, "out/cobot_sample", formats=("npz", "coco", "frames"))
save_preview_video(res, "out/cobot_preview.mp4", speed=0.5)
print("saved out/cobot_sample and out/cobot_preview.mp4")
