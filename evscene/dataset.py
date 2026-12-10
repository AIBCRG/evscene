"""Generate datasets of many randomised scenario samples.

Layout::

    out_dir/
        dataset.json        pack, parameters, sensor settings, per-sample seeds and counts
        README.md           what the dataset is and how to load it
        sample_0000/        see evscene.io
        sample_0001/
        ...

Every sample is reproducible from ``dataset.json`` (pack, parameters, seed, sensor).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import __version__
from .io import save_result, write_json
from .packs import get_pack
from .sensor import PRESETS, make_config
from .simulate import simulate


def randomized_sensor(rng: np.random.Generator, base: str = "evk4", spread: float = 0.25, width=320, height=240):
    """Sensor settings jittered around a preset (domain randomisation of the camera)."""
    cfg = make_config(base, width=width, height=height)
    j = lambda v: float(v * np.exp(rng.normal(0, spread)))
    cfg.theta_on = j(cfg.theta_on); cfg.theta_off = j(cfg.theta_off)
    cfg.theta_sigma = j(cfg.theta_sigma) if cfg.theta_sigma else 0.0
    cfg.shot_rate = j(cfg.shot_rate) if cfg.shot_rate else 0.0
    cfg.refractory = j(cfg.refractory) if cfg.refractory else 0.0
    if cfg.cutoff_hz:
        cfg.cutoff_hz = j(cfg.cutoff_hz)
    cfg.seed = int(rng.integers(1 << 30))
    return cfg


_README = """# {pack} dataset (evscene {version})

Synthetic event-camera data generated with evscene from the `{pack}` scenario pack.
{description}

* samples: {n}
* resolution: {width} x {height}, duration {duration} s per sample
* classes: {classes}
* scenario labels: {extras}
* sensor: {sensor}

## Load in Python

```python
import numpy as np, json
ev = np.load("sample_0000/events.npz")        # x, y, t (microseconds), p (1 ON / 0 OFF), inst, cls, src
labels = json.load(open("sample_0000/labels.json"))
for frame in labels["frames"]:                # every 1/label_hz seconds
    for obj in frame["objects"]:
        print(frame["t_us"], obj["class"], obj["bbox"], obj["state"])
```

`inst` / `cls` give the object instance and class that caused each event (0 = background,
-1 = noise); `src` is 0 for signal, 1 for shot noise, 2 for hot pixels.

Synthetic data: timing, noise and appearance follow a simplified sensor model, not a specific
calibrated camera. Regenerate any sample from `dataset.json` (pack, params, seed, sensor).
"""


def generate_dataset(pack: str, n: int, out_dir, seed: int = 0, params: dict | None = None, sensor: str = "evk4",
                     randomize_sensor: bool = False, fps: float = 1000.0, label_hz: float = 100.0,
                     formats=("npz",), keep_frames: bool = False, verbose: bool = True) -> Path:
    p = get_pack(pack)
    params = params or {}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    master = np.random.default_rng(seed)
    index = {"evscene_version": __version__, "pack": pack, "description": p.description, "domain": p.domain,
             "params": {**p.defaults, **params}, "sensor_preset": sensor, "randomize_sensor": randomize_sensor,
             "fps": fps, "label_hz": label_hz, "master_seed": seed, "classes": p.classes, "extras": p.extras, "samples": []}
    if keep_frames:
        formats = tuple(set(formats) | {"frames"})
    t_all = time.time()
    for i in range(n):
        s_seed = int(master.integers(1 << 30))
        scene = p.build(s_seed, **params)
        W, H = scene.camera.width, scene.camera.height
        cfg = randomized_sensor(np.random.default_rng(s_seed + 1), sensor, width=W, height=H) if randomize_sensor \
            else make_config(sensor, width=W, height=H, seed=s_seed + 1)
        try:
            res = simulate(scene, cfg, fps=fps, label_hz=label_hz, keep_frames=keep_frames)
        finally:
            if hasattr(scene, "close"):        # 3D scenes hold a browser
                scene.close()
        name = f"sample_{i:04d}"
        save_result(res, out / name, formats)
        index["samples"].append({"name": name, "seed": s_seed, "n_events": res.meta["n_events"],
                                 "n_signal": res.meta["n_signal"], "sensor": cfg.to_dict(),
                                 "behaviour": scene.info.get("behaviour")})
        if verbose:
            print(f"[{i + 1}/{n}] {name}: {res.meta['n_events']:,} events, {res.meta['wall_time_s']:.1f} s")
    index["wall_time_s"] = round(time.time() - t_all, 2)
    write_json(out / "dataset.json", index)
    p0 = index["params"]
    (out / "README.md").write_text(_README.format(pack=pack, version=__version__, description=p.description, n=n,
                                                  width=p0.get("width"), height=p0.get("height"), duration=p0.get("duration"),
                                                  classes=", ".join(p.classes), extras=", ".join(p.extras) or "none",
                                                  sensor=f"{sensor}{' (randomised)' if randomize_sensor else ''}"))
    return out
