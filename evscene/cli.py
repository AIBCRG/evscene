"""Command-line interface.

    evscene list
    evscene generate conveyor_sorting --n 10 --out data/conveyor --seed 0
    evscene preview cobot_safety --out cobot.mp4 --seed 3
    evscene scene my_scene.yaml --out data/custom
"""
from __future__ import annotations

import argparse
import json
import sys


def _params(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main(argv=None):
    from . import __version__
    from .packs import list_packs, get_pack
    from .sensor import PRESETS

    ap = argparse.ArgumentParser(prog="evscene", description="Scenario-based synthetic event-camera datasets.")
    ap.add_argument("--version", action="version", version=f"evscene {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list scenario packs and sensor presets")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--sensor", default="evk4", choices=sorted(PRESETS))
    common.add_argument("--fps", type=float, default=1000.0, help="render rate (Hz)")
    common.add_argument("--label-hz", type=float, default=100.0)
    common.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override pack parameters, e.g. duration=3 width=640")

    g = sub.add_parser("generate", parents=[common], help="generate a dataset from a pack")
    g.add_argument("pack")
    g.add_argument("--n", type=int, default=10)
    g.add_argument("--out", required=True)
    g.add_argument("--formats", default="npz,coco", help="comma list of npz,dat,csv,h5,coco,frames")
    g.add_argument("--frames", action="store_true", help="also save tone-mapped intensity frames")
    g.add_argument("--randomize-sensor", action="store_true")

    pv = sub.add_parser("preview", parents=[common], help="render an MP4 preview of one pack sample")
    pv.add_argument("pack")
    pv.add_argument("--out", required=True)
    pv.add_argument("--speed", type=float, default=0.25)
    pv.add_argument("--window-ms", type=float, default=10.0)
    pv.add_argument("--mode", default="polarity", choices=["polarity", "class", "noise"])

    sc = sub.add_parser("scene", parents=[common], help="simulate a scene described in a YAML file")
    sc.add_argument("yaml")
    sc.add_argument("--out", required=True)
    sc.add_argument("--formats", default="npz,coco")

    a = ap.parse_args(argv)

    if a.cmd == "list":
        print("Scenario packs:")
        for p in list_packs():
            print(f"  {p.name:<20} {p.description}")
            print(f"  {'':<20} classes: {', '.join(p.classes)}" + (f" | labels: {', '.join(p.extras)}" if p.extras else ""))
        print("\nSensor presets:", ", ".join(sorted(PRESETS)))
        return 0

    if a.cmd == "generate":
        from .dataset import generate_dataset
        out = generate_dataset(a.pack, a.n, a.out, seed=a.seed, params=_params(a.set), sensor=a.sensor,
                               randomize_sensor=a.randomize_sensor, fps=a.fps, label_hz=a.label_hz,
                               formats=tuple(f for f in a.formats.split(",") if f), keep_frames=a.frames)
        print(f"dataset written to {out}")
        return 0

    if a.cmd == "preview":
        from .simulate import simulate
        from .viz import save_preview_video
        scene = get_pack(a.pack).build(a.seed, **_params(a.set))
        try:
            res = simulate(scene, a.sensor, fps=a.fps, label_hz=a.label_hz, keep_frames=True)
        finally:
            if hasattr(scene, "close"):
                scene.close()
        save_preview_video(res, a.out, window_ms=a.window_ms, speed=a.speed, mode=a.mode)
        print(f"{res.meta['n_events']:,} events; preview written to {a.out}")
        return 0

    if a.cmd == "scene":
        from .scene import Scene
        from .simulate import simulate
        from .io import save_result
        scene = Scene.from_yaml(a.yaml)
        res = simulate(scene, a.sensor, fps=a.fps, label_hz=a.label_hz, seed=a.seed)
        save_result(res, a.out, tuple(a.formats.split(",")))
        print(f"{res.meta['n_events']:,} events written to {a.out}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
