"""Scene rendering, trajectories, labelling, packs, file formats and dataset generation."""
import json
import math

import numpy as np
import pytest

from evscene import packs
from evscene.cli import main as cli_main
from evscene.dataset import generate_dataset
from evscene.io import save_result, load_sample, load_events_dat, to_coco
from evscene.objects import Circle, Rect, ScrollingRegion
from evscene.scene import Scene, Camera, Background, Lighting
from evscene.simulate import simulate
from evscene.trajectory import Linear, Waypoints, Circular, Static


# ------------------------------------------------------------- trajectories
def test_trajectories_pose_and_velocity():
    lin = Linear(10, 20, 30, -40)
    assert lin.pose(2.0)[:2] == (70, -60)
    assert np.allclose(lin.velocity(1.0), (30, -40))
    wp = Waypoints([(0, 0, 0), (1, 10, 0), (2, 10, 20)])
    assert wp.pose(0.5)[:2] == (5.0, 0.0) and wp.pose(1.5)[:2] == (10.0, 10.0) and wp.pose(9)[:2] == (10.0, 20.0)
    c = Circular(0, 0, 5, 2.0)
    assert abs(math.hypot(*c.velocity(0.3)) - 10.0) < 1e-3
    with pytest.raises(ValueError):
        Waypoints([(0, 0, 0), (0, 1, 1)])


# ---------------------------------------------------------------- rendering
def test_render_instance_and_class_maps_with_occlusion():
    s = Scene(Camera(100, 80), Background(50))
    s.add(Circle(10, cls="a", trajectory=Static(40, 40), intensity=200, z=0))
    s.add(Rect(20, 20, cls="b", trajectory=Static(50, 40), intensity=5, z=1))
    s.add(ScrollingRegion(0, 0, 10, 80))                         # unlabelled, below everything
    img, inst, cls = s.render(0.0)
    area_a = (inst == 1).sum()
    assert 150 < area_a < math.pi * 11 ** 2                      # circle partly hidden by the square
    assert inst[40, 50] == 2 and cls[40, 50] == s.class_id("b")  # square in front
    assert inst[40, 33] == 1 and img[40, 33] > 150
    assert (inst[:, :5] == 0).all()                              # unlabelled belt never labelled
    assert s.classes == ["a", "b"]


def test_lighting_and_camera_shift():
    s = Scene(Camera(60, 40, pan_vx=10.0), Background(50), Lighting(gain=2.0))
    s.add(Circle(4, cls="a", trajectory=Static(20, 20)))
    img0, inst0, _ = s.render(0.0)
    img1, inst1, _ = s.render(1.0)
    assert abs(img0[2, 2] - 100.0) < 1e-3
    c0 = np.argwhere(inst0 == 1).mean(0); c1 = np.argwhere(inst1 == 1).mean(0)
    assert abs((c1[1] - c0[1]) - 10.0) < 0.6


# --------------------------------------------------------------- simulation
def _moving_disc_scene(duration=0.4):
    s = Scene(Camera(120, 90), Background(40, texture_amp=0.2), duration=duration)
    s.add(Circle(8, cls="disc", trajectory=Linear(20, 45, 150, 0), intensity=220))
    return s


def test_static_scene_ideal_sensor_gives_no_events():
    s = Scene(Camera(80, 60), Background(40, texture_amp=0.3), duration=0.2)
    s.add(Circle(8, cls="disc", trajectory=Static(30, 30)))
    assert len(simulate(s, "ideal").events) == 0


def test_every_signal_event_is_labelled_and_inside_its_box():
    r = simulate(_moving_disc_scene(), "ideal")
    e = r.events
    assert len(e) > 1000 and e.is_sorted()
    assert np.all(e.inst == 1) and np.all(e.cls == 1)
    frames = {f["t_us"]: f for f in r.labels["frames"]}
    ts = np.array(sorted(frames))
    for i in np.linspace(0, len(e) - 1, 400).astype(int):
        b = frames[ts[np.argmin(np.abs(ts - e.t[i]))]]["objects"][0]["bbox"]
        assert b[0] - 3 <= e.x[i] < b[2] + 3 and b[1] - 3 <= e.y[i] < b[3] + 3


def test_boxes_and_states_track_true_motion():
    r = simulate(_moving_disc_scene(), "ideal", label_hz=50)
    for f in r.labels["frames"][1:]:
        o = f["objects"][0]
        t = f["t_us"] / 1e6
        cx = (o["bbox"][0] + o["bbox"][2] - 1) / 2
        assert abs(cx - (20 + 150 * t)) < 1.5
        assert abs(o["state"]["vx"] - 150) < 1e-3


def test_noise_events_are_marked():
    r = simulate(_moving_disc_scene(), "low_light")
    e = r.events
    noise = e.src != 0
    assert noise.any() and np.all(e.inst[noise] == -1) and np.all(e.cls[noise] == -1)


def test_simulation_is_reproducible():
    a = simulate(_moving_disc_scene(), "evk4", seed=5).events.data
    b = simulate(_moving_disc_scene(), "evk4", seed=5).events.data
    c = simulate(_moving_disc_scene(), "evk4", seed=6).events.data
    assert np.array_equal(a, b) and not np.array_equal(a, c)


# --------------------------------------------------------------------- packs
@pytest.mark.parametrize("name", [p.name for p in packs.list_packs() if not p.name.endswith("_3d")])  # 3D packs: test_render3d.py
def test_each_pack_builds_simulates_and_labels(name):
    p = packs.get_pack(name)
    scene = p.build(seed=1, width=160, height=120, duration=0.4)
    assert scene.to_dict() == p.build(seed=1, width=160, height=120, duration=0.4).to_dict()
    assert scene.to_dict() != p.build(seed=2, width=160, height=120, duration=0.4).to_dict()
    r = simulate(scene, "evk4", fps=500, label_hz=50)
    assert len(r.events) > 0
    assert set(r.labels["classes"]) <= set(p.classes)
    assert (r.events.inst > 0).any()
    for key in p.extras:
        assert key in r.labels["frames"][-1]["extra"]


def test_cobot_safety_labels_are_consistent():
    scene = packs.build("cobot_safety", seed=4, duration=2.0)
    r = simulate(scene, "ideal", fps=200, label_hz=20)
    stop, slow = scene.info["zone_thresholds_m"]["stop"], scene.info["zone_thresholds_m"]["slow"]
    for f in r.labels["frames"]:
        x = f["extra"]
        d = x["separation_m"]
        assert x["zone"] == ("stop" if d < stop else "slow" if d < slow else "free")
        if x["ttc_s"] is not None:
            assert x["closing_speed_m_s"] > 0 and math.isclose(x["ttc_s"], d / x["closing_speed_m_s"], rel_tol=0.01, abs_tol=1e-2)  # stored values are rounded


# ----------------------------------------------------------------------- io
def test_save_load_round_trips(tmp_path):
    r = simulate(_moving_disc_scene(0.2), "evk4", keep_frames=True)
    out = save_result(r, tmp_path / "s", formats=("npz", "dat", "csv", "coco", "frames"))
    ev, labels, meta = load_sample(out)
    assert np.array_equal(ev.data, r.events.data) and ev.width == 120 and ev.height == 90
    dat = load_events_dat(out / "events.dat")
    for k in "xytp":
        assert np.array_equal(dat.data[k], r.events.data[k])
    rows = np.loadtxt(out / "events.csv", delimiter=",", skiprows=1)
    assert rows.shape == (len(r.events), 7)
    coco = json.load(open(out / "coco.json"))
    assert coco["categories"][0]["name"] == "disc" and len(coco["images"]) == len(labels["frames"])
    assert np.load(out / "frames.npz")["frames"].shape[1:] == (90, 120)
    json.loads((out / "meta.json").read_text())                  # strict JSON (no NaN / Infinity)
    assert "Infinity" not in (out / "meta.json").read_text()


def test_dataset_generation_is_reproducible(tmp_path):
    out = generate_dataset("shapes", 2, tmp_path / "d", seed=3, params={"duration": 0.2}, verbose=False)
    idx = json.load(open(out / "dataset.json"))
    assert len(idx["samples"]) == 2 and (out / "README.md").exists()
    s0 = idx["samples"][0]
    scene = packs.build("shapes", s0["seed"], duration=0.2)
    from evscene.sensor import SensorConfig
    again = simulate(scene, SensorConfig(**s0["sensor"]), fps=idx["fps"], label_hz=idx["label_hz"])
    ev, _, _ = load_sample(out / "sample_0000")
    assert np.array_equal(ev.data, again.events.data)


def test_yaml_scene_and_cli(tmp_path):
    yml = tmp_path / "scene.yaml"
    yml.write_text("""
name: custom
duration: 0.2
camera: {width: 80, height: 60}
background: {intensity: 40}
objects:
  - type: circle
    radius: 6
    cls: ball
    intensity: 200
    trajectory: {type: linear, x0: 10, y0: 30, vx: 200, vy: 0}
""")
    assert cli_main(["scene", str(yml), "--out", str(tmp_path / "o"), "--sensor", "ideal"]) == 0
    ev, labels, _ = load_sample(tmp_path / "o")
    assert len(ev) > 0 and labels["classes"] == ["ball"]
    assert cli_main(["list"]) == 0
