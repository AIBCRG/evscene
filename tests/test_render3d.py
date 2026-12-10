"""3D backend: geometry for metric labels (always) and three.js rendering (when a browser is available)."""
import math

import numpy as np
import pytest

from evscene.packs.geometry import segment_distance, capsule_separation


# ---------------------------------------------------------------- geometry
def test_segment_distance_cases():
    assert math.isclose(segment_distance([0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]), 1.0)           # parallel
    assert math.isclose(segment_distance([0, 0, 0], [1, 0, 0], [0.5, -1, 1], [0.5, 1, 1]), 1.0)      # crossing above
    assert math.isclose(segment_distance([0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]), 1.0)           # collinear gap
    assert math.isclose(segment_distance([0, 0, 0], [0, 0, 0], [0, 3, 4], [0, 3, 4]), 5.0)           # points
    assert segment_distance([0, 0, 0], [2, 0, 0], [1, -1, 0], [1, 1, 0]) < 1e-12                       # intersecting


def test_segment_distance_matches_brute_force():
    rng = np.random.default_rng(0)
    u = np.linspace(0, 1, 201)
    for _ in range(30):
        p1, q1, p2, q2 = rng.normal(size=(4, 3))
        A = p1 + np.outer(u, q1 - p1); B = p2 + np.outer(u, q2 - p2)
        brute = np.min(np.linalg.norm(A[:, None] - B[None], axis=2))
        assert segment_distance(p1, q1, p2, q2) <= brute + 1e-9 and brute - segment_distance(p1, q1, p2, q2) < 0.02


def test_capsule_separation():
    a = [([0, 0, 0], [0, 1, 0], 0.2)]
    b = [([1, 0, 0], [1, 1, 0], 0.3)]
    assert math.isclose(capsule_separation(a, b), 0.5)
    c = [([0.3, 0, 0], [0.3, 1, 0], 0.2)]
    assert capsule_separation(a, c) == 0.0


# ---------------------------------------------------------------- renderer
render3d = pytest.importorskip("evscene.render3d")
if not render3d.available():
    pytest.skip("no Chromium/Playwright for the 3D renderer", allow_module_level=True)

from evscene import packs  # noqa: E402
from evscene.render3d import Scene3D  # noqa: E402
from evscene.simulate import simulate  # noqa: E402

SPEC = {"seed": 1, "shadows": True,
        "camera": {"width": 96, "height": 72, "fov": 55, "position": [0, 2.0, 6], "target": [0, 1.0, 0]},
        "environment": {"type": "warehouse"}, "lighting": {"ambient": 0.6, "key": 1.2},
        "actors": [{"id": 1, "kind": "human", "cls": "person", "path": [[0, -2, 0], [2, 2, 0]]},
                   {"id": 7, "kind": "robot", "cls": "robot", "position": [2.5, -1.0]}]}


@pytest.fixture(scope="module")
def scene():
    s = Scene3D(SPEC, duration=0.2)
    yield s
    s.close()


def test_render_is_deterministic_and_ids_are_exact(scene):
    l1, i1 = scene.renderer.render_many([0.7])
    l2, i2 = scene.renderer.render_many([0.7])
    assert np.array_equal(l1, l2) and np.array_equal(i1, i2)
    assert set(np.unique(i1)) <= {0, 1, 7} and (i1 == 1).sum() > 20 and (i1 == 7).sum() > 20
    img, inst, cls = scene.render(0.7)
    assert np.all(cls[inst == 7] == scene.class_id("robot"))
    assert img.dtype == np.float32 and img.min() >= 0


def test_states_give_world_and_image_positions(scene):
    st = {s["id"]: s for s in scene.states(1.0)}
    assert abs(st[1]["world"][0] - 0.0) < 1e-6 and abs(st[1]["speed"] - 2.0) < 1e-6
    assert set(st[7]["keypoints"]) >= {"base", "shoulder", "elbow", "wrist", "tool"}
    x, y = st[1]["image"]
    assert 0 <= x < 96 and 0 <= y < 72


def test_simulation_labels_people(scene):
    r = simulate(scene, "ideal", fps=100, label_hz=20)
    sig = r.events.src == 0
    assert len(r.events) > 50 and (r.events.inst[sig] > 0).mean() > 0.8


@pytest.mark.parametrize("name", ["industrial_person_3d", "cobot_safety_3d"])
def test_3d_packs(name):
    p = packs.get_pack(name)
    sc = p.build(seed=3, width=96, height=72, duration=0.2, flicker_prob=0.0, shadows=False)
    try:
        r = simulate(sc, "evk4", fps=100, label_hz=20)
    finally:
        sc.close()
    assert len(r.events) > 0
    for key in p.extras:
        assert key in r.labels["frames"][-1]["extra"]
    if name == "cobot_safety_3d":
        stop, slow = 0.5, 1.2
        for f in r.labels["frames"]:
            x = f["extra"]; d = x["separation_m"]
            assert x["zone"] == ("stop" if d < stop else "slow" if d < slow else "free")


# ------------------------------------------------- realistic assets (Rocketbox avatars, UR5e)
REAL = {"seed": 2, "shadows": False,
        "camera": {"width": 96, "height": 72, "fov": 55, "position": [2.5, 1.9, 4.5], "target": [0, 1.0, 0]},
        "environment": {"type": "workcell"},
        "actors": [{"id": 1, "kind": "ur5e", "cls": "robot", "position": [0, 0], "params": {"pedestal": 0.75}},
                   {"id": 2, "kind": "avatar", "cls": "person", "params": {"avatar": "Construction_Female_01"},
                    "path": [[0, -2, 1.5], [3, 2, 1.5]]},
                   {"id": 3, "kind": "avatar", "cls": "person", "params": {"avatar": "Business_Male_01", "behaviour": "work"},
                    "position": [1.3, -0.8], "yaw": 3.0}]}


@pytest.fixture(scope="module")
def real_scene():
    s = Scene3D(REAL, duration=0.2)
    yield s
    s.close()


def test_avatars_have_18_joints_and_exact_ids(real_scene):
    l1, i1 = real_scene.renderer.render_many([1.0])
    l2, i2 = real_scene.renderer.render_many([1.0])
    assert np.array_equal(l1, l2) and np.array_equal(i1, i2)          # mocap playback is deterministic
    assert set(np.unique(i1)) <= {0, 1, 2, 3} and all((i1 == k).sum() > 10 for k in (1, 2, 3))
    st = {s["id"]: s for s in real_scene.states(1.0)}
    for k in (2, 3):
        J = st[k]["keypoints"]["joints"]
        assert len(J) == 18
        assert 1.3 < J["Head"][1] < 2.0 and J["L_Foot"][1] < 0.25      # standing upright, feet on the floor


def test_walking_avatar_follows_its_path(real_scene):
    st = {s["id"]: s for s in real_scene.states(1.5)}
    assert abs(st[2]["world"][0] - 0.0) < 1e-6 and abs(st[2]["speed"] - 4 / 3) < 1e-6
    pel = st[2]["keypoints"]["pelvis"]
    assert abs(pel[0] - 0.0) < 0.3 and abs(pel[2] - 1.5) < 0.3          # body stays on the path (root motion removed)


def test_ur5e_kinematics_match_menagerie_link_lengths(real_scene):
    for t in (0.0, 0.7, 2.3):
        kp = {s["id"]: s for s in real_scene.states(t)}[1]["keypoints"]
        d = lambda a, b: float(np.linalg.norm(np.subtract(kp[a], kp[b])))
        assert abs(d("base", "shoulder") - math.hypot(0.163, 0.138)) < 1e-4
        assert abs(d("shoulder", "elbow") - math.hypot(0.131, 0.425)) < 1e-4
        assert abs(d("elbow", "wrist") - 0.392) < 1e-4
        assert abs(kp["base"][1] - 0.75) < 1e-6                         # on top of the pedestal
