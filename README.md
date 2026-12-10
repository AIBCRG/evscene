# evscene

**Scenario-based synthetic event-camera datasets with ground-truth labels.**

[![tests](https://github.com/AIBCRG/evscene/actions/workflows/tests.yml/badge.svg)](https://github.com/AIBCRG/evscene/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![licence](https://img.shields.io/badge/licence-MIT-green)

Describe an application scenario (objects, motion, lighting, camera) and get event-camera
data back with **per-event labels** (which object caused each event, or whether it was noise),
**bounding boxes**, **object tracks with true velocities**, and **scenario-specific labels**
such as human–robot separation distance or time to collision.

Recording and annotating real event data is slow and expensive. Video-to-event converters
need existing video and give no object labels. evscene generates labelled data directly
from a scenario description, with domain randomisation, so you can train and test
detectors, trackers and safety functions before (or alongside) real recordings.

> **Status: v0.1 (development).** Part 1, *Scenes*, is complete, with a fast 2D backend and a
> realistic 3D backend (three.js). Calibration, benchmarks, an engineering planner and an agent
> interface follow (see [Roadmap](#roadmap)).

![3D work cell: colour render and simulated events with labels](docs/images/cobot_safety_3d.png)
*`cobot_safety_3d`: colour render (left) and the simulated event stream with instance boxes
(right). Separation, closing speed and time to collision are computed between 3D body capsules
and robot links, in metres.*

---

## Contents
- [Install](#install)
- [Quick start (command line)](#quick-start-command-line)
- [Quick start (Python)](#quick-start-python)
- [Scenario packs](#scenario-packs)
- [Realistic 3D scenes](#realistic-3d-scenes)
- [Describe your own scenario](#describe-your-own-scenario)
- [What you get: data and labels](#what-you-get-data-and-labels)
- [The sensor model](#the-sensor-model)
- [Performance](#performance)
- [Verification](#verification)
- [Roadmap](#roadmap)
- [Relation to other tools](#relation-to-other-tools)
- [Citing and licence](#citing-and-licence)

---

## Install

Requires Python 3.10 or newer.

```bash
git clone https://github.com/AIBCRG/evscene.git
cd evscene
pip install -e .            # add ".[dev]" for tests, ".[h5]" for HDF5 output
```

Dependencies: NumPy, SciPy, OpenCV (headless) and PyYAML.

## Quick start (command line)

```bash
# what is available
evscene list

# a 10-sample labelled dataset of batteries on a conveyor belt
evscene generate conveyor_sorting --n 10 --out data/conveyor --seed 0

# also write Prophesee .dat files, COCO boxes and intensity frames; randomise the sensor
evscene generate industrial_person --n 50 --out data/people --formats npz,dat,coco --frames --randomize-sensor

# change pack parameters
evscene generate cobot_safety --n 20 --out data/cobot --set duration=5 width=640 height=480

# watch one sample (slow-motion MP4 with boxes, intensity frames next to events)
evscene preview cobot_safety --out cobot.mp4 --seed 3

# simulate your own scene described in YAML
evscene scene examples/custom_scene.yaml --out data/custom
```

`python -m evscene ...` works the same if the `evscene` command is not on your PATH.

## Quick start (Python)

```python
import evscene
from evscene import packs
from evscene.simulate import simulate
from evscene.io import save_result

scene = packs.build("conveyor_sorting", seed=0, duration=2.0)
result = simulate(scene, sensor="evk4", fps=1000, label_hz=100)

ev = result.events                    # EventArray: x, y, t (µs), p, inst, cls, src
print(ev, result.labels["classes"])
batteries = ev[ev.cls == result.labels["class_ids"]["battery_cylinder"]]

save_result(result, "out/sample0", formats=("npz", "dat", "coco"))
```

See [`examples/`](examples/) for a complete custom scene in Python and in YAML.

## Scenario packs

| Pack | Domain | Classes | Scenario labels |
|---|---|---|---|
| `industrial_person` | Industrial safety | person, forklift | people_moving, people_total |
| `conveyor_sorting` | Recycling / inspection | battery_cylinder, battery_coin, battery_pouch, can, bottle_cap, plastic | batteries_in_view, items_in_view |
| `cobot_safety` | Human–robot collaboration | robot, person | separation_m, closing_speed_m_s, ttc_s, person_speed_m_s, tool_speed_m_s, zone |
| `shapes` | Tutorials, debugging | circle, rectangle, triangle | – |
| `industrial_person_3d` | Industrial safety, **3D** | person, forklift | people_moving, people_total, min_person_forklift_m |
| `cobot_safety_3d` | Human–robot collaboration, **3D** | robot, person | separation_m, closing_speed_m_s, ttc_s, person_speed_m_s, tool_speed_m_s, zone |

The 3D packs also record each person's 18 skeleton joints in 3D (in `state.keypoints.joints`),
and the cobot pack includes an operator doing bench work next to the UR5e.

Each pack randomises its scenario on every seed: object counts, sizes, speeds, paths,
contrast, textures, lighting level, 100 Hz flicker, camera vibration. Difficult cases
are included on purpose, for example workers who stop and become nearly invisible to an
event camera, or belt texture that produces events everywhere.

The cobot zone thresholds (0.5 m stop, 1.2 m slow-down by default) are illustrative and
configurable. They do not replace a speed-and-separation-monitoring calculation under
ISO 10218 / ISO/TS 15066.

**Writing a pack:** a pack is a function `build(rng, **params) -> Scene` decorated with
`@register(...)`. See [`evscene/packs/shapes.py`](evscene/packs/shapes.py) for a minimal one.

## Realistic 3D scenes

The `*_3d` packs use a three.js renderer driven from Python through headless Chrome. The
outputs are the same as for 2D scenes, so `simulate`, labels, file formats and previews work
unchanged.

- **People:** photo-textured Microsoft Rocketbox avatars (construction worker male and female,
  engineer) animated with **motion capture**: walking (male and female clips), idling, looking
  around and bench work. Root motion is removed and walk playback follows the distance actually
  travelled, so feet do not slide at any speed. Each person comes with **18 labelled skeleton
  joints** (head, neck, spine, pelvis, shoulders, elbows, hands, fingers, hips, knees, feet).
- **Robot:** the real **Universal Robots UR5e** (meshes and kinematic chain from MuJoCo Menagerie)
  on a pedestal, with a two-finger gripper.
- A fast procedural mode (`realistic=False`) uses code-built people and a UR-style arm instead,
  with no asset loading.
- **Vehicles:** forklift with mast, carriage, forks and optional load.
- **Environments:** warehouse aisle (racks, pallets, cardboard boxes, painted lanes, concrete
  floor) and robot work cell (hazard-taped zone, safety fence, workbench).
- **Light and camera:** shadows, ceiling lamps with 100 Hz mains flicker, perspective camera with vibration.
- **Exact labels:** every frame is rendered twice, a lit luminance pass and an unlit object-ID
  pass without anti-aliasing, so per-event labels are exact. Metric labels use true 3D positions.

![3D warehouse: colour render and simulated events](docs/images/industrial_person_3d.png)
*`industrial_person_3d`: a worker who has paused leaves almost no events, while slight camera
vibration makes the high-contrast racks fire: a typical hard case for event-based person detection.*

**Install**

```bash
pip install -e ".[3d]"
playwright install chromium          # or set EVSCENE_CHROME=/path/to/chrome
```

**Use**

```bash
evscene preview cobot_safety_3d --out cobot3d.mp4 --fps 500
evscene generate industrial_person_3d --n 20 --out data/warehouse3d --fps 500
```

```python
from evscene import packs
from evscene.simulate import simulate

scene = packs.build("cobot_safety_3d", seed=2)
png = scene.snapshot_png(1.5)                     # tone-mapped colour image of the scene
result = simulate(scene, "evk4", fps=500)
scene.close()
```

You can also write your own 3D spec (camera, environment, lighting, actors with floor paths):
see `evscene.render3d.Scene3D` and `evscene/packs/scenes3d.py`.

**Speed.** Rendering dominates. On a 2-core cloud machine with software OpenGL, at 320×240 and
500 frames/s: `industrial_person_3d` 2 s in about 60 s, `cobot_safety_3d` 3 s in about 110 s.
With a GPU, Chrome renders far faster. Lower `--fps` for quick previews (timestamps are still
interpolated between frames).

**Asset credits.** People and motion capture: Microsoft Rocketbox Avatar Library (MIT). Robot:
Universal Robots UR5e from MuJoCo Menagerie (BSD-3-Clause, © 2018 ROS Industrial Consortium).
three.js r170 (MIT). Licence texts are in `evscene/render3d/web/assets/`. Asset preparation follows
the RCSY single-workstation EVK4 testbed.

A native C++ backend (threepp) is planned for speed; the scene spec is designed for it.

## Describe your own scenario

In Python, combine a camera, background, lighting and objects with trajectories:

```python
from evscene.scene import Scene, Camera, Background, Lighting
from evscene.objects import Human, Circle, FlickerLight
from evscene.trajectory import Linear, Waypoints, Static

s = Scene(Camera(320, 240, shake_amp=0.5), Background(40, texture_amp=0.2),
          Lighting(gain=1.0, flicker_hz=100, flicker_depth=0.1), duration=2.0)
s.add(Human(height=90, trajectory=Waypoints([(0, -30, 220), (2, 350, 220)]), intensity=200))
s.add(Circle(10, cls="ball", trajectory=Linear(0, 60, 180, 30), intensity=300))
s.add(FlickerLight(5, freq=500, cls="beacon", trajectory=Static(280, 40)))
```

Or in YAML ([`examples/custom_scene.yaml`](examples/custom_scene.yaml)) and run
`evscene scene file.yaml --out dir`.

**Objects:** `Circle`, `Ellipse`, `Rect`, `Polygon`, `Battery` (cylinder or coin), `Human`
(side-view walker with gait), `PersonTopDown`, `Forklift`, `RobotArm` (articulated, Python
only), `FlickerLight` (frequency or on/off code), `ScrollingRegion` (conveyor belt, unlabelled).
Any object can carry a texture that moves with it.

**Trajectories:** `Static`, `Linear`, `Waypoints` (with pauses), `Circular`, `Oscillate`,
`FromFunction` (any callable). Velocity labels come from the trajectory automatically.

**Scene effects:** background texture and fixed structures, global lighting gain and drift,
mains flicker, camera vibration and pan, metric scale (`Camera.metres_per_pixel`).

## What you get: data and labels

Each sample folder contains:

| File | Content |
|---|---|
| `events.npz` | `x`, `y`, `t` (µs), `p` (1 ON / 0 OFF), `inst` (object instance), `cls` (class), `src` (0 signal, 1 shot noise, 2 hot pixel) |
| `labels.json` | classes; every 1/label_hz s: per object `bbox` [x0, y0, x1, y1], `area_px`, true `state` (x, y, vx, vy, angle, ...); scenario `extra` labels |
| `meta.json` | full scene description, sensor parameters, render rate, version: enough to regenerate |
| `events.dat` | optional Prophesee-style DAT (CD events) |
| `events.csv` / `events.h5` | optional |
| `coco.json` | optional COCO-style boxes, one image entry per label time, with track ids |
| `frames.npz` | optional tone-mapped intensity frames at label times (paired frame–event data) |

A dataset folder adds `dataset.json` (pack, parameters, per-sample seeds and sensor
settings) and a `README.md`. Details: [docs/FORMATS.md](docs/FORMATS.md).

**Per-event labels.** `inst` and `cls` come from the instance map of the rendered scene.
Events on trailing edges, which fire after the object has moved on (later in dark areas
because of the photoreceptor filter), get the label of the object that last covered the
pixel within `label_memory_s` (20 ms by default). On the test scenes more than 99.9 % of
signal events receive an object label.

## The sensor model

A vectorised dynamic-vision-sensor model in the style of ESIM and v2e:

- log intensity `ln(I + eps)`, optional photoreceptor low-pass with intensity-dependent cut-off;
- linear interpolation between rendered frames, one event per threshold crossing, timestamped at the crossing;
- per-pixel threshold mismatch, refractory period, leak, Poisson shot noise, hot pixels;
- presets `ideal`, `evk4`, `davis346`, `low_light` (rough, uncalibrated starting points),
  and `--randomize-sensor` to jitter parameters per sample.

Calibration of these parameters to a real camera is Part 2 of the roadmap.

## Performance

Measured on a 2-core cloud machine (Python 3.13, NumPy 2), 1000 Hz rendering, `evk4` preset:

| Pack | Resolution | Duration | Events | Wall time |
|---|---|---|---|---|
| shapes | 240×180 | 1 s | 179 k | 1.3 s |
| industrial_person | 320×240 | 2 s | 0.90 M | 5.0 s |
| conveyor_sorting | 320×240 | 2 s | 1.78 M | 7.1 s |
| cobot_safety | 320×240 | 3 s | 0.30 M | 5.8 s |

Lower `--fps` for speed (timestamps are still interpolated) or raise it for very fast motion and flicker.

## Verification

```bash
pip install -e ".[dev]"
pytest
```

40 tests, run on GitHub Actions for Python 3.10 and 3.13, plus a job with Chromium for the
3D renderer. They check the sensor against
analytic results (⌊Δ/θ⌋ events per log step at interpolated times, constant intervals
on a log ramp, contrast invariance, refractory period, mismatch statistics, shot-noise and
hot-pixel rates, low-pass delay in the dark, ON/OFF symmetry) and the pipeline (instance
maps and occlusion, labels inside boxes, boxes tracking the true position within 1.5 px,
noise marking, reproducibility from seeds, every pack, cobot label consistency, file round
trips, dataset regeneration, YAML scenes and the CLI). For the 3D backend they check
deterministic rendering (including motion-capture playback), exact ID passes, 18-joint avatar
skeletons, avatars staying on their paths, UR5e kinematics against the Menagerie link lengths,
3D segment distance against brute force, capsule separation, and both 3D packs.

## Roadmap

1. **Scenes** *(done, v0.1)*: scenario description, 2D and realistic 3D rendering, labelled datasets, packs.
2. **Calibrate**: fit sensor parameters to short recordings from a real camera; quantify the sim-to-real gap.
3. **Bench**: benchmark tasks (denoising, detection, tracking, flicker, time to collision) scored against ground truth, with baselines.
4. **Plan**: application planner for engineers: event rate, bandwidth, lens, lighting and settings for a scenario.
5. **Agent**: MCP server so AI agents can generate, query and analyse event data.

More packs are planned (search and rescue, agriculture, energy, healthcare).

## Relation to other tools

evscene generates labelled scenario data; it does not replace event-processing libraries.
Its outputs (NumPy, Prophesee-style `.dat`, HDF5) load into tools such as
[EventCV](https://arxiv.org/abs/2609.21330), Tonic or Metavision for filtering,
representations and learning. Video-to-event simulators such as v2e and ESIM convert
existing video or rendered sequences; evscene instead starts from a scenario description
and keeps ground truth for every event.

## Citing and licence

MIT licence. A `CITATION.cff` will be added with the first release.
