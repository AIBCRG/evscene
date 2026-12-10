# Changelog

## [0.1.0.dev0] - unreleased
### Added
- Part 1 (Scenes): vectorised DVS sensor model; scene description with objects, trajectories,
  lighting and camera effects; per-event instance/class/source labels; boxes, true states and
  scenario labels; NPZ, DAT, CSV, HDF5, COCO and frame outputs; MP4 previews.
- Scenario packs: industrial_person, conveyor_sorting, cobot_safety, shapes.
- Dataset generation with domain randomisation and optional sensor randomisation; CLI; YAML scenes.
- Realistic 3D backend (three.js via headless Chrome): articulated humans with gait, 6-axis cobot,
  forklift, warehouse and work-cell environments, shadows, flickering lamps, exact object-ID pass;
  3D packs industrial_person_3d and cobot_safety_3d with metric 3D labels.
- 37 tests; CI on Python 3.10 and 3.13 plus a 3D job with Chromium.
