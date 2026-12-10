# Data formats

## events.npz

| array | dtype | meaning |
|---|---|---|
| `x`, `y` | uint16 | pixel column, row (origin top-left) |
| `t` | int64 | timestamp, microseconds from the start of the sample |
| `p` | uint8 | polarity: 1 = ON (brighter), 0 = OFF (darker) |
| `inst` | int32 | instance id of the object that caused the event; 0 = background (static scene, belt, camera-motion edges); -1 = noise |
| `cls` | int16 | class id (see `labels.json` → `class_ids`); 0 background; -1 noise |
| `src` | uint8 | 0 signal, 1 shot noise, 2 hot pixel |
| `width`, `height` | int32 | sensor size |

Events are sorted by `t`.

## labels.json

```json
{
  "classes": ["person", "forklift"],
  "class_ids": {"person": 1, "forklift": 2},
  "label_hz": 100.0,
  "time_unit": "us",
  "bbox_format": "xyxy (x0, y0 inclusive; x1, y1 exclusive), pixels",
  "frames": [
    {"t_us": 10000,
     "objects": [
       {"instance_id": 1, "class": "person", "class_id": 1, "name": "worker1",
        "bbox": [12, 80, 47, 190], "area_px": 1530,
        "state": {"x": 30.1, "y": 190.0, "angle": 0.0, "vx": 85.3, "vy": 0.0, "visible": true}}
     ],
     "extra": {"people_moving": 1, "people_total": 2}}
  ]
}
```

* `bbox` is `null` when the object is outside the image or fully hidden (`area_px` = 0).
* `state` is the true state from the trajectory, in image coordinates with camera motion applied.
  Some objects add fields: `RobotArm` adds `tool_x`, `tool_y`, `tool_vx`, `tool_vy`, `joints`;
  `FlickerLight` adds `on` and `freq`.
* `extra` holds scenario-specific labels defined by the pack (see `evscene list`).
* Non-finite numbers are written as `null`, so the files are strict JSON.

## meta.json

`scene` (full description: camera, background, lighting, objects with trajectories, pack
name, parameters and seed), `sensor` (all model parameters), `fps`, `duration_s`, `width`,
`height`, `n_events`, `n_signal`, `evscene_version`, `wall_time_s`.

## events.dat

Prophesee-style DAT file for CD events: text header lines starting with `%`, then two bytes
(event type 0x0C, event size 8), then per event a little-endian uint32 timestamp (µs) and a
uint32 `x | y << 14 | p << 28`. Labels are not stored in this format.

## coco.json

COCO-style detection file: one `images` entry per label time (`t_us` field added), one
`annotations` entry per visible object with `bbox` = [x, y, w, h], `category_id`, `area`
and `track_id` (= instance id).

## frames.npz

`frames` (uint8, N×H×W, log tone-mapped intensity at the label times) and `t_us`.

## Scene YAML

Top-level keys: `name`, `duration`, `camera`, `background`, `lighting`, `objects`.
Object `type` is one of `circle`, `ellipse`, `rect`, `polygon`, `battery`, `human`,
`person_topdown`, `forklift`, `scrolling_region`, `flicker_light`; trajectory `type` is one
of `static`, `linear`, `waypoints`, `circular`, `oscillate`. Parameters match the Python
constructors. See `examples/custom_scene.yaml`.
