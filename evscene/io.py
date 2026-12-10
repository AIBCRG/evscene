"""Saving and loading datasets.

A generated sample is a folder::

    sample_0000/
        events.npz      x, y, t (µs), p, inst, cls, src  (always)
        labels.json     classes, per-time object boxes and states, scenario extras
        meta.json       full scene description, sensor parameters, versions
        frames.npz      optional tone-mapped intensity frames at label times
        events.dat      optional Prophesee-style DAT (CD events, v2)
        events.csv      optional CSV
        events.h5       optional HDF5 (needs h5py)
        coco.json       optional COCO-style boxes (one "image" per label time)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .events import EventArray, EVENT_DTYPE

FORMATS = ("npz", "dat", "csv", "h5", "coco", "frames")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return str(o)


def _clean(o):
    """Replace inf/nan (not valid JSON) with None, recursively."""
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(_clean(obj), f, indent=1, default=_json_default)


def save_events_npz(path, ev: EventArray):
    d = ev.data
    np.savez_compressed(path, x=d["x"], y=d["y"], t=d["t"], p=d["p"], inst=d["inst"], cls=d["cls"], src=d["src"],
                        width=np.int32(ev.width), height=np.int32(ev.height))


def load_events_npz(path) -> EventArray:
    z = np.load(path)
    d = np.zeros(len(z["t"]), EVENT_DTYPE)
    for k in EVENT_DTYPE.names:
        if k in z:
            d[k] = z[k]
    return EventArray(d, int(z["width"]) if "width" in z else 0, int(z["height"]) if "height" in z else 0)


def save_events_dat(path, ev: EventArray, note: str = "evscene (synthetic)"):
    head = (f"% Data file containing CD events.\n% Version 2\n% Height {ev.height}\n% Width {ev.width}\n"
            f"% Generator {note}\n").encode()
    rec = np.zeros(len(ev), dtype=[("t", "<u4"), ("d", "<u4")])
    rec["t"] = ev.t.astype(np.uint32)
    rec["d"] = (ev.x.astype(np.uint32) & 0x3FFF) | ((ev.y.astype(np.uint32) & 0x3FFF) << 14) | ((ev.p.astype(np.uint32) & 0xF) << 28)
    with open(path, "wb") as f:
        f.write(head)
        f.write(bytes([0x0C, 8]))
        f.write(rec.tobytes())


def load_events_dat(path) -> EventArray:
    raw = open(path, "rb").read()
    i, w, h = 0, 0, 0
    while raw[i:i + 1] == b"%":
        j = raw.index(b"\n", i)
        line = raw[i:j].decode(errors="ignore")
        if line.startswith("% Width"):
            w = int(line.split()[-1])
        if line.startswith("% Height"):
            h = int(line.split()[-1])
        i = j + 1
    rec = np.frombuffer(raw[i + 2:], dtype=[("t", "<u4"), ("d", "<u4")])
    d = np.zeros(len(rec), EVENT_DTYPE)
    d["t"] = rec["t"]; d["x"] = rec["d"] & 0x3FFF; d["y"] = (rec["d"] >> 14) & 0x3FFF; d["p"] = rec["d"] >> 28
    return EventArray(d, w, h)


def save_events_csv(path, ev: EventArray):
    d = ev.data
    arr = np.stack([d["t"], d["x"], d["y"], d["p"], d["inst"], d["cls"], d["src"]], 1)
    np.savetxt(path, arr, fmt="%d", delimiter=",", header="t_us,x,y,p,inst,cls,src", comments="")


def save_events_h5(path, ev: EventArray):
    import h5py
    with h5py.File(path, "w") as f:
        g = f.create_group("events")
        for k in EVENT_DTYPE.names:
            g.create_dataset(k, data=ev.data[k], compression="gzip")
        f.attrs["width"], f.attrs["height"] = ev.width, ev.height


def to_coco(labels: dict, width: int, height: int) -> dict:
    """COCO-style detection labels: one image entry per label time."""
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(labels["classes"])]
    images, anns, aid = [], [], 1
    for k, fr in enumerate(labels["frames"]):
        images.append({"id": k + 1, "t_us": fr["t_us"], "width": width, "height": height, "file_name": f"t{fr['t_us']:010d}"})
        for o in fr["objects"]:
            if not o.get("bbox"):
                continue
            x0, y0, x1, y1 = o["bbox"]
            anns.append({"id": aid, "image_id": k + 1, "category_id": o["class_id"], "bbox": [x0, y0, x1 - x0, y1 - y0],
                         "area": o["area_px"], "iscrowd": 0, "track_id": o["instance_id"]})
            aid += 1
    return {"info": {"description": "evscene synthetic event-camera labels"}, "images": images, "annotations": anns, "categories": cats}


def save_result(result, out_dir, formats=("npz",)) -> Path:
    """Write a :class:`~evscene.simulate.SimResult` to ``out_dir``. ``npz``, labels and meta are always written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    formats = set(formats) | {"npz"}
    bad = formats - set(FORMATS)
    if bad:
        raise ValueError(f"unknown formats {sorted(bad)}; choose from {FORMATS}")
    ev = result.events
    save_events_npz(out / "events.npz", ev)
    write_json(out / "labels.json", result.labels)
    write_json(out / "meta.json", result.meta)
    if "dat" in formats:
        save_events_dat(out / "events.dat", ev)
    if "csv" in formats:
        save_events_csv(out / "events.csv", ev)
    if "h5" in formats:
        try:
            save_events_h5(out / "events.h5", ev)
        except ImportError:
            raise ImportError("HDF5 output needs h5py: pip install evscene[h5]")
    if "coco" in formats:
        write_json(out / "coco.json", to_coco(result.labels, ev.width, ev.height))
    if "frames" in formats and result.frames is not None:
        np.savez_compressed(out / "frames.npz", frames=result.frames, t_us=result.frame_times_us)
    return out


def load_sample(folder):
    """Load a saved sample: returns (EventArray, labels dict, meta dict)."""
    f = Path(folder)
    ev = load_events_npz(f / "events.npz")
    labels = json.load(open(f / "labels.json"))
    meta = json.load(open(f / "meta.json"))
    return ev, labels, meta
