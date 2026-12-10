"""Quick-look rendering of events and labels (PNG frames and MP4 previews)."""
from __future__ import annotations

import colorsys

import cv2
import numpy as np

from .events import EventArray

BG = (13, 16, 20)          # BGR dark background
ON = (255, 155, 77)        # BGR blue
OFF = (105, 99, 255)       # BGR red
NOISE = (0, 176, 255)      # BGR amber


def class_colour(cid: int) -> tuple[int, int, int]:
    h = (cid * 0.137 + 0.1) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def event_image(ev: EventArray, t0_us: int, t1_us: int, mode: str = "polarity") -> np.ndarray:
    """BGR image of events in [t0, t1). Modes: polarity, class, noise."""
    W, H = ev.width, ev.height
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BG
    e = ev.time_slice(t0_us, t1_us)
    if not len(e):
        return img
    x, y = e.x.astype(np.intp), e.y.astype(np.intp)
    if mode == "polarity":
        img[y[e.p == 1], x[e.p == 1]] = ON
        img[y[e.p == 0], x[e.p == 0]] = OFF
    elif mode == "class":
        for c in np.unique(e.cls):
            sel = e.cls == c
            img[y[sel], x[sel]] = (90, 90, 90) if c == 0 else NOISE if c < 0 else class_colour(int(c))
    elif mode == "noise":
        img[y[e.src == 0], x[e.src == 0]] = (154, 163, 175)
        img[y[e.src != 0], x[e.src != 0]] = NOISE
    else:
        raise ValueError("mode must be polarity, class or noise")
    return img


def draw_labels(img: np.ndarray, frame: dict, scale: int = 1, names: bool = True) -> np.ndarray:
    for o in frame["objects"]:
        if not o.get("bbox"):
            continue
        x0, y0, x1, y1 = (v * scale for v in o["bbox"])
        col = class_colour(o["class_id"])
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), col, 1)
        if names:
            cv2.putText(img, f"{o['class']}#{o['instance_id']}", (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * max(1, scale), col, 1, cv2.LINE_AA)
    return img


def preview_frame(result, t_us: int, window_us: int = 10000, mode: str = "polarity", scale: int = 2, boxes: bool = True) -> np.ndarray:
    img = event_image(result.events, t_us - window_us, t_us, mode)
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if boxes:
        fr = min(result.labels["frames"], key=lambda f: abs(f["t_us"] - t_us))
        draw_labels(img, fr, scale)
    return img


def save_preview_video(result, path: str, window_ms: float = 10.0, speed: float = 0.25, video_fps: int = 30,
                       mode: str = "polarity", scale: int = 2, boxes: bool = True, side_by_side: bool = True) -> str:
    """MP4 of the event stream (optionally next to the intensity frames), with boxes, in slow motion."""
    dur_us = int(result.meta["duration_s"] * 1e6)
    step_us = int(1e6 * speed / video_fps)
    win = int(window_ms * 1e3)
    frames = []
    for t in range(win, dur_us + 1, max(1, step_us)):
        ev = preview_frame(result, t, win, mode, scale, boxes)
        if side_by_side and result.frames is not None:
            k = int(np.argmin(np.abs(result.frame_times_us - t)))
            g = cv2.cvtColor(result.frames[k], cv2.COLOR_GRAY2BGR)
            g = cv2.resize(g, (ev.shape[1], ev.shape[0]), interpolation=cv2.INTER_NEAREST)
            ev = np.hstack([g, ev])
        cv2.putText(ev, f"t={t / 1e6:.3f}s  {speed:g}x", (6, ev.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        frames.append(ev)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return path
