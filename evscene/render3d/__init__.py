"""Realistic 3D scenes rendered with three.js in headless Chrome.

The 3D backend produces the same outputs as the 2D :class:`~evscene.scene.Scene`
(linear intensity, instance map, class map), so :func:`evscene.simulate.simulate`,
labels, file formats and previews work unchanged. Scenes are described by a JSON
spec (see :class:`Scene3D` and the ``*_3d`` packs) and rendered by
``web/evscene3d.js``: articulated people with gait, a 6-axis cobot, a forklift,
warehouse and work-cell environments, shadows and flickering lights.

Every frame is rendered twice: a lit pass (luminance) and an unlit object-ID pass
without anti-aliasing, so per-event labels stay exact.

Requirements: ``pip install evscene[3d]`` and a Chromium browser
(``playwright install chromium``), or set ``EVSCENE_CHROME`` to a Chrome/Chromium binary.
A GPU makes rendering much faster; without one Chrome falls back to software rendering.
"""
from __future__ import annotations

import atexit
import base64
import math
import os
import shutil
from pathlib import Path

import numpy as np

WEB_DIR = (Path(__file__).parent / "web").resolve()
_HOST = "http://evscene.local/"
_MIME = {".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".fbx": "application/octet-stream",
         ".jpg": "image/jpeg", ".png": "image/png"}


def _find_chrome() -> str | None:
    env = os.environ.get("EVSCENE_CHROME")
    if env:
        return env
    for name in ("google-chrome", "chromium", "chromium-browser", "google-chrome-stable"):
        p = shutil.which(name)
        if p:
            return p
    return None


_SHARED = {"pw": None, "browser": None}
_gz_cache: dict = {}


def _browser(chrome: str | None = None):
    """One Playwright driver and browser per process (Playwright allows one sync driver per thread)."""
    if _SHARED["browser"] is not None:
        return _SHARED["browser"]
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:  # pragma: no cover
        raise ImportError("the 3D renderer needs Playwright: pip install evscene[3d] && playwright install chromium") from e
    pw = sync_playwright().start()
    args = ["--ignore-gpu-blocklist", "--enable-unsafe-swiftshader", "--disable-extensions", "--mute-audio"]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        args.append("--no-sandbox")
    kw = {"args": args, "headless": True}
    exe = chrome or os.environ.get("EVSCENE_CHROME")
    try:
        b = pw.chromium.launch(executable_path=exe, **kw) if exe else pw.chromium.launch(**kw)
    except Exception:
        exe = _find_chrome()
        if not exe:
            pw.stop()
            raise RuntimeError("no Chromium found: run `playwright install chromium` or set EVSCENE_CHROME")
        b = pw.chromium.launch(executable_path=exe, **kw)
    _SHARED["pw"], _SHARED["browser"] = pw, b
    atexit.register(shutdown)
    return b


def shutdown():
    """Close the shared browser (called automatically at exit)."""
    try:
        if _SHARED["browser"] is not None:
            _SHARED["browser"].close()
        if _SHARED["pw"] is not None:
            _SHARED["pw"].stop()
    except Exception:
        pass
    _SHARED["pw"] = _SHARED["browser"] = None


class Renderer3D:
    """A headless Chrome page running the three.js renderer for one scene spec."""

    def __init__(self, spec: dict, chrome: str | None = None):
        self.spec = spec
        self._page = _browser(chrome).new_page()
        self._errors: list[str] = []
        self._page.on("pageerror", lambda e: self._errors.append(str(e)))
        self._page.route(_HOST + "**", self._serve)
        self._page.goto(_HOST + "index.html")
        self._page.wait_for_function("window.evsceneReady === true", timeout=30000)
        self.info = self._page.evaluate("spec => window.evscene.init(spec)", spec)   # async: waits for assets
        if self._errors:
            raise RuntimeError("3D renderer error: " + "; ".join(self._errors))
        self.W, self.H = int(self.info["width"]), int(self.info["height"])

    def _serve(self, route):
        name = route.request.url[len(_HOST):].split("?")[0] or "index.html"
        f = (WEB_DIR / name).resolve()
        if WEB_DIR not in f.parents:
            route.fulfill(status=404, body="not found")
            return
        gz = f.with_name(f.name + ".gz")
        if f.is_file():
            body = f.read_bytes()
        elif gz.is_file():                      # large assets are stored compressed
            import gzip
            body = _gz_cache.get(gz) or _gz_cache.setdefault(gz, gzip.decompress(gz.read_bytes()))
        else:
            route.fulfill(status=404, body="not found")
            return
        route.fulfill(status=200, body=body, content_type=_MIME.get(f.suffix, "application/octet-stream"))

    def render_many(self, times) -> tuple[np.ndarray, np.ndarray]:
        """Render several times; returns luminance (k, H, W) float32 and ids (k, H, W) uint8."""
        times = [float(t) for t in times]
        out = self._page.evaluate("ts => window.evscene.renderBatch(ts)", times)
        k = len(times)
        lum = np.frombuffer(base64.b64decode(out["lum"]), np.float32).reshape(k, self.H, self.W)
        ids = np.frombuffer(base64.b64decode(out["ids"]), np.uint8).reshape(k, self.H, self.W)
        return lum, ids

    def states(self, t: float) -> list[dict]:
        return self._page.evaluate("t => window.evscene.states(t)", float(t))

    def snapshot_png(self, t: float) -> bytes:
        """A tone-mapped colour image (PNG bytes) for figures and previews."""
        url = self._page.evaluate("t => window.evscene.snapshot(t)", float(t))
        return base64.b64decode(url.split(",", 1)[1])

    def close(self):
        try:
            if getattr(self, "_page", None) is not None:
                self._page.close()
        except Exception:
            pass
        self._page = None


class _Camera3D:
    """Camera view of a 3D spec with the attributes the 2D pipeline expects."""

    def __init__(self, spec):
        c = spec["camera"]
        self.width, self.height = int(c["width"]), int(c["height"])
        self.metres_per_pixel = None          # metric labels come from 3D world coordinates instead

    def shift(self, t):
        return 0.0, 0.0


class Scene3D:
    """A 3D scene with the same interface as :class:`evscene.scene.Scene`.

    ``spec`` keys: ``seed``, ``camera`` {width, height, fov, position, target, shake, shake_hz},
    ``environment`` {type: warehouse|workcell, ...}, ``lighting`` {ambient, key, flicker_hz,
    flicker_depth, lamps: [{pos, intensity, flicker_hz}]}, ``actors`` [{id, kind: human|robot|forklift,
    cls, name, params, path: [[t, x, z], ...] or position/yaw}], ``exposure``, ``shadows``.
    """

    def __init__(self, spec: dict, duration: float = 2.0, name: str = "scene3d", annotator=None,
                 info: dict | None = None, chrome: str | None = None, batch: int = 16):
        self.spec = spec
        self.duration = float(duration)
        self.name = name
        self.annotator = annotator
        self.info = info or {}
        self.camera = _Camera3D(spec)
        self.classes: list[str] = []
        for a in spec.get("actors", []):
            if not 1 <= int(a["id"]) <= 255:
                raise ValueError("actor ids must be in 1..255")
            if a["cls"] not in self.classes:
                self.classes.append(a["cls"])
        self._lut = np.zeros(256, np.int16)
        for a in spec.get("actors", []):
            self._lut[int(a["id"])] = self.classes.index(a["cls"]) + 1
        self._chrome = chrome
        self._r: Renderer3D | None = None
        self._cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        self._states: dict[float, list] = {}
        self.batch = batch

    # -------------------------------------------------------------- renderer
    @property
    def renderer(self) -> Renderer3D:
        if self._r is None:
            self._r = Renderer3D(self.spec, self._chrome)
        return self._r

    def close(self):
        if self._r is not None:
            self._r.close()
            self._r = None

    def prefetch(self, times):
        need = [t for t in times if round(t, 9) not in self._cache]
        for i in range(0, len(need), self.batch):
            chunk = need[i:i + self.batch]
            lum, ids = self.renderer.render_many(chunk)
            for t, l, d in zip(chunk, lum, ids):
                self._cache[round(t, 9)] = (l, d)

    def render(self, t: float):
        key = round(t, 9)
        if key not in self._cache:
            self.prefetch([t])
        lum, ids = self._cache.pop(key)
        inst = ids.astype(np.int32)
        return np.maximum(lum, 0.0), inst, self._lut[inst]

    # ------------------------------------------------------------------ labels
    def states(self, t: float) -> list[dict]:
        key = round(t, 9)
        if key not in self._states:
            if len(self._states) > 64:
                self._states.clear()
            self._states[key] = self.renderer.states(t)
        return self._states[key]

    def class_id(self, name: str) -> int:
        return self.classes.index(name) + 1 if name in self.classes else 0

    def instance_ids(self) -> dict[int, dict]:
        return {int(a["id"]): a for a in self.spec.get("actors", [])}

    def object_states(self, t: float) -> list[dict]:
        out = []
        for s in self.states(t):
            a = self.instance_ids()[int(s["id"])]
            out.append({"instance_id": int(s["id"]), "class": a["cls"], "class_id": self.class_id(a["cls"]),
                        "name": a.get("name", a["cls"]), "visible": bool(s["in_front"]),
                        "x": s["image"][0], "y": s["image"][1], "world": s["world"], "speed_m_s": s["speed"],
                        "heading": s["heading"], "keypoints": s["keypoints"]})
        return out

    def extra_labels(self, t: float) -> dict:
        return self.annotator(self, t) if self.annotator else {}

    def to_dict(self) -> dict:
        return {"renderer": "three.js", "name": self.name, "duration": self.duration, "spec": self.spec,
                "classes": self.classes, "info": self.info}

    def snapshot_png(self, t: float) -> bytes:
        return self.renderer.snapshot_png(t)


def available() -> bool:
    """True if Playwright and a Chromium browser can be started."""
    try:
        import playwright  # noqa: F401
    except ImportError:
        return False
    try:
        r = Renderer3D({"camera": {"width": 8, "height": 8, "position": [0, 1, 3], "target": [0, 1, 0]}, "actors": [], "shadows": False})
        r.close()
        return True
    except Exception:
        return False
