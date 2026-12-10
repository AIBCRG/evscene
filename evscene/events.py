"""Event container used throughout evscene.

An :class:`EventArray` is a thin wrapper around a NumPy structured array with fields

=========  =========  ===================================================
field      dtype      meaning
=========  =========  ===================================================
``x``      uint16     column (pixels, origin top-left)
``y``      uint16     row
``t``      int64      timestamp in microseconds
``p``      uint8      polarity, 1 = ON (brighter), 0 = OFF (darker)
``inst``   int32      instance id of the object that caused the event
                      (0 = background, -1 = noise)
``cls``    int16      class id (0 = background, -1 = noise)
``src``    uint8      event source: 0 signal, 1 shot noise, 2 hot pixel
=========  =========  ===================================================
"""
from __future__ import annotations

import numpy as np

EVENT_DTYPE = np.dtype([
    ("x", np.uint16), ("y", np.uint16), ("t", np.int64), ("p", np.uint8),
    ("inst", np.int32), ("cls", np.int16), ("src", np.uint8),
])

SRC_SIGNAL, SRC_SHOT, SRC_HOT = 0, 1, 2


class EventArray:
    """Time-sorted events with per-event labels."""

    def __init__(self, data: np.ndarray | None = None, width: int = 0, height: int = 0):
        self.data = np.zeros(0, EVENT_DTYPE) if data is None else np.asarray(data, EVENT_DTYPE)
        self.width = int(width)
        self.height = int(height)

    # ------------------------------------------------------------------ basics
    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.data[key]
        return EventArray(self.data[key], self.width, self.height)

    def __repr__(self) -> str:
        dur = (self.t[-1] - self.t[0]) / 1e6 if len(self) else 0.0
        return f"EventArray(n={len(self)}, {self.width}x{self.height}, {dur:.3f} s)"

    @property
    def x(self): return self.data["x"]
    @property
    def y(self): return self.data["y"]
    @property
    def t(self): return self.data["t"]
    @property
    def p(self): return self.data["p"]
    @property
    def inst(self): return self.data["inst"]
    @property
    def cls(self): return self.data["cls"]
    @property
    def src(self): return self.data["src"]

    # -------------------------------------------------------------- operations
    def time_slice(self, t0_us: int, t1_us: int) -> "EventArray":
        """Events with t0 <= t < t1 (microseconds); uses binary search."""
        a, b = np.searchsorted(self.t, [t0_us, t1_us], side="left")
        return self[a:b]

    def signal_only(self) -> "EventArray":
        return self[self.src == SRC_SIGNAL]

    @staticmethod
    def concatenate(parts, width: int, height: int) -> "EventArray":
        parts = [p.data if isinstance(p, EventArray) else p for p in parts]
        data = np.concatenate(parts) if parts else np.zeros(0, EVENT_DTYPE)
        return EventArray(data, width, height)

    def rate(self) -> float:
        """Mean event rate in events per second."""
        if len(self) < 2:
            return 0.0
        return len(self) / max((self.t[-1] - self.t[0]) / 1e6, 1e-9)

    def is_sorted(self) -> bool:
        return bool(np.all(np.diff(self.t) >= 0))
