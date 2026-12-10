"""3D geometry helpers for metric labels."""
from __future__ import annotations

import numpy as np


def segment_distance(p1, q1, p2, q2) -> float:
    """Shortest distance between 3D segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection 5.1.9)."""
    p1, q1, p2, q2 = (np.asarray(v, float) for v in (p1, q1, p2, q2))
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e <= eps:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def human_segments(kp: dict):
    """Body as capsules: (start, end, radius) from human keypoints (metres)."""
    return [(kp["pelvis"], kp["chest"], 0.16), (kp["chest"], kp["head"], 0.12),
            (kp["chest"], kp["hand_l"], 0.06), (kp["chest"], kp["hand_r"], 0.06),
            (kp["pelvis"], kp["foot_l"], 0.08), (kp["pelvis"], kp["foot_r"], 0.08)]


def robot_segments(kp: dict):
    chain = [kp["base"], kp["shoulder"], kp["elbow"], kp["wrist"], kp["wrist2"], kp["tool"]]
    radii = kp.get("link_radii", [0.07] * 5)
    return [(chain[i], chain[i + 1], radii[min(i, len(radii) - 1)]) for i in range(len(chain) - 1)]


def capsule_separation(segs_a, segs_b) -> float:
    """Surface-to-surface distance between two sets of capsules (0 if they overlap)."""
    best = np.inf
    for pa, qa, ra in segs_a:
        for pb, qb, rb in segs_b:
            best = min(best, segment_distance(pa, qa, pb, qb) - ra - rb)
    return max(0.0, float(best))
