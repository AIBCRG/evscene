"""Scenario packs.

A pack is a function ``build(rng, **params) -> Scene`` registered with :func:`register`.
Every call with a different random generator gives a new variation of the scenario
(domain randomisation); the same seed always gives the same scene.

Use :func:`list_packs`, :func:`get_pack` and :func:`build` to work with them, or
``evscene list`` on the command line.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..scene import Scene


@dataclass
class Pack:
    name: str
    build_fn: Callable[..., Scene]
    description: str
    classes: list[str]
    defaults: dict = field(default_factory=dict)
    extras: list[str] = field(default_factory=list)   # names of scenario-specific labels
    domain: str = ""

    def build(self, seed: int = 0, **params) -> Scene:
        p = {**self.defaults, **params}
        rng = np.random.default_rng(seed)
        scene = self.build_fn(rng, **p)
        scene.info.update({"pack": self.name, "seed": int(seed), "params": p, "domain": self.domain})
        return scene


_REGISTRY: dict[str, Pack] = {}


def register(name: str, description: str, classes: list[str], defaults: dict | None = None,
             extras: list[str] | None = None, domain: str = ""):
    def deco(fn):
        _REGISTRY[name] = Pack(name, fn, description, classes, defaults or {}, extras or [], domain)
        return fn
    return deco


def list_packs() -> list[Pack]:
    return [ _REGISTRY[k] for k in sorted(_REGISTRY) ]


def get_pack(name: str) -> Pack:
    if name not in _REGISTRY:
        raise KeyError(f"unknown pack {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def build(name: str, seed: int = 0, **params) -> Scene:
    return get_pack(name).build(seed, **params)


def uniform(rng, lo, hi):
    return float(rng.uniform(lo, hi))


# register the built-in packs
from . import shapes, industrial, conveyor, cobot, scenes3d  # noqa: E402,F401
