"""`gig.yaml` + Console overrides, one merged view (D4).

The file is the seed. Everything under `agent:` can be overridden live from the Console; overrides are kept in
`gig.sqlite`, so they survive a restart, and read at every decision, so a change applies from the next one.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .paths import gig_folder
from .store import Store
from .wall import Fresh

_REQUIRED = ("show", "turn_s", "turn_range_s", "fade_s", "qr", "makers", "horizon", "max_maker_min", "cue_lead_s",
             "caps", "tools", "budget", "model")
OVERRIDES_KEY = "overrides"
EFFORTS = ("low", "medium", "high", "xhigh", "max")  # `claude --effort`; leave `effort` out for the CLI's default
# Per piece, told to the Maker on its LIMITS line (not enforced): distinct keyframes and video renders, and how often
# each one may be rendered again when it comes out wrong. A gig file without `renders:` gets these.
DEFAULT_RENDERS = {"keyframes": 5, "videos": 4, "keyframe_rerolls": 1, "video_rerolls": 0}
# How a new piece gets the floor (`wall.Fresh`): its first turn twice the normal length while nothing else new waits,
# then every 3rd turn for 15 minutes or until a newer piece plays; a new piece waiting cuts a replay short after 20 s.
# A gig file without `fresh:` gets these.
DEFAULT_FRESH = {"linger_x": 2.0, "every": 3, "window_min": 15.0, "cut_in_s": 20.0}


@dataclass(frozen=True)
class Gig:
    slug: str
    public: dict
    agent: dict
    folder: Path


COLLECT = "collect"  # `public.mode` of a gig without a live wall: the page only takes in drawings


def load_gig(slug: str) -> Gig:
    folder = gig_folder(slug)
    path = folder / "gig.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no gig file at {path}")
    data = yaml.safe_load(path.read_text()) or {}
    public, agent = data.get("public") or {}, data.get("agent") or {}
    if public.get("mode") == COLLECT:
        return Gig(slug=slug, public=public, agent=agent, folder=folder)  # no Conductor runs it, so nothing to require
    if missing := [k for k in _REQUIRED if k not in agent]:
        raise ValueError(f"{path}: agent: is missing {', '.join(missing)}")
    if agent.get("effort") is not None and agent["effort"] not in EFFORTS:
        raise ValueError(f"{path}: agent.effort must be one of {', '.join(EFFORTS)}")
    qr = agent["qr"]
    if isinstance(qr, dict) and True in qr:  # YAML 1.1 reads a bare `on:` key as the boolean true
        qr["on"] = qr.pop(True)
    return Gig(slug=slug, public=public, agent=agent, folder=folder)


@dataclass(frozen=True)
class Agent:
    """One merged read of `agent:`. Named fields for what the Conductor uses; `raw` for what the Maker lane adds."""

    show: str
    turn_s: float
    turn_range_s: tuple[float, float]
    fade_s: float
    qr: dict
    makers: int
    horizon: int
    max_maker_min: float
    cue_lead_s: float
    caps: dict
    tools: list[str]
    budget: dict
    model: str
    effort: str | None
    renders: dict
    fresh: Fresh
    drawings: bool  # photos are of the show's printed drawing sheets: square each onto the canvas at download
    raw: dict


def _dig(tree: dict, dotted: str) -> tuple[dict, str]:
    """(the dict holding `dotted`'s last part, that part). KeyError if the path isn't in the seed."""
    parts = dotted.split(".")
    for part in parts[:-1]:
        tree = tree[part]
        if not isinstance(tree, dict):
            raise KeyError(dotted)
    if parts[-1] not in tree:
        raise KeyError(dotted)
    return tree, parts[-1]


def _coerce(key: str, value: Any, seed: Any) -> Any:
    """An override has the seed's type, and a nonsense value is refused rather than stored."""
    if isinstance(seed, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{key} takes true or false")
        return value
    if isinstance(seed, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise TypeError(f"{key} takes a number")
        number = float(value)
        if number < 0:
            raise ValueError(f"{key} can't be negative")
        return int(number) if isinstance(seed, int) and number == int(number) else number
    if isinstance(seed, list):
        if not isinstance(value, list):
            raise TypeError(f"{key} takes a list")
        return value
    if isinstance(seed, str):
        return str(value)
    raise ValueError(f"{key} can't be set from the Console")


class Settings:
    def __init__(self, gig: Gig, store: Store) -> None:
        renders = gig.agent.setdefault("renders", {})  # in place: a seed without them gets the defaults, settable live
        for key, value in DEFAULT_RENDERS.items():
            renders.setdefault(key, value)
        fresh = gig.agent.setdefault("fresh", {})
        for key, value in DEFAULT_FRESH.items():
            fresh.setdefault(key, value)
        gig.agent.setdefault("drawings", False)  # off unless the gig file turns it on
        self.gig = gig
        self.store = store

    def overrides(self) -> dict:
        return self.store.get(OVERRIDES_KEY, {})

    def current(self) -> Agent:
        merged = copy.deepcopy(self.gig.agent)
        for key, value in self.overrides().items():
            try:
                holder, last = _dig(merged, key)
            except KeyError:  # a key since removed from gig.yaml
                continue
            holder[last] = value
        lo, hi = merged["turn_range_s"]
        return Agent(
            show=merged["show"], turn_s=float(merged["turn_s"]), turn_range_s=(float(lo), float(hi)),
            fade_s=float(merged["fade_s"]), qr=merged["qr"], makers=int(merged["makers"]),
            horizon=int(merged["horizon"]), max_maker_min=float(merged["max_maker_min"]),
            cue_lead_s=float(merged["cue_lead_s"]), caps=merged["caps"], tools=list(merged["tools"]),
            budget=merged["budget"], model=str(merged["model"]),
            effort=merged.get("effort"), renders={k: int(v) for k, v in merged["renders"].items()},
            fresh=Fresh(linger_x=max(1.0, float(merged["fresh"]["linger_x"])), every=int(merged["fresh"]["every"]),
                        window_s=float(merged["fresh"]["window_min"]) * 60.0,
                        cut_in_s=float(merged["fresh"]["cut_in_s"])),
            drawings=bool(merged["drawings"]), raw=merged)

    def set(self, key: str, value: Any) -> Any:
        """One override (`set {key, value}`). Dotted keys reach inside: `budget.piece_usd`."""
        if key in ("show", "qr") or key.startswith("qr."):
            raise ValueError(f"{key} can't be set here" + (" (use overlay)" if key.startswith("qr") else ""))
        try:
            holder, last = _dig(copy.deepcopy(self.gig.agent), key)
        except KeyError:
            raise ValueError(f"no setting {key!r}") from None
        coerced = _coerce(key, value, holder[last])
        if key == "turn_range_s" and not (len(coerced) == 2 and 0 < coerced[0] <= coerced[1]):
            raise ValueError("turn_range_s takes [min, max] with 0 < min <= max")
        if key == "effort" and coerced not in EFFORTS:
            raise ValueError(f"effort takes one of {', '.join(EFFORTS)}")
        if (key.startswith("renders.") or key == "fresh.every") and coerced != int(coerced):
            raise ValueError(f"{key} takes a whole number")
        if key == "fresh.linger_x" and coerced < 1:
            raise ValueError("fresh.linger_x takes 1 (off) or more")
        if key == "turn_s" and coerced <= 0:
            raise ValueError("turn_s must be above 0")
        self.store.set(OVERRIDES_KEY, {**self.overrides(), key: coerced})
        return coerced
