"""What plays next and when (D5a "Wall logic", D10). Pure: no I/O, no clock of its own.

`scheduler.py` feeds this the current state on each tick and carries out what it decides.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

PLAYABLE = ("ready", "on_wall", "played")


@dataclass(frozen=True)
class Piece:
    idea: str
    state: str
    started_seq: int | None = None
    turn_s: float | None = None
    replays: int = 0
    last_played_at: float | None = None
    deprioritized: bool = False
    removed: bool = False


def replay_order(pieces: Sequence[Piece], on_wall: str | None = None) -> list[str]:
    """Pieces already shown, best replay first: least replayed, deprioritized last, removed never.

    Ties go to the one that has been off the wall longest, so equal pieces rotate. The piece on the wall isn't
    listed: replaying it isn't something different to play.
    """
    shown = [p for p in pieces
             if not p.removed and p.state in ("played", "on_wall") and p.idea != on_wall]
    shown.sort(key=lambda p: (p.deprioritized, p.replays, p.last_played_at or 0.0, p.started_seq or 0))
    return [p.idea for p in shown]


def unplayed_order(pieces: Sequence[Piece], play_next: Sequence[str] = ()) -> list[str]:
    """Ready pieces in the order they reach the wall: the operator's picks, then lowest `started_seq`."""
    ready = {p.idea: p for p in pieces if p.state == "ready" and not p.removed}
    picks = [i for i in play_next if i in ready]
    rest = sorted((p for i, p in ready.items() if i not in picks), key=lambda p: p.started_seq or 0)
    return picks + [p.idea for p in rest]


def next_piece(pieces: Sequence[Piece], on_wall: str | None = None, play_next: Sequence[str] = ()) -> str | None:
    """The piece to play after this one. Returns `on_wall` itself when it's the only one: keep looping."""
    live = {p.idea: p for p in pieces if not p.removed and p.state in PLAYABLE}
    for idea in play_next:  # any playable piece, so a replay can be pulled forward too
        if idea in live and idea != on_wall:
            return idea
    unplayed = unplayed_order(pieces)
    if unplayed:
        return unplayed[0]
    replays = replay_order(pieces, on_wall)
    if replays:
        return replays[0]
    return on_wall if on_wall in live else None


def turn_length(piece_hint: float | None, turn_s: float, turn_range_s: Sequence[float],
                operator_s: float | None = None) -> float:
    """The operator's time for this piece, as set; else the piece's own `turn_s` hint clamped to the Console's range;
    else the Console's time per piece."""
    if operator_s is not None:
        return float(operator_s)
    if piece_hint is None:
        return float(turn_s)
    return float(max(turn_range_s[0], min(turn_range_s[1], piece_hint)))


def advance(elapsed_s: float, dt: float, *, armed: bool, hold: bool, reading: bool) -> float:
    """The turn clock runs only while armed, not held, and a reader is showing the feed."""
    return elapsed_s + dt if armed and not hold and reading else elapsed_s


@dataclass(frozen=True)
class Cue:
    id: str


@dataclass(frozen=True)
class Go:
    id: str


@dataclass(frozen=True)
class WallState:
    armed: bool
    started: bool
    hold: bool
    reading: bool
    on_wall: str | None
    elapsed_s: float
    turn_s: float
    cue_lead_s: float
    next_id: str | None
    cued: str | None
    cue_pending: str | None = None


def decide(s: WallState) -> Cue | Go | None:
    """One decision per tick: cue at `turn end - cue_lead_s`, `go` at turn end."""
    if not s.armed or s.next_id is None or s.cue_pending:
        return None
    if not s.started:
        # The first `go` is the operator's Start. Having it cued makes Start instant.
        return Cue(s.next_id) if s.cued != s.next_id else None
    if s.hold or not s.reading:
        return None
    if s.next_id == s.on_wall:  # nothing different to play: send no go, the piece keeps looping
        return None
    remaining = s.turn_s - s.elapsed_s if s.on_wall else 0.0
    if remaining > s.cue_lead_s:
        return None
    if s.cued != s.next_id:
        return Cue(s.next_id)
    return Go(s.next_id) if remaining <= 0 else None
