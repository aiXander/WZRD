"""What plays next and when (D5a "Wall logic", D10). Pure: no I/O, no clock of its own.

`scheduler.py` feeds this the current state on each tick and carries out what it decides.
"""

from __future__ import annotations

import math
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
    first_played_at: float | None = None  # its first turn's start: when its people first saw it


@dataclass(frozen=True)
class Fresh:
    """How a new piece gets the floor: its people are likely standing at the wall. The Console's "New pieces"
    settings. Each part switches off on its own (1, 0, 0, 0), which gives back the plain fixed cycle."""

    linger_x: float = 1.0  # its first turn aims for this many times the normal length while nothing else new waits
    every: int = 0         # then it comes back every `every`-th turn ...
    window_s: float = 0.0  # ... for this long after its first turn began, or until a newer piece has played
    cut_in_s: float = 0.0  # a new piece waiting cuts a replay short after this long, at a loop's end (0: never)


def spotlight(pieces: Sequence[Piece], now: float, fresh: Fresh) -> str | None:
    """The piece that gets every `every`-th turn: the newest one shown, within `window_s` of its first turn. A
    newer piece takes it over; a deprioritized or switched-off newest piece gives it to nobody."""
    if fresh.every <= 0 or fresh.window_s <= 0:
        return None
    shown = [p for p in pieces if p.first_played_at is not None and p.state in ("played", "on_wall")]
    if not shown:
        return None
    newest = max(shown, key=lambda p: p.first_played_at)
    if newest.removed or newest.deprioritized or now - newest.first_played_at >= fresh.window_s:
        return None
    return newest.idea


NO_FRESH = Fresh()


def replay_order(pieces: Sequence[Piece], on_wall: str | None = None) -> list[str]:
    """Pieces already shown, best replay first: the one off the wall longest, deprioritized last, removed never.

    A fixed cycle: each piece comes back once every other piece has had its turn. Not least-replayed first: a new
    or re-enabled piece with few replays would then come back every other turn until it caught up. The piece on
    the wall isn't listed: replaying it isn't something different to play.
    """
    shown = [p for p in pieces
             if not p.removed and p.state in ("played", "on_wall") and p.idea != on_wall]
    shown.sort(key=lambda p: (p.deprioritized, p.last_played_at or 0.0, p.started_seq or 0))
    return [p.idea for p in shown]


def unplayed_order(pieces: Sequence[Piece], play_next: Sequence[str] = ()) -> list[str]:
    """Ready pieces in the order they reach the wall: the operator's picks, then lowest `started_seq`."""
    ready = {p.idea: p for p in pieces if p.state == "ready" and not p.removed}
    picks = [i for i in play_next if i in ready]
    rest = sorted((p for i, p in ready.items() if i not in picks), key=lambda p: p.started_seq or 0)
    return picks + [p.idea for p in rest]


def next_piece(pieces: Sequence[Piece], on_wall: str | None = None, play_next: Sequence[str] = (), *,
               now: float = 0.0, fresh: Fresh = NO_FRESH) -> str | None:
    """The piece to play after this one: the operator's pick, a new piece, the spotlight when its turn has come
    round, then the replay cycle. Returns `on_wall` itself when it's the only one: keep looping."""
    live = {p.idea: p for p in pieces if not p.removed and p.state in PLAYABLE}
    for idea in play_next:  # any playable piece, so a replay can be pulled forward too
        if idea in live and idea != on_wall:
            return idea
    unplayed = unplayed_order(pieces)
    if unplayed:
        return unplayed[0]
    spot = spotlight(pieces, now, fresh)
    if spot and spot != on_wall:
        # Turns since it last played: each piece played since has a later `last_played_at` (the cycle repeats none).
        since = live[spot].last_played_at or 0.0
        if sum(1 for p in pieces if (p.last_played_at or 0.0) > since) >= max(1, fresh.every - 1):
            return spot
    replays = replay_order(pieces, on_wall)
    if replays:
        return replays[0]
    return on_wall if on_wall in live else None


MAX_LOOPS = 99


def target_length(piece_hint: float | None, turn_s: float, turn_range_s: Sequence[float],
                  operator_s: float | None = None, stretch: float = 1.0) -> float:
    """The time a turn aims for: the operator's seconds for this piece, as set; else the piece's own `turn_s` hint
    clamped to the Console's range, else the Console's time per piece, times `stretch` (a new piece lingering)."""
    if operator_s is not None:
        return float(operator_s)
    if piece_hint is None:
        return float(turn_s) * stretch
    return float(max(turn_range_s[0], min(turn_range_s[1], piece_hint))) * stretch


def loops_for(target_s: float, loop_s: float) -> int:
    """Whole loops nearest the target, at least one."""
    return max(1, min(MAX_LOOPS, round(target_s / loop_s)))


def turn_length(piece_hint: float | None, turn_s: float, turn_range_s: Sequence[float],
                operator_s: float | None = None, *, loop_s: float | None = None, operator_loops: int | None = None,
                tail_s: float = 0.0, stretch: float = 1.0) -> float:
    """How long a piece stays up. A piece with a clip loop (`loop_s`, its longest clip's period) plays whole loops:
    the operator's count, else the count nearest the target. `tail_s` is what a turn change adds on top so the old
    piece's last loop ends as it fades out (`scheduler.turn_tail_s`). A piece without one plays the target.
    `stretch` scales the automatic target only: an operator's seconds or loop count are a decision."""
    target = target_length(piece_hint, turn_s, turn_range_s, operator_s, stretch)
    if not loop_s:
        return target
    return (operator_loops or loops_for(target, loop_s)) * loop_s + tail_s


def contested_length(full_s: float, floor_s: float, contested_s: float, cue_lead_s: float, *,
                     loop_s: float | None = None, tail_s: float = 0.0) -> float:
    """A turn a new piece is waiting behind ends early: at the first loop end at or after both `floor_s` and the
    moment the new piece can be cued in time (`contested_s`, how far into the turn it became ready, + `cue_lead_s`),
    never later than `full_s`. Stable while the clock runs, so cue and go agree on one end."""
    earliest = max(floor_s, contested_s + cue_lead_s)
    if loop_s:
        earliest = max(1, math.ceil((earliest - tail_s) / loop_s - 1e-9)) * loop_s + tail_s
    return min(full_s, earliest)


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
