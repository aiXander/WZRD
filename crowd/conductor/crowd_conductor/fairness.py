"""Which idea starts next (D3). Pure: no I/O.

One rule: the next idea comes from the device with the fewest ideas started so far; ties go to the oldest.
The order locks when a Maker starts: an idea that already holds a `started_seq` (a run that hit a usage limit
and came back to waiting) keeps its place ahead of everything that hasn't started.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    id: str
    device: str
    created_at: float
    started_seq: int | None = None


def start_order(
    waiting: Sequence[Candidate],
    started_counts: Mapping[str, int],
    play_next: Sequence[str] = (),
) -> list[str]:
    """Waiting ideas in the order they should start. `play_next` is the operator's override and beats the rule."""
    by_id = {c.id: c for c in waiting}
    order = [i for i in play_next if i in by_id]
    taken = set(order)

    locked = sorted((c for c in waiting if c.started_seq is not None and c.id not in taken),
                    key=lambda c: c.started_seq)
    order += [c.id for c in locked]
    taken |= {c.id for c in locked}

    # Each idea placed counts as started for its device, so a keen device's second idea lines up behind
    # everyone's first, its third behind everyone's second.
    counts = dict(started_counts)
    rest = [c for c in waiting if c.id not in taken]
    while rest:
        pick = min(rest, key=lambda c: (counts.get(c.device, 0), c.created_at, c.id))
        order.append(pick.id)
        counts[pick.device] = counts.get(pick.device, 0) + 1
        rest.remove(pick)
    return order
