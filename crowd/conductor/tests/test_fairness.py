"""D3: fewest started first, ties to the oldest, and the order locks when a Maker starts."""

import pytest

from crowd_conductor.fairness import Candidate as C
from crowd_conductor.fairness import start_order


@pytest.mark.parametrize(
    ("name", "waiting", "counts", "play_next", "expected"),
    [
        ("oldest first when nobody has started",
         [C("b", "y", 2.0), C("a", "x", 1.0)], {}, (), ["a", "b"]),
        ("a newcomer goes ahead of an older idea from someone who already started",
         [C("second", "keen", 1.0), C("first", "new", 5.0)], {"keen": 1}, (), ["first", "second"]),
        ("a keen device's stack waits behind everyone's first",
         [C("k1", "keen", 1.0), C("k2", "keen", 2.0), C("k3", "keen", 3.0), C("a", "x", 4.0), C("b", "y", 5.0)],
         {}, (), ["k1", "a", "b", "k2", "k3"]),
        ("each round: everyone's second before anyone's third",
         [C("k2", "keen", 1.0), C("k3", "keen", 2.0), C("x2", "x", 9.0)], {"keen": 1, "x": 1}, (),
         ["k2", "x2", "k3"]),
        ("a place locked at started_seq stays ahead of a newcomer",
         [C("back", "keen", 9.0, started_seq=4), C("new", "x", 1.0)], {"keen": 5}, (), ["back", "new"]),
        ("locked ideas keep their own order",
         [C("late", "a", 1.0, started_seq=7), C("early", "b", 2.0, started_seq=3)], {"a": 1, "b": 1}, (),
         ["early", "late"]),
        ("the operator's play_next beats the rule; an unknown id is ignored",
         [C("a", "x", 1.0), C("z", "keen", 9.0)], {"keen": 3}, ("gone", "z"), ["z", "a"]),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_start_order(name, waiting, counts, play_next, expected):
    assert start_order(waiting, counts, play_next) == expected
