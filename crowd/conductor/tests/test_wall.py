"""D5a + D10: which piece plays next, and the turn clock."""

import pytest

from crowd_conductor.wall import (
    Cue,
    Fresh,
    Go,
    Piece,
    WallState,
    advance,
    contested_length,
    decide,
    loops_for,
    next_piece,
    replay_order,
    spotlight,
    turn_length,
)


def played(id, replays=0, last=None, **kw):
    return Piece(id, "played", started_seq=kw.pop("seq", 1), replays=replays, last_played_at=last, **kw)


def ready(id, seq):
    return Piece(id, "ready", started_seq=seq)


@pytest.mark.parametrize(
    ("name", "pieces", "on_wall", "play_next", "expected"),
    [
        ("lowest started_seq among unplayed, whatever finished first",
         [ready("late", 5), ready("early", 2)], None, (), "early"),
        ("a new piece goes ahead of replays",
         [played("old", 0, 1.0), ready("new", 9)], "old", (), "new"),
        ("longest off the wall first, however often it played",
         [played("a", 3, 1.0), played("b", 0, 2.0), played("c", 2, 3.0)], None, (), "a"),
        ("deprioritized last, however few replays",
         [played("low", 0, 1.0, deprioritized=True), played("busy", 9, 2.0)], None, (), "busy"),
        ("deprioritized still plays when it's all there is",
         [played("low", 0, 1.0, deprioritized=True), played("on", 0, 2.0)], "on", (), "low"),
        ("removed never", [played("gone", 0, 1.0, removed=True), played("b", 5, 2.0)], None, (), "b"),
        ("a removed piece isn't ready either", [Piece("gone", "ready", started_seq=1, removed=True)], None, (), None),
        ("skips the piece on the wall", [played("on", 0, 1.0), played("b", 5, 2.0)], "on", (), "b"),
        ("the piece on the wall when it's the only one", [Piece("on", "on_wall", started_seq=1)], "on", (), "on"),
        ("a removed piece on the wall isn't replayed", [played("on", 0, 1.0, removed=True)], "on", (), None),
        ("nothing at all", [], None, (), None),
        ("play_next pulls a replay ahead of a new piece",
         [played("old", 3, 1.0), ready("new", 1)], None, ("old",), "old"),
        ("play_next can't name the piece on the wall", [played("on", 0, 1.0), ready("new", 1)], "on", ("on",), "new"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_next_piece(name, pieces, on_wall, play_next, expected):
    assert next_piece(pieces, on_wall, play_next) == expected


def test_replay_list_order_for_the_console():
    pieces = [played("a", 2, 3.0), played("b", 0, 5.0), played("c", 9, 1.0), played("d", 0, 0.5, deprioritized=True),
              played("e", 0, 0.0, removed=True), Piece("f", "ready", started_seq=9)]
    assert replay_order(pieces) == ["c", "a", "b", "d"]


def test_replays_are_a_fixed_cycle_even_when_one_piece_has_far_fewer_plays():
    """The bug this replaced: least-replayed first put a new piece back on every other turn until it caught up."""
    pieces = {"old1": played("old1", 30, 1.0), "old2": played("old2", 30, 2.0), "new": played("new", 0, 3.0)}
    on, shown = "new", []
    for t in range(4, 10):
        on = next_piece(list(pieces.values()), on)
        p = pieces[on]
        pieces[on] = Piece(on, "played", started_seq=1, replays=p.replays + 1, last_played_at=t)
        shown.append(on)
    assert shown == ["old1", "old2", "new"] * 2


@pytest.mark.parametrize(
    ("hint", "operator", "expected"),
    [(None, None, 60.0), (45.0, None, 45.0), (10.0, None, 30.0), (500.0, None, 120.0),
     (45.0, 200.0, 200.0), (None, 8.0, 8.0)],
)
def test_turn_length_the_operators_time_then_the_pieces_hint_clamped_to_the_range(hint, operator, expected):
    assert turn_length(hint, 60.0, (30.0, 120.0), operator) == expected


@pytest.mark.parametrize(
    ("loop", "hint", "operator_s", "operator_loops", "expected"),
    [(24.0, None, None, None, 48.0),       # 60 s target: 2.5 loops, rounded to 2
     (5.0, None, None, None, 60.0),        # 12 loops of 5 s
     (100.0, None, None, None, 100.0),     # longer than the target: still one whole loop
     (24.0, 24.0, None, None, 24.0),       # the piece asks for 24 s, clamped to 30: one loop
     (24.0, None, 45.0, None, 48.0),       # seconds set before loops: a target, rounded to loops
     (24.0, None, 45.0, 4, 96.0),          # the operator's loop count wins
     (0.0, None, None, None, 60.0)],       # no clip: plain seconds
)
def test_turn_length_in_whole_loops(loop, hint, operator_s, operator_loops, expected):
    assert turn_length(hint, 60.0, (30.0, 120.0), operator_s, loop_s=loop, operator_loops=operator_loops) == expected


def test_turn_length_adds_the_fade_tail_only_to_a_looping_piece():
    assert turn_length(None, 60.0, (30.0, 120.0), loop_s=20.0, tail_s=0.6) == 60.6
    assert turn_length(None, 60.0, (30.0, 120.0), loop_s=None, tail_s=0.6) == 60.0


def test_loops_for_rounds_to_the_nearest_whole_loop_at_least_one():
    assert [loops_for(60, 22.5), loops_for(60, 26), loops_for(60, 200), loops_for(60, 0.1)] == [3, 2, 1, 99]


@pytest.mark.parametrize(
    ("armed", "hold", "reading", "expected"),
    [(True, False, True, 11.0), (True, False, False, 10.0), (True, True, True, 10.0), (False, False, True, 10.0)],
)
def test_turn_clock_runs_only_while_armed_not_held_and_reading(armed, hold, reading, expected):
    assert advance(10.0, 1.0, armed=armed, hold=hold, reading=reading) == expected


BASE = {"armed": True, "started": True, "hold": False, "reading": True, "on_wall": "a", "turn_s": 60.0,
        "cue_lead_s": 15.0, "next_id": "b", "cued": None}


@pytest.mark.parametrize(
    ("name", "overrides", "expected"),
    [
        ("too early to cue", {"elapsed_s": 44.9}, None),
        ("cue at turn end - cue_lead_s", {"elapsed_s": 45.0}, Cue("b")),
        ("cued, not yet time", {"elapsed_s": 59.9, "cued": "b"}, None),
        ("go at turn end", {"elapsed_s": 60.0, "cued": "b"}, Go("b")),
        ("a turn end with nothing cued cues first, no blind go", {"elapsed_s": 70.0}, Cue("b")),
        ("a different piece became next: cue that one", {"elapsed_s": 50.0, "cued": "old"}, Cue("b")),
        ("a cue on its way isn't repeated", {"elapsed_s": 50.0, "cue_pending": "b"}, None),
        ("nothing different to play means no go", {"elapsed_s": 500.0, "next_id": "a", "cued": "a"}, None),
        ("nothing at all to play", {"elapsed_s": 500.0, "next_id": None}, None),
        ("hold", {"elapsed_s": 60.0, "cued": "b", "hold": True}, None),
        ("not reading", {"elapsed_s": 60.0, "cued": "b", "reading": False}, None),
        ("disarmed", {"elapsed_s": 60.0, "cued": "b", "armed": False}, None),
        ("before Start the first piece is cued, never sent",
         {"started": False, "on_wall": None, "elapsed_s": 0.0}, Cue("b")),
        ("before Start, cued: wait for the human",
         {"started": False, "on_wall": None, "elapsed_s": 0.0, "cued": "b"}, None),
        ("started with an empty wall (the piece's re-cue failed): next piece goes at once",
         {"on_wall": None, "elapsed_s": 0.0, "cued": "b"}, Go("b")),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_decide(name, overrides, expected):
    assert decide(WallState(**{**BASE, **overrides})) == expected


# -- a new piece gets the floor (wall.Fresh) --------------------------------------------------------------------------
FRESH = Fresh(linger_x=2.0, every=3, window_s=900.0, cut_in_s=20.0)


def shown(id, first, last=None, **kw):
    return Piece(id, "played", started_seq=1, first_played_at=first, last_played_at=last or first, **kw)


def test_the_spotlight_is_the_newest_piece_shown_within_the_window():
    pieces = [shown("old", 0.0), shown("newer", 100.0), Piece("unshown", "ready", started_seq=9)]
    assert spotlight(pieces, 200.0, FRESH) == "newer"
    assert spotlight(pieces, 1000.0, FRESH) is None, "past the window: the plain cycle"
    assert spotlight(pieces, 200.0, Fresh()) is None, "switched off"


def test_a_switched_off_newest_piece_gives_the_spotlight_to_nobody():
    assert spotlight([shown("old", 0.0), shown("newer", 100.0, removed=True)], 200.0, FRESH) is None


def test_the_newest_piece_comes_back_every_third_turn_then_the_cycle_resumes():
    pieces = {i: shown(i, float(n), float(n)) for n, i in enumerate(["a", "b", "c", "d"])}
    pieces["s"] = shown("s", 10.0, 10.0)
    on, order = "s", []
    for t in range(11, 20):
        on = next_piece(list(pieces.values()), on, now=float(t), fresh=FRESH)
        p = pieces[on]
        pieces[on] = Piece(on, "played", started_seq=1, first_played_at=p.first_played_at, last_played_at=float(t))
        order.append(on)
    assert order == ["a", "b", "s", "c", "d", "s", "a", "b", "s"]
    on, later = "s", []
    for t in range(2000, 2005):  # the window is over: s waits its turn like every other piece
        on = next_piece(list(pieces.values()), on, now=float(t), fresh=FRESH)
        p = pieces[on]
        pieces[on] = Piece(on, "played", started_seq=1, first_played_at=p.first_played_at, last_played_at=float(t))
        later.append(on)
    assert later == ["c", "d", "a", "b", "s"]


def test_a_new_piece_still_goes_ahead_of_the_spotlight():
    pieces = [shown("a", 0.0), shown("b", 1.0), shown("s", 5.0, 5.0), Piece("new", "ready", started_seq=9)]
    assert next_piece(pieces, "b", now=10.0, fresh=FRESH) == "new"


def test_a_lingering_first_turn_is_whole_loops_of_twice_the_target_but_not_an_operators_count():
    assert turn_length(None, 60.0, (30.0, 120.0), loop_s=20.0, stretch=2.0) == 120.0
    assert turn_length(None, 60.0, (30.0, 120.0), loop_s=20.0, operator_loops=2, stretch=2.0) == 40.0
    assert turn_length(None, 60.0, (30.0, 120.0), 45.0, stretch=2.0) == 45.0


@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [("ends at the first loop end past the floor", (60.0, 20.0, 0.0, 15.0, 7.0), 21.0),
     ("and past the moment the new piece can be cued", (60.0, 20.0, 30.0, 15.0, 7.0), 49.0),
     ("never later than the full turn", (60.0, 20.0, 55.0, 15.0, 7.0), 60.0),
     ("no clip: plain seconds", (60.0, 20.0, 10.0, 15.0, None), 25.0)],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_contested_length(name, args, expected):
    full, floor, contested, lead, loop = args
    assert contested_length(full, floor, contested, lead, loop_s=loop) == expected
