"""The state table is a contract other lanes rely on; so is the seed gig file."""

import re
import sqlite3
from pathlib import Path

import pytest

from crowd_conductor.settings import load_gig
from crowd_conductor.store import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "gig.sqlite")
    yield s
    s.close()


def idea_in(store, state, id="a"):
    store.add_idea(id, "d", "n", "p", [], 1.0)
    path = {"waiting": [], "making": ["making"], "ready": ["making", "ready"], "failed": ["failed"],
            "withdrawn": ["withdrawn"], "expired": ["expired"]}[state]
    for step in path:
        store.transition(id, step)


@pytest.mark.parametrize(
    ("state", "to"),
    [("waiting", "ready"), ("waiting", "on_wall"), ("making", "on_wall"), ("failed", "making"),
     ("withdrawn", "waiting"), ("expired", "making"), ("ready", "making"), ("ready", "waiting")],
)
def test_illegal_moves_are_refused(store, state, to):
    idea_in(store, state)
    with pytest.raises(ValueError):
        store.transition("a", to)
    assert store.idea("a")["state"] == state


def test_started_seq_is_set_once_and_kept(store):
    idea_in(store, "waiting", "a")
    idea_in(store, "waiting", "b")
    assert store.lock_place("a") == 1
    assert store.lock_place("b") == 2
    assert store.lock_place("a") == 1
    assert store.started_counts() == {"d": 2}


def test_a_replay_leaves_the_idea_played_and_counts(store):
    idea_in(store, "ready", "a")
    store.ensure_piece("a", "/x")
    assert store.begin_turn("a", 10.0) == "new"
    assert store.idea("a")["state"] == "on_wall"
    idea_in(store, "ready", "b")
    store.ensure_piece("b", "/y")
    store.begin_turn("b", 70.0)
    assert store.idea("a")["state"] == "played"
    assert store.begin_turn("a", 130.0, "skip") == "replay"
    assert store.idea("a")["state"] == "played"
    assert store.idea("b")["state"] == "played"
    assert store.piece("a")["replays"] == 1
    assert [t["ended_by"] for t in store.turns()] == ["next", "skip", None]


def test_a_layer_edit_touches_only_that_layer(store):
    idea_in(store, "making")
    store.ensure_piece("a", "/x")
    store.set_layer("a", "one", {"effect": "tint"})
    store.set_layer("a", "two", {"effect": "flash"})
    store.set_layer("a", "one", {"effect": "wobble"})
    assert [(ly["id"], ly["effect"]) for ly in store.piece("a")["draft"]["layers"]] == [("one", "wobble"), ("two", "flash")]
    assert [ly["id"] for ly in store.set_layer("a", "one", None)] == ["two"]


def test_a_gig_file_from_before_the_piece_library_opens_and_takes_a_set_time(tmp_path):
    old = sqlite3.connect(tmp_path / "gig.sqlite")
    old.execute("CREATE TABLE pieces(idea TEXT PRIMARY KEY, dir TEXT NOT NULL, draft TEXT NOT NULL DEFAULT "
                "'{\"layers\": []}', submitted_at REAL, turn_s REAL, stills TEXT NOT NULL DEFAULT '[]', "
                "replays INTEGER NOT NULL DEFAULT 0, last_played_at REAL, deprioritized INTEGER NOT NULL DEFAULT 0, "
                "removed INTEGER NOT NULL DEFAULT 0)")
    old.execute("INSERT INTO pieces(idea, dir) VALUES ('a', '/x')")
    old.commit()
    old.close()
    store = Store(tmp_path / "gig.sqlite")
    assert store.piece("a")["operator_turn_s"] is None
    store.set_operator_turn("a", 75.0)
    assert store.piece("a")["operator_turn_s"] == 75.0
    store.close()


def test_the_first_shows_gig_file_loads():
    gig = load_gig("chateau-2026-11")
    assert gig.agent["show"], "a gig names the show it plays"
    assert set(gig.public) >= {"title", "starts_at", "ends_at", "cooldown_s", "max_waiting", "max_images", "prompt_max"}
    assert "upsert_layer" not in gig.agent["tools"], "tools a Maker must never have (D5)"


def test_the_qr_switch_survives_yaml():
    """YAML reads a bare `on:` key as true. The overlay would then raise on every scheduler tick, and the wall never moves."""
    assert load_gig("chateau-2026-11").agent["qr"]["on"] is False


def test_a_gig_file_missing_a_setting_says_which(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWD_GIGS_DIR", str(tmp_path))
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "gig.yaml").write_text("agent: { show: x }\n")
    with pytest.raises(ValueError, match="turn_s"):
        load_gig("bad")


def test_the_makers_effort_is_set_in_the_gig_file_and_reaches_claude(tmp_path, monkeypatch):
    from crowd_conductor.maker import build_argv

    seed = (Path(__file__).parents[2] / "gigs/chateau-2026-11/gig.yaml").read_text()
    monkeypatch.setenv("CROWD_GIGS_DIR", str(tmp_path))
    for name, effort in (("good", "medium"), ("bad", "loud")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "gig.yaml").write_text(re.sub(r"(?m)^  effort: \S+", f"  effort: {effort}", seed))
    assert load_gig("good").agent["effort"] == "medium"
    with pytest.raises(ValueError, match="effort"):
        load_gig("bad")
    argv = build_argv("claude", "p", Path("m.json"), Path("i.md"), [], "claude-sonnet-5-5", "medium")
    assert argv[argv.index("--effort") + 1] == "medium" and argv[argv.index("--model") + 1] == "claude-sonnet-5-5"
    assert "--effort" not in build_argv("claude", "p", Path("m.json"), Path("i.md"), [], "m"), "unset: the CLI default"


def test_render_limits_default_are_set_live_and_reach_the_makers_limits_line(tmp_path, monkeypatch):
    from crowd_conductor.dispatcher import MakerJob
    from crowd_conductor.maker import _counts
    from crowd_conductor.settings import Settings

    seed = (Path(__file__).parents[2] / "gigs/chateau-2026-11/gig.yaml").read_text()
    monkeypatch.setenv("CROWD_GIGS_DIR", str(tmp_path))
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "gig.yaml").write_text(re.sub(r"(?m)^  renders: .*\n", "", seed))
    settings = Settings(load_gig("old"), Store(tmp_path / "g.sqlite"))
    assert settings.current().renders == {"keyframes": 5, "videos": 4, "keyframe_rerolls": 1, "video_rerolls": 0}
    settings.set("renders.videos", 2)
    with pytest.raises(ValueError, match="whole number"):
        settings.set("renders.keyframes", 2.5)
    line = _counts(settings.current().renders)
    assert line == "at most 5 keyframes (1 reroll each), at most 2 video renders (no rerolls)"
    assert MakerJob.__dataclass_fields__["renders"].default_factory()["keyframes"] == 5
