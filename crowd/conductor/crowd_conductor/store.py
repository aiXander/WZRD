"""`gig.sqlite`, the only code that touches it (D5a).

A restart resumes from this file alone. Single-process and single-thread: every method is one short
transaction on the asyncio thread.

Beyond the spec's schema: `ideas.inbox` (re-encoded image paths; NULL until they're downloaded, so the
Dispatcher can't start an idea whose images aren't there yet) and `ideas.rev` / `synced_rev` (what still has to
go to the cloud: a change made while a sync is in flight stays unsent, a lost response resends).

The Console's piece library writes two things per piece: `pieces.removed` (the operator's active/disabled switch, the
same flag Remove sets, so a disabled piece is out of every queue and replay) and `pieces.operator_turn_s` (the
operator's turn length for that piece, which beats the Maker's own `turn_s` hint) or `pieces.operator_loops` (the
operator's count of whole loops, for a piece with a clip). `pieces.loop_s` is the piece's measured loop (`loops.py`;
NULL = not measured yet, 0 = no clip). A file from before any of these gets the column on open.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS ideas(
  id TEXT PRIMARY KEY, device TEXT NOT NULL, nickname TEXT, prompt TEXT, images TEXT, inbox TEXT,
  created_at REAL NOT NULL, state TEXT NOT NULL, note TEXT, title TEXT, started_seq INTEGER UNIQUE,
  attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
  rev INTEGER NOT NULL DEFAULT 1, synced_rev INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS pieces(
  idea TEXT PRIMARY KEY, dir TEXT NOT NULL, draft TEXT NOT NULL DEFAULT '{"layers": []}', submitted_at REAL,
  turn_s REAL, stills TEXT NOT NULL DEFAULT '[]', replays INTEGER NOT NULL DEFAULT 0, last_played_at REAL,
  deprioritized INTEGER NOT NULL DEFAULT 0, removed INTEGER NOT NULL DEFAULT 0, operator_turn_s REAL,
  operator_loops INTEGER, loop_s REAL);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, idea TEXT NOT NULL, attempt INTEGER NOT NULL, token TEXT NOT NULL UNIQUE, pid INTEGER,
  started REAL NOT NULL, ended REAL, outcome TEXT, claude_usd REAL, turns INTEGER, init_ok INTEGER);
CREATE TABLE IF NOT EXISTS turns(
  id INTEGER PRIMARY KEY, piece TEXT NOT NULL, kind TEXT NOT NULL, started_at REAL NOT NULL, ended_at REAL,
  ended_by TEXT);
CREATE TABLE IF NOT EXISTS spend(job TEXT PRIMARY KEY, idea TEXT NOT NULL, tool TEXT, usd REAL, status TEXT);
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
"""

# D5a's idea state table. `ready -> failed` covers a removed piece and a failed cue, `making -> expired` an idea
# left with no running Maker when the gig closes.
TRANSITIONS: dict[str, set[str]] = {
    "waiting": {"making", "failed", "withdrawn", "expired"},
    "making": {"ready", "waiting", "failed", "withdrawn", "expired"},
    "ready": {"on_wall", "failed", "withdrawn"},
    "on_wall": {"played"},
    "played": set(),
    "failed": set(),
    "withdrawn": set(),
    "expired": set(),
}
# Before the wall: a phone may withdraw it, and the operator's remove stops its run. Twin: the web's NOT_WITHDRAWABLE
# (crowd/web/src/lib/contract.ts), which is every other state.
WITHDRAWABLE = ("waiting", "making", "ready")


def _idea(row: sqlite3.Row) -> dict:
    out = dict(row)
    out["images"] = json.loads(out["images"] or "[]")
    out["inbox"] = json.loads(out["inbox"]) if out["inbox"] is not None else None
    return out


def _piece(row: sqlite3.Row) -> dict:
    out = dict(row)
    out["draft"] = json.loads(out["draft"])
    out["stills"] = json.loads(out["stills"])
    out["deprioritized"] = bool(out["deprioritized"])
    out["removed"] = bool(out["removed"])
    return out


class Store:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.db = sqlite3.connect(self.path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        columns = {r["name"] for r in self.db.execute("PRAGMA table_info(pieces)")}
        for column, kind in (("operator_turn_s", "REAL"), ("operator_loops", "INTEGER"), ("loop_s", "REAL")):
            if column not in columns:  # a gig.sqlite from before the Console's piece library or turns in loops
                self.db.execute(f"ALTER TABLE pieces ADD COLUMN {column} {kind}")

    def close(self) -> None:
        self.db.close()

    def _tx(self) -> _Tx:
        return _Tx(self.db)

    # -- kv ---------------------------------------------------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        row = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set(self, key: str, value: Any) -> None:
        self.db.execute("INSERT INTO kv(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (key, json.dumps(value)))

    def delete(self, key: str) -> None:
        self.db.execute("DELETE FROM kv WHERE key=?", (key,))

    # -- ideas ------------------------------------------------------------------------------------------------------
    def add_idea(self, id: str, device: str, nickname: str | None, prompt: str, images: list[str],
                 created_at: float) -> bool:
        """A new idea, as `waiting`. The cloud resends until it hears a state back, so a known id only marks
        the idea unsent again; returns False."""
        if self.db.execute("SELECT 1 FROM ideas WHERE id=?", (id,)).fetchone():
            self.db.execute("UPDATE ideas SET rev=rev+1 WHERE id=?", (id,))
            return False
        inbox = "[]" if not images else None
        self.db.execute(
            "INSERT INTO ideas(id, device, nickname, prompt, images, inbox, created_at, state) "
            "VALUES (?,?,?,?,?,?,?, 'waiting')", (id, device, nickname, prompt, json.dumps(images), inbox, created_at))
        return True

    def idea(self, id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM ideas WHERE id=?", (id,)).fetchone()
        return _idea(row) if row else None

    def ideas(self, states: Iterable[str] | None = None) -> list[dict]:
        if states is None:
            rows = self.db.execute("SELECT * FROM ideas ORDER BY created_at, id").fetchall()
        else:
            states = list(states)
            marks = ",".join("?" * len(states))
            rows = self.db.execute(f"SELECT * FROM ideas WHERE state IN ({marks}) ORDER BY created_at, id",
                                   states).fetchall()
        return [_idea(r) for r in rows]

    def transition(self, id: str, to: str, *, note: str | None = None, error: str | None = None) -> None:
        row = self.db.execute("SELECT state FROM ideas WHERE id=?", (id,)).fetchone()
        if row is None:
            raise KeyError(f"no idea {id!r}")
        if to not in TRANSITIONS[row["state"]]:
            raise ValueError(f"idea {id}: {row['state']} -> {to} is not a legal move")
        self.db.execute("UPDATE ideas SET state=?, note=COALESCE(?, note), error=COALESCE(?, error), rev=rev+1 "
                        "WHERE id=?", (to, note, error, id))

    def set_note(self, id: str, note: str) -> None:
        self.db.execute("UPDATE ideas SET note=?, rev=rev+1 WHERE id=?", (note, id))

    def set_inbox(self, id: str, paths: list[str]) -> None:
        self.db.execute("UPDATE ideas SET inbox=? WHERE id=?", (json.dumps(paths), id))

    def lock_place(self, id: str) -> int:
        """`started_seq` is set once and kept: this is the lock on an idea's place."""
        with self._tx() as c:
            row = c.execute("SELECT started_seq FROM ideas WHERE id=?", (id,)).fetchone()
            if row["started_seq"] is not None:
                return row["started_seq"]
            seq = c.execute("SELECT COALESCE(MAX(started_seq), 0) + 1 AS n FROM ideas").fetchone()["n"]
            c.execute("UPDATE ideas SET started_seq=? WHERE id=?", (seq, id))
            return seq

    def charge_attempt(self, id: str) -> int:
        self.db.execute("UPDATE ideas SET attempts=attempts+1 WHERE id=?", (id,))
        return self.db.execute("SELECT attempts FROM ideas WHERE id=?", (id,)).fetchone()["attempts"]

    def started_counts(self) -> dict[str, int]:
        rows = self.db.execute("SELECT device, COUNT(*) AS n FROM ideas WHERE started_seq IS NOT NULL GROUP BY device")
        return {r["device"]: r["n"] for r in rows}

    # -- what the cloud hasn't heard yet ----------------------------------------------------------------------------
    def unsent(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT i.id, i.state, i.note, i.title, i.rev, COALESCE(p.stills, '[]') AS stills "
            "FROM ideas i LEFT JOIN pieces p ON p.idea = i.id WHERE i.rev != i.synced_rev").fetchall()
        return [{**dict(r), "stills": json.loads(r["stills"])} for r in rows]

    def mark_sent(self, revs: dict[str, int]) -> None:
        with self._tx() as c:
            c.executemany("UPDATE ideas SET synced_rev=? WHERE id=?", [(rev, id) for id, rev in revs.items()])

    # -- pieces -----------------------------------------------------------------------------------------------------
    def ensure_piece(self, idea: str, dir: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO pieces(idea, dir) VALUES (?, ?)", (idea, dir))

    def piece(self, idea: str) -> dict | None:
        row = self.db.execute("SELECT * FROM pieces WHERE idea=?", (idea,)).fetchone()
        return _piece(row) if row else None

    def set_layer(self, idea: str, layer_id: str, layer: dict | None) -> list[dict]:
        """One layer of the draft (`None` removes it), the `crowd_layer` verb. Returns the draft's layers."""
        with self._tx() as c:
            draft = json.loads(c.execute("SELECT draft FROM pieces WHERE idea=?", (idea,)).fetchone()["draft"])
            layers = [x for x in draft["layers"] if x.get("id") != layer_id] if layer is None else draft["layers"]
            if layer is not None:
                new = {**layer, "id": layer_id}
                at = next((i for i, x in enumerate(layers) if x.get("id") == layer_id), None)
                if at is None:
                    layers.append(new)
                else:
                    layers[at] = new
            draft["layers"] = layers
            c.execute("UPDATE pieces SET draft=? WHERE idea=?", (json.dumps(draft), idea))
            return layers

    def submit_piece(self, idea: str, title: str, note: str, turn_s: float | None, now: float) -> None:
        """The Gate passed: `making -> ready`."""
        with self._tx() as c:
            row = c.execute("SELECT state FROM ideas WHERE id=?", (idea,)).fetchone()
            if row is None or row["state"] != "making":
                raise ValueError(f"idea {idea} isn't being made (state {row['state'] if row else None})")
            c.execute("UPDATE ideas SET state='ready', title=?, note=?, rev=rev+1 WHERE id=?", (title, note, idea))
            c.execute("UPDATE pieces SET submitted_at=?, turn_s=? WHERE idea=?", (now, turn_s, idea))

    def set_stills(self, idea: str, stills: list[str]) -> None:
        with self._tx() as c:
            c.execute("UPDATE pieces SET stills=? WHERE idea=?", (json.dumps(stills), idea))
            c.execute("UPDATE ideas SET rev=rev+1 WHERE id=?", (idea,))

    def flag_piece(self, idea: str, *, deprioritized: bool | None = None, removed: bool | None = None) -> None:
        if deprioritized is not None:
            self.db.execute("UPDATE pieces SET deprioritized=? WHERE idea=?", (int(deprioritized), idea))
        if removed is not None:
            self.db.execute("UPDATE pieces SET removed=? WHERE idea=?", (int(removed), idea))

    def set_operator_turn(self, idea: str, seconds: float | None) -> None:
        """The operator's turn length for one piece; None goes back to the normal rule."""
        self.db.execute("UPDATE pieces SET operator_turn_s=? WHERE idea=?", (seconds, idea))

    def set_operator_loops(self, idea: str, loops: int | None) -> None:
        """The operator's count of whole loops for one piece; None goes back to the normal rule."""
        self.db.execute("UPDATE pieces SET operator_loops=? WHERE idea=?", (loops, idea))

    def set_loop(self, idea: str, loop_s: float) -> None:
        self.db.execute("UPDATE pieces SET loop_s=? WHERE idea=?", (loop_s, idea))

    def wall_pieces(self) -> list[dict]:
        """Every submitted piece with the idea fields the wall logic needs, and when its first turn began."""
        rows = self.db.execute(
            "SELECT p.*, i.state, i.started_seq, i.title, i.nickname, "
            "(SELECT MIN(t.started_at) FROM turns t WHERE t.piece = p.idea AND t.kind = 'new') AS first_played_at "
            "FROM pieces p JOIN ideas i ON i.id = p.idea WHERE p.submitted_at IS NOT NULL").fetchall()
        return [_piece(r) for r in rows]

    # -- turns ------------------------------------------------------------------------------------------------------
    def open_turn(self) -> dict | None:
        row = self.db.execute("SELECT * FROM turns WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def turns(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM turns ORDER BY id").fetchall()]

    def begin_turn(self, piece: str, now: float, ended_by: str = "next") -> str:
        """`feed.go` was acknowledged: end the turn on the wall and start this piece's. Returns its kind.
        A replay leaves the idea `played`; it shows as `wall.now` with `replay: true`."""
        with self._tx() as c:
            self._end_turn(c, now, ended_by)
            state = c.execute("SELECT state FROM ideas WHERE id=?", (piece,)).fetchone()["state"]
            kind = "new" if state == "ready" else "replay"
            if kind == "new":
                c.execute("UPDATE ideas SET state='on_wall', rev=rev+1 WHERE id=?", (piece,))
                c.execute("UPDATE pieces SET last_played_at=? WHERE idea=?", (now, piece))
            else:
                c.execute("UPDATE pieces SET last_played_at=?, replays=replays+1 WHERE idea=?", (now, piece))
            c.execute("INSERT INTO turns(piece, kind, started_at) VALUES (?, ?, ?)", (piece, kind, now))
        return kind

    def end_turn(self, now: float, ended_by: str) -> None:
        with self._tx() as c:
            self._end_turn(c, now, ended_by)

    @staticmethod
    def _end_turn(c: sqlite3.Connection, now: float, ended_by: str) -> None:
        c.execute("UPDATE ideas SET state='played', rev=rev+1 WHERE state='on_wall'")
        c.execute("UPDATE turns SET ended_at=?, ended_by=? WHERE ended_at IS NULL", (now, ended_by))

    # -- runs -------------------------------------------------------------------------------------------------------
    def start_run(self, idea: str, attempt: int, token: str, now: float) -> int:
        cur = self.db.execute("INSERT INTO runs(idea, attempt, token, started) VALUES (?,?,?,?)",
                              (idea, attempt, token, now))
        return int(cur.lastrowid)

    def set_run(self, run_id: int, **fields: Any) -> None:
        allowed = {"pid", "init_ok", "claude_usd", "turns"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if sets:
            self.db.execute(f"UPDATE runs SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?",
                            (*sets.values(), run_id))

    def end_run(self, run_id: int, outcome: str, now: float, claude_usd: float | None = None,
                turns: int | None = None) -> None:
        self.db.execute("UPDATE runs SET ended=?, outcome=?, claude_usd=COALESCE(?, claude_usd), "
                        "turns=COALESCE(?, turns) WHERE id=?", (now, outcome, claude_usd, turns, run_id))

    def open_runs(self, idea: str | None = None) -> list[dict]:
        if idea is None:
            rows = self.db.execute("SELECT * FROM runs WHERE ended IS NULL ORDER BY id").fetchall()
        else:
            rows = self.db.execute("SELECT * FROM runs WHERE ended IS NULL AND idea=? ORDER BY id", (idea,)).fetchall()
        return [dict(r) for r in rows]

    def runs(self, idea: str | None = None) -> list[dict]:
        if idea is None:
            return [dict(r) for r in self.db.execute("SELECT * FROM runs ORDER BY id").fetchall()]
        return [dict(r) for r in self.db.execute("SELECT * FROM runs WHERE idea=? ORDER BY id", (idea,)).fetchall()]

    def open_run_by_token(self, token: str) -> dict | None:
        """Token -> run, for the Maker tools. Only a run still open: an ended Maker's token is dead."""
        row = self.db.execute("SELECT * FROM runs WHERE token=? AND ended IS NULL", (token,)).fetchone()
        return dict(row) if row else None

    def mean_make_s(self) -> float | None:
        """This night's measured time from a piece's first run to its hand-in, for ETAs."""
        row = self.db.execute(
            "SELECT AVG(p.submitted_at - (SELECT MIN(r.started) FROM runs r WHERE r.idea = p.idea)) AS s "
            "FROM pieces p WHERE p.submitted_at IS NOT NULL").fetchone()
        return row["s"]

    def claude_usd(self) -> float:
        return float(self.db.execute("SELECT COALESCE(SUM(claude_usd), 0) AS s FROM runs").fetchone()["s"])

    # -- spend ------------------------------------------------------------------------------------------------------
    def upsert_spend(self, job: str, idea: str, tool: str | None, usd: float, status: str | None) -> None:
        self.db.execute(
            "INSERT INTO spend(job, idea, tool, usd, status) VALUES (?,?,?,?,?) "
            "ON CONFLICT(job) DO UPDATE SET usd=excluded.usd, status=excluded.status",
            (job, idea, tool, usd, status))

    def idea_usd(self, idea: str) -> float:
        return float(self.db.execute("SELECT COALESCE(SUM(usd), 0) AS s FROM spend WHERE idea=?",
                                     (idea,)).fetchone()["s"])

    def gig_usd(self) -> float:
        return float(self.db.execute("SELECT COALESCE(SUM(usd), 0) AS s FROM spend").fetchone()["s"])

    def spend_rows(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM spend").fetchall()]

    def active_jobs(self, idea: str) -> list[str]:
        rows = self.db.execute("SELECT job FROM spend WHERE idea=? AND status IN ('running', 'queued')", (idea,))
        return [r["job"] for r in rows]


class _Tx:
    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db

    def __enter__(self) -> sqlite3.Connection:
        self.db.execute("BEGIN IMMEDIATE")
        return self.db

    def __exit__(self, exc_type, exc, tb) -> None:
        self.db.execute("ROLLBACK" if exc_type else "COMMIT")
