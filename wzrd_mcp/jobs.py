"""Render jobs and the daily spend cap (`jobs` table).

Every call of a tool registered with `render=True` is one job row: started
by `logged_tool`, finished with its outputs and recorded cost. A job whose
process died before `ended` was written reads **lost**. The spend cap is
daily and global: today's (local midnight on) `est_usd` over all jobs —
running (and lost) ones count with their pre-estimate, so a parallel batch
can't overshoot.

What a finished job counts is the money as closely as the hub can know it
(`finish`): a done job its recorded cost; a failed or cancelled one $0 if
the provider never got the call (no remote handle was registered: refused,
queued, or failed before the submit), else its pre-estimate (the provider
may have billed the work it did, and the hub can't tell). A tool that learns
real charges as they happen (`charge`: Nano Banana's usage per response,
filtered ones included) counts at least those, whichever way it ends.

`wait=false`: `logged_tool` runs the body as an asyncio task in this
process and replies as soon as the call is **submitted** — the tool passed
its checks (`check_spend`, or an explicit `submitted()`) — or finishes,
whichever comes first. A tool that starts a remote call registers it with
`set_remote` so `cancel` can stop the remote side too (Modal
`FunctionCall.cancel`, FAL `cancel`, the local TextureFlow server's
`/cancel`); Nano Banana has no remote handle, so
cancelling only drops the request.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import threading
import time
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Awaitable, Callable, Optional

from fastmcp.exceptions import ToolError

from . import identity, library
from .tf_spec import OUTPUT_SIZE

DEFAULT_DAILY_CAP_USD = 20.0
WARN_AT = 0.8
ETA_SAMPLES = 20

#: The job of the tool call running in this context (None outside a render call).
current_job: ContextVar[Optional[str]] = ContextVar("wzrd_current_job", default=None)
#: Who started the call: "agent" (an MCP tool call) or "app" (`/api/render`).
current_by: ContextVar[str] = ContextVar("wzrd_job_by", default="agent")

#: Size args per tool: jobs with the same values share an ETA.
SIZE_ARGS = {
    "texture_flow": (*OUTPUT_SIZE, "n_seconds", "use_upscale", "upscale_esrgan", "n_steps", "recipe"),
    "nano_banana": ("resolution", "num_images", "thinking_level"),
    "kling_v25_image_to_video": ("duration",),
    "kling_v3_image_to_video": ("duration", "generate_audio"),
    "pika_h3_image_to_video": ("duration", "resolution"),
    "make_playable": ("codec",),
    "smooth_clip": ("factor",),
}

# Pre-call cost estimates per render tool, args -> USD (registered by the
# tool modules; `/api/estimate` and the tools' own `check_spend` share them).
ESTIMATORS: dict[str, Callable[[dict], float]] = {}

# In-process runtime of detached / cancellable jobs.
_tasks: dict[str, asyncio.Task] = {}
# job → USD its provider reported charging so far (`charge`).
_charged: dict[str, float] = {}
_cancellers: dict[str, Callable[[], Awaitable[Any]]] = {}
_submitted: dict[str, asyncio.Event] = {}
# job → when each of its waits began (a `num_images=4` call waits up to four times over).
_net_waits: dict[str, list[float]] = {}

# Bumped on every job change; `/api/jobs` long-polls on it.
_version = 0
_version_lock = threading.Lock()


def _bump() -> None:
    global _version
    with _version_lock:
        _version += 1


def version() -> int:
    return _version


def bump() -> None:
    """Wake `/api/jobs` long-polls without a row change (progress moving with time)."""
    _bump()


def size_key(tool: str, args: dict) -> str:
    return json.dumps({k: args.get(k) for k in SIZE_ARGS.get(tool, ())}, sort_keys=True)


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------
def start(tool: str, args: dict, *, by: str = "agent", session: Optional[str] = None,
          project: Optional[str] = None, dest: Optional[str] = None) -> str:
    job = identity.new_id("j_")
    with library.tx() as c:
        c.execute(
            "INSERT INTO jobs(id, tool, args, by, session, pid, started, dest, size_key, project) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (job, tool, library.dumps(args), by, session, os.getpid(), time.time(), dest,
             size_key(tool, args), project),
        )
    _bump()
    return job


def update(job: str, **fields: Any) -> None:
    allowed = {"est_usd", "remote", "dest", "backend", "lane_rank", "progress", "filing"}
    sets = {k: v for k, v in fields.items() if k in allowed}
    if not sets:
        return
    with library.tx() as c:
        c.execute(f"UPDATE jobs SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?", (*sets.values(), job))
    _bump()


def charge(usd: float) -> None:
    """The running job's provider charged *usd* (a call it answered, even without a usable output)."""
    if job := current_job.get():
        _charged[job] = _charged.get(job, 0.0) + float(usd)


def finish(job: str, *, ok: bool, error: Optional[str] = None, outputs: Optional[list[str]] = None,
           est_usd: Optional[float] = None, cancelled: bool = False) -> None:
    """End *job*. Its cost for the cap (module docstring): done → *est_usd* (the recorded cost, else
    the pre-estimate); failed or cancelled → the pre-estimate if a remote call was registered, else $0;
    either way at least what `charge` reported."""
    now = time.time()
    charged = _charged.pop(job, None)
    with library.tx() as c:
        row = c.execute("SELECT started, est_usd, remote FROM jobs WHERE id=?", (job,)).fetchone()
        if not row:
            return
        if ok:
            cost = float(est_usd if est_usd is not None else row["est_usd"])
        else:  # never reached the provider: nothing was billed
            cost = float(row["est_usd"]) if row["remote"] else 0.0
        if charged is not None:
            cost = max(cost, charged)
        c.execute(
            "UPDATE jobs SET ended=?, ok=?, error=?, outputs=?, est_usd=?, duration_s=?, cancelled=? WHERE id=?",
            (now, int(ok), error, library.dumps(outputs or []), round(cost, 4),
             round(now - row["started"], 2), int(cancelled), job),
        )
    _bump()


def move_job(job: str, backend: str, est_usd: float) -> None:
    """A queued texture_flow job changed lane (tf_queue.move): backend, pre-estimate and its args' backend."""
    with library.tx() as c:
        row = c.execute("SELECT args FROM jobs WHERE id=?", (job,)).fetchone()
        args = {**library._loads(row["args"] if row else None, {}), "backend": backend}
        c.execute("UPDATE jobs SET backend=?, est_usd=?, args=? WHERE id=?",
                  (backend, est_usd, library.dumps(args), job))
    _bump()


def adopt(job: str) -> None:
    """This process takes over a job a previous hub left running (tf_queue.adopt_all)."""
    with library.tx() as c:
        c.execute("UPDATE jobs SET pid=? WHERE id=?", (os.getpid(), job))
    _bump()


def track(job: str, task: asyncio.Task) -> None:
    """Run *job* as this hub's *task* (what `cancel` stops; tf_queue.adopt_all's adopted jobs)."""
    _tasks[job] = task


def tracked(job: str) -> bool:
    """This hub runs *job* as a task."""
    return job in _tasks


def net_wait_begin() -> None:
    """The running job is sitting out a network outage (`netwait`); `/api/jobs` shows `net_wait_s`."""
    if job := current_job.get():
        _net_waits.setdefault(job, []).append(time.time())
        _bump()


def net_wait_end() -> None:
    job = current_job.get()
    if job and job in _net_waits:
        _net_waits[job].pop()
        if not _net_waits[job]:
            del _net_waits[job]
        _bump()


def _alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _col(row: Any, name: str) -> Any:
    try:
        return row[name]
    except (IndexError, KeyError):
        return None


#: A job still at work: rendering, or waiting in a TextureFlow lane (status_of's live states).
ACTIVE = ("running", "queued")
#: A job whose row has no end yet: at work, or lost (its process died mid-render).
UNENDED = (*ACTIVE, "lost")


def status_of(row: Any) -> str:
    if row["ended"] is None:
        if not _alive(row["pid"]):
            return "lost"
        # queued = waiting in a TextureFlow lane, not rendering yet (tf_queue sets lane_rank while it waits)
        return "queued" if _col(row, "lane_rank") is not None else "running"
    if row["cancelled"]:
        return "cancelled"
    return "done" if row["ok"] else "failed"


def _job_dict(row: Any) -> dict:
    st = status_of(row)
    out = {
        "job": row["id"], "tool": row["tool"], "status": st, "by": row["by"],
        "args": library._loads(row["args"], {}), "started": row["started"], "ended": row["ended"],
        "duration_s": row["duration_s"], "est_usd": row["est_usd"], "error": row["error"],
        "outputs": library._loads(row["outputs"], []), "dest": row["dest"], "project": row["project"],
        "session": row["session"],
    }
    filing = library._loads(_col(row, "filing"), None)
    if filing:  # add_to_deck(<job id>): where its outputs go when it finishes, or why nothing went
        out["filing"] = filing
    if st in ACTIVE:
        out["elapsed_s"] = round(time.time() - row["started"], 1)
        if row["id"] in _net_waits:
            out["net_wait_s"] = round(time.time() - min(_net_waits[row["id"]]), 1)
    if row["tool"] == "texture_flow":
        out.update(_tf_fields(row, st, out["args"]))
        if st in ACTIVE:
            out["eta_s"] = (out["progress"] or {}).get("eta_s")
    elif st == "running":
        e = eta(row["tool"], row["size_key"])
        out["eta_s"] = round(max(0.0, e - out["elapsed_s"]), 1) if e is not None else None
    return out


def _tf_fields(row: Any, status: str, args: dict) -> dict:
    """texture_flow's queue fields (render-queue plan, hub API contract): backend, lane_pos, pinned, progress."""
    from . import tf_queue

    job = row["id"]
    live = tf_queue.progress(job) if status in ACTIVE else None
    prog = live if live is not None else library._loads(_col(row, "progress"), None)
    if prog is not None and status == "done":
        prog = {**prog, "phase": "saving", "pct": 1.0, "eta_s": 0.0}
    elif prog is not None and status in ("failed", "cancelled", "lost"):
        prog = {**prog, "eta_s": None}
    return {"backend": _col(row, "backend") or args.get("backend") or "modal",
            "lane_pos": tf_queue.lane_pos(job) if status == "queued" else None,
            "pinned": bool(args.get("finish_from")), "progress": prog}


def get(job: str) -> dict:
    row = library.query_one("SELECT * FROM jobs WHERE id=?", (job,))
    if not row:
        raise ToolError(f"no job {job!r}")
    return _job_dict(row)


def recent(limit: int = 50, status: Optional[str] = None) -> list[dict]:
    """The newest *limit* jobs; with *status*, the newest *limit* in that status (of the last 500), so
    a running job behind ten newer finished ones still shows."""
    n = max(1, min(limit, 500))
    if status:
        live = status in UNENDED  # not ended yet: status_of tells them apart
        rows = library.query(f"SELECT * FROM jobs WHERE ended IS {'' if live else 'NOT '}NULL "
                             "ORDER BY started DESC LIMIT 500")
        return [j for j in map(_job_dict, rows) if j["status"] == status][:n]
    return [_job_dict(r) for r in library.query("SELECT * FROM jobs ORDER BY started DESC LIMIT ?", (n,))]


def eta(tool: str, key: Optional[str]) -> Optional[float]:
    """Median `duration_s` of the last 20 successful jobs with the same tool + size args."""
    rows = library.query(
        "SELECT duration_s FROM jobs WHERE tool=? AND size_key IS ? AND ok=1 AND cancelled=0 "
        "AND duration_s IS NOT NULL ORDER BY started DESC LIMIT ?", (tool, key, ETA_SAMPLES))
    return round(statistics.median(r["duration_s"] for r in rows), 1) if rows else None


# ---------------------------------------------------------------------------
# Daily spend cap
# ---------------------------------------------------------------------------
def today_start() -> float:
    now = datetime.now().astimezone()
    return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def daily_cap() -> float:
    return float(library.get_setting("daily_cap_usd", DEFAULT_DAILY_CAP_USD))


def set_daily_cap(usd: float) -> None:
    if usd < 0:
        raise ValueError("the daily cap must be >= 0")
    library.set_setting("daily_cap_usd", float(usd))


def spent_today(exclude: Optional[str] = None) -> float:
    row = library.query_one("SELECT COALESCE(SUM(est_usd), 0) AS s FROM jobs WHERE started>=? AND id IS NOT ?",
                            (today_start(), exclude))
    return float(row["s"])


def running_here() -> int:
    """Jobs this process is running right now (the hub's idle check)."""
    row = library.query_one("SELECT COUNT(*) AS n FROM jobs WHERE ended IS NULL AND pid=?", (os.getpid(),))
    return int(row["n"])


def running_usd() -> float:
    rows = library.query("SELECT pid, ended, est_usd FROM jobs WHERE started>=? AND ended IS NULL", (today_start(),))
    return float(sum(r["est_usd"] for r in rows if _alive(r["pid"])))


def check_spend(est_usd: float, allow_over_cap: bool) -> None:
    """Refuse a paid call that would take today past the daily cap; record
    the pre-estimate on the running job so parallel calls see it."""
    job = current_job.get()
    total, cap = spent_today(exclude=job), daily_cap()
    if total + est_usd > cap and not allow_over_cap:
        raise ToolError(
            f"daily spend cap: ${total:.2f} of today's ${cap:.2f} is spent and this call costs "
            f"~${est_usd:.2f}. Ask Xander first; then call again with allow_over_cap=true, or he "
            f"raises the cap in Studio."
        )
    if job:
        update(job, est_usd=round(float(est_usd), 4))
    submitted()


def estimate(tool: str, args: dict, count: int = 1) -> float:
    if tool not in ESTIMATORS:
        return 0.0
    return round(ESTIMATORS[tool](args) * max(1, count), 4)


# ---------------------------------------------------------------------------
# Detached jobs + cancel
# ---------------------------------------------------------------------------
def submitted() -> None:
    """The running call passed its checks: a `wait=false` caller may return now."""
    ev = _submitted.get(current_job.get() or "")
    if ev:
        ev.set()


def remote_ref(kind: str, *parts: Any) -> str:
    """A job row's `remote`: `<kind>|<part>|…` (`modal|<call id>`, `fal|<endpoint>|<request id>`,
    `pika|<path>|<id>`, `local|<server job id>`)."""
    return "|".join(f"{p}" for p in (kind, *parts))


def remote_parts(remote: Optional[str]) -> tuple[str, str]:
    """(kind, the rest) of a job row's `remote`; ("", "") for none."""
    kind, _, rest = (remote or "").partition("|")
    return kind, rest


def set_remote(remote: str, cancel: Optional[Callable[[], Awaitable[Any]]] = None) -> None:
    """Record the remote call behind the running job (a `remote_ref`) and how to cancel it."""
    job = current_job.get()
    if not job:
        return
    update(job, remote=remote)
    if cancel:
        _cancellers[job] = cancel


async def detach(job: str, body: Callable[[], Awaitable[Any]], dest: Optional[str]) -> Any:
    """Run *body* as a hub task; return once it is submitted (or done)."""
    ev = asyncio.Event()
    _submitted[job] = ev
    task = asyncio.create_task(body(), name=f"wzrd-job-{job}")
    # A failure after the reply is the job row's (and the hub log's, from `logged_tool`): marked
    # seen, so asyncio doesn't add "Task exception was never retrieved" + a traceback per failed job.
    task.add_done_callback(lambda t: t.cancelled() or t.exception())
    _tasks[job] = task
    waiter = asyncio.create_task(ev.wait())
    try:
        done, _ = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        waiter.cancel()
    if task in done:
        return task.result()  # finished (or failed) before submitting: reply as a blocking call would
    cur = get(job)
    return {"job": job, "status": cur["status"], "dest": cur["dest"] or dest, "eta_s": cur.get("eta_s"),
            **({k: cur[k] for k in ("backend", "lane_pos", "pinned", "progress")} if cur["tool"] == "texture_flow" else {}),
            "note": "rendering in the hub; jobs(job) for status"}


def forget(job: str) -> None:
    _tasks.pop(job, None)
    _charged.pop(job, None)
    _cancellers.pop(job, None)
    _submitted.pop(job, None)


async def _cancel_remote(remote: Optional[str]) -> Optional[str]:
    if not remote:
        return None
    kind, rest = remote_parts(remote)
    if kind == "modal":
        import modal

        await modal.FunctionCall.from_id(rest).cancel.aio()
        return "modal"
    if kind == "fal":
        import fal_client

        endpoint, _, request_id = rest.rpartition("|")
        await asyncio.to_thread(fal_client.cancel, endpoint, request_id)
        return "fal"
    if kind == "local":  # texture_flow(backend="local"): the desktop job server
        from . import textureflow_local

        await textureflow_local.cancel(rest)
        return "local"
    return None


async def cancel(job: str) -> dict:
    """Stop a running job: the remote call first (no more billing), then the
    hub task. A job this process doesn't run (lost, or another process's)
    is cancelled remotely by its recorded id and marked cancelled."""
    row = library.query_one("SELECT * FROM jobs WHERE id=?", (job,))
    if not row:
        raise ToolError(f"no job {job!r}")
    status = status_of(row)
    if status not in UNENDED:
        raise ToolError(f"job {job} is {status} — nothing to cancel")
    remote = None
    try:
        canceller = _cancellers.pop(job, None)
        if canceller:
            await canceller()
            remote = remote_parts(row["remote"])[0] or "remote"
        else:
            remote = await _cancel_remote(row["remote"])
    except Exception as exc:  # noqa: BLE001 — still stop our side
        remote = f"remote cancel failed: {exc}"
    task = _tasks.get(job)
    if task and not task.done():
        task.cancel()
        await asyncio.wait({task}, timeout=10)
    if status_of(library.query_one("SELECT * FROM jobs WHERE id=?", (job,))) in UNENDED:
        finish(job, ok=False, error="cancelled", cancelled=True)
    return {**get(job), "remote_cancel": remote}


def spend() -> dict:
    total, cap = spent_today(), daily_cap()
    return {"today_usd": round(total, 4), "cap_usd": cap, "running_usd": round(running_usd(), 4),
            "warn_at": WARN_AT, "warn": total >= WARN_AT * cap, "over": total >= cap}


def spend_report() -> dict:
    """The `spend` line appended to every paid tool's result."""
    total, cap = spent_today(), daily_cap()
    out: dict[str, Any] = {"spend": f"${total:.2f} of ${cap:.2f} today"}
    if total >= WARN_AT * cap:
        out["spend_warning"] = (
            f"{total / cap:.0%} of today's spend cap is used — tell Xander before spending more"
            if total < cap else
            "today is over the spend cap — every further paid call needs Xander's OK"
        )
    return out
