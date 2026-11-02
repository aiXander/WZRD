"""How a run's end moves an idea (D5a's state table), what may start, and what survives a restart."""

import asyncio
import os
import subprocess
import sys

import pytest
from conftest import until

from crowd_conductor.dispatcher import INFRASTRUCTURE, MAKER_FAILURE, SUBMITTED, MakerResult


async def tick(rig):
    await rig.c.dispatcher.tick()
    await asyncio.sleep(0)  # let a run just started reach its first await


async def settle(rig):
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await tick(rig)


async def making(rig, id="a"):
    rig.add_idea(id)
    await tick(rig)
    assert rig.c.store.idea(id)["state"] == "making"


async def test_infrastructure_failure_keeps_the_place_and_charges_nothing(rig):
    await making(rig)
    seq = rig.c.store.idea("a")["started_seq"]
    rig.maker.end("a", MakerResult(INFRASTRUCTURE, resets_at=rig.clock.now() + 100))
    await settle(rig)
    idea = rig.c.store.idea("a")
    assert (idea["state"], idea["started_seq"], idea["attempts"]) == ("waiting", seq, 0)
    assert rig.c.dispatcher.blocked and "usage limit" in rig.c.dispatcher.blocked
    assert rig.maker.running() == []

    rig.clock.t += 101
    rig.add_idea("newcomer", "someone-new", created_at=1.0)
    rig.agent["makers"] = 1
    await tick(rig)
    assert rig.maker.running() == ["a"], "the locked place goes ahead of an older newcomer"
    assert rig.c.store.idea("a")["started_seq"] == seq


async def test_infrastructure_failure_also_waits_for_the_hub(rig):
    await making(rig)
    rig.maker.end("a", MakerResult(INFRASTRUCTURE, resets_at=rig.clock.now() + 1))
    await settle(rig)
    rig.clock.t += 2
    rig.hub.down = True
    await rig.c.check_hub()
    await tick(rig)
    assert rig.c.store.idea("a")["state"] == "waiting"
    rig.hub.down = False
    await rig.c.check_hub()
    await tick(rig)
    assert rig.c.store.idea("a")["state"] == "making"


async def test_first_maker_failure_retries_in_the_same_folder_second_fails(rig):
    await making(rig)
    first = rig.maker.jobs[-1]
    rig.maker.end("a", MakerResult(MAKER_FAILURE, error="no piece"))
    await settle(rig)
    idea = rig.c.store.idea("a")
    assert (idea["state"], idea["attempts"]) == ("making", 1)
    second = rig.maker.jobs[-1]
    assert second.run_id != first.run_id and second.token != first.token and second.piece_dir == first.piece_dir

    rig.maker.end("a", MakerResult(MAKER_FAILURE, error="no piece again"))
    await settle(rig)
    idea = rig.c.store.idea("a")
    assert (idea["state"], idea["attempts"], idea["error"]) == ("failed", 2, "no piece again")
    assert idea["note"], "the person is told"
    assert [r["outcome"] for r in rig.c.store.runs("a")] == [MAKER_FAILURE, MAKER_FAILURE]


async def test_a_maker_that_crashes_is_a_maker_failure(rig):
    await making(rig)
    rig.maker._ends["a"].set_exception(RuntimeError("boom"))
    await settle(rig)
    assert rig.c.store.idea("a")["attempts"] == 1


async def test_submitted_is_success_whatever_the_rest_says(rig):
    await making(rig)
    rig.c.submit_piece("a", "T", "n")
    rig.maker.end("a", MakerResult(MAKER_FAILURE, error="exit 143", claude_usd=1.5))
    await settle(rig)
    assert rig.c.store.idea("a")["state"] == "ready"
    run = rig.c.store.runs("a")[-1]
    assert (run["outcome"], run["claude_usd"]) == (SUBMITTED, 1.5)


async def test_a_pause_from_a_run_stops_starts_until_resumed(rig):
    await making(rig)
    rig.maker.end("a", MakerResult(INFRASTRUCTURE, pause="not logged in", resets_at=rig.clock.now()))
    await settle(rig)
    await tick(rig)
    assert rig.c.store.idea("a")["state"] == "waiting" and "not logged in" in rig.c.dispatcher.blocked
    assert (await rig.c.actions.dispatch("resume"))["ok"]
    await tick(rig)
    assert rig.c.store.idea("a")["state"] == "making"


async def test_makers_and_horizon_limit_what_runs(rig):
    for n in range(6):
        rig.add_idea(f"i{n}", f"d{n}", created_at=float(n + 1))
    await tick(rig)
    assert rig.maker.running() == ["i0", "i1"], "makers: 2"
    for id in ("i0", "i1"):
        rig.c.submit_piece(id, "T", "n")
        rig.maker.end(id, MakerResult(SUBMITTED))
    await settle(rig)
    assert rig.maker.running() == ["i2", "i3"], "2 ready + 2 making = horizon 4"
    for id in ("i2", "i3"):
        rig.c.submit_piece(id, "T", "n")
        rig.maker.end(id, MakerResult(SUBMITTED))
    await settle(rig)
    assert rig.maker.running() == [], "horizon full of ready pieces: no spend on pieces nobody will see"


async def test_an_idea_waits_for_its_images(rig):
    rig.c.store.add_idea("a", "d", "n", "p", ["http://x/1.jpg"], 1.0)
    await tick(rig)
    assert rig.c.store.idea("a")["state"] == "waiting"
    rig.c.store.set_inbox("a", ["/tmp/1.png"])
    await tick(rig)
    assert rig.c.store.idea("a")["state"] == "making"


@pytest.mark.parametrize(
    ("name", "breakit", "expected_in_reason"),
    [
        ("hub down", lambda r: setattr(r.hub, "down", True), "hub"),
        ("another show open", lambda r: setattr(r.hub, "show", "other"), "another show"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
async def test_blocked_by_the_world(rig, name, breakit, expected_in_reason):
    rig.add_idea("a")
    breakit(rig)
    await rig.c.check_hub()
    await tick(rig)
    assert rig.c.store.idea("a")["state"] == "waiting"
    assert expected_in_reason in rig.c.dispatcher.blocked


async def test_the_nights_budget_stops_new_starts_only(rig):
    await making(rig)
    rig.c.store.upsert_spend("j", "a", "kling", 100.0, "done")
    rig.add_idea("b", "other")
    await tick(rig)
    assert "last call" in rig.c.dispatcher.blocked
    assert rig.c.store.idea("b")["state"] == "waiting"
    assert rig.maker.running() == ["a"], "the run going keeps going"


async def test_texture_flow_is_left_out_while_the_home_gpu_is_off(rig):
    rig.hub.tf_local_state = "service_down"
    await making(rig)
    job = rig.maker.jobs[-1]
    assert "texture_flow" not in job.tools and "nano_banana" in job.tools
    assert job.unavailable == {"texture_flow": "home GPU is off"}
    rig.hub.tf_local_state = "ready"
    await making(rig, "b")
    assert "texture_flow" in rig.maker.jobs[-1].tools


async def test_a_run_past_max_maker_min_is_stopped_as_a_failure(rig):
    await making(rig)
    rig.clock.t += 15 * 60 + 1
    await tick(rig)
    assert rig.maker.cancelled == ["a"]
    await settle(rig)
    assert rig.c.store.idea("a")["attempts"] == 1
    assert rig.maker.running() == ["a"], "first failure: a fresh run"


async def test_stop_run_counts_as_a_maker_failure(rig):
    await making(rig)
    assert (await rig.c.actions.dispatch("stop_run", {"idea": "a"}))["ok"]
    await settle(rig)
    assert rig.c.store.idea("a")["attempts"] == 1
    assert not (await rig.c.actions.dispatch("stop_run", {"idea": "nope"}))["ok"]


async def test_withdrawing_stops_the_run_and_cancels_its_jobs(rig):
    await making(rig)
    rig.hub.add_job("j1", "kling", str(rig.paths.piece("a")), 0.7, rig.clock.now())
    await rig.c.withdraw("a")
    assert rig.c.store.idea("a")["state"] == "withdrawn"
    assert rig.hub.cancelled == ["j1"]
    await settle(rig)
    assert rig.maker.running() == []
    assert rig.c.store.runs("a")[-1]["outcome"] == "stopped"


async def test_too_late_to_withdraw_once_on_the_wall(rig):
    await rig.started_with("a")
    await rig.c.withdraw("a")
    assert rig.c.store.idea("a")["state"] == "on_wall"


async def restart(rig):
    """A process death: this object's runs are gone and only the file remains."""
    rig._engine_task.cancel()
    await rig.c.stop()
    await rig.boot()


async def test_restart_reruns_a_dead_making_row_without_charging(rig):
    await making(rig)
    rig.hub.add_job("j1", "kling", str(rig.paths.piece("a")), 0.7, rig.clock.now())
    await rig.c.ledger.poll_once()
    seq = rig.c.store.idea("a")["started_seq"]
    await restart(rig)
    await rig.c.dispatcher.reconcile()
    assert rig.hub.cancelled == ["j1"], "that piece's running jobs are cancelled first"
    await tick(rig)
    idea = rig.c.store.idea("a")
    assert (idea["state"], idea["attempts"], idea["started_seq"]) == ("making", 0, seq)
    assert [r["outcome"] for r in rig.c.store.runs("a")] == ["restart", None]


async def test_restart_lets_a_live_run_finish_then_reruns_if_it_handed_in_nothing(rig):
    await making(rig)
    child = _sleeper()
    try:
        rig.c.run_pid(rig.maker.jobs[-1].run_id, child.pid)
        await restart(rig)
        await rig.c.dispatcher.reconcile()
        jobs = len(rig.maker.jobs)
        await tick(rig)
        assert len(rig.maker.jobs) == jobs, "no second agent on the same idea"
        child.kill()
        child.wait()
        await tick(rig)
        await until(lambda: not _pid_alive(child.pid))
        await tick(rig)
        assert rig.maker.running() == ["a"]
    finally:
        child.kill()


def _sleeper() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
