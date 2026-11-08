"""One rig for every test above the pure functions: the real Conductor on a hand-cranked clock, against the fake engine,
cloud and hub over real sockets, with a Maker the test finishes by hand."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable
from pathlib import Path

import pytest
import pytest_asyncio

from crowd_conductor.clock import Clock
from crowd_conductor.conductor import Conductor
from crowd_conductor.dispatcher import MakerJob, MakerResult
from crowd_conductor.fakes import FakeCloud, FakeEngine, FakeHub, write_fixture_show
from crowd_conductor.paths import GigPaths
from crowd_conductor.settings import Gig
from crowd_conductor.simulate import SIM_AGENT
from crowd_conductor.sync import CloudClient


@pytest.fixture(autouse=True)
def _no_real_media_home(tmp_path, monkeypatch):
    """Nothing in these tests may reach ~/WZRD/media."""
    monkeypatch.setenv("CROWD_DATA_ROOT", str(tmp_path / "media-crowd"))
    monkeypatch.delenv("CROWD_WEB_URL", raising=False)


@pytest.fixture(autouse=True)
def _no_real_spend(tmp_path, monkeypatch):
    """No test may spend money: a real `claude` run costs the shared Max window, and its tools reach the real hub's
    paid generators (Nano Banana, Pika, Kling). A test that forgets its fake gets a `claude` that fails loudly and a
    hub/engine URL nothing listens on, instead of falling through to the real install (`maker.claude_binary`) and
    127.0.0.1:8787. The fakes (`fakebin.FakeClaude`, `FakeHub`, `FakeEngine`) set their own values over these."""
    blocked = tmp_path / "blocked-bin" / "claude"
    blocked.parent.mkdir(parents=True, exist_ok=True)
    blocked.write_text("#!/bin/sh\necho 'crowd tests: the real claude is blocked; use fakebin.FakeClaude' >&2\nexit 97\n")
    blocked.chmod(0o755)
    monkeypatch.setenv("CROWD_CLAUDE", str(blocked))
    monkeypatch.setenv("CROWD_HUB_URL", "http://127.0.0.1:9")  # discard port: refused, never the real hub
    monkeypatch.setenv("CROWD_ENGINE_URL", "ws://127.0.0.1:9")


class ManualClock(Clock):
    def __init__(self) -> None:
        self.t = 1000.0

    def now(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(0.01)


class HandMaker:
    """A run lasts until the test says how it ended."""

    def __init__(self) -> None:
        self.jobs: list[MakerJob] = []
        self.cancelled: list[str] = []
        self._ends: dict[str, asyncio.Future] = {}

    async def run(self, job: MakerJob) -> MakerResult:
        self.jobs.append(job)
        end = asyncio.get_running_loop().create_future()
        self._ends[job.idea["id"]] = end
        try:
            return await end
        except asyncio.CancelledError:
            self.cancelled.append(job.idea["id"])
            raise

    def end(self, idea: str, result: MakerResult) -> None:
        self._ends[idea].set_result(result)

    def running(self) -> list[str]:
        return [i for i, end in self._ends.items() if not end.done()]


async def until(predicate: Callable[[], object], limit_s: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + limit_s
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.005)


class Rig:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.clock = ManualClock()
        self.engine = FakeEngine()
        self.cloud = FakeCloud()
        self.hub = FakeHub(show="show", show_dir=str(write_fixture_show(root / "show")))
        self.maker = HandMaker()
        self.agent = copy.deepcopy(SIM_AGENT)
        # The plain fixed cycle; tests of the new-piece rules turn them on (`fresh_on`).
        self.agent["fresh"] = {"linger_x": 1.0, "every": 0, "window_min": 0.0, "cut_in_s": 0.0}
        self.paths = GigPaths(root / "data" / "sim")
        self.c: Conductor = None  # type: ignore[assignment]
        self._engine_task: asyncio.Task | None = None

    async def start(self) -> None:
        await self.engine.start()
        await self.cloud.start()
        await self.hub.start()
        await self.boot()

    async def boot(self) -> None:
        gig = Gig(slug="sim", public={"title": "Sim"}, agent=self.agent, folder=self.root)
        self.c = Conductor(gig, self.paths, maker_factory=lambda c: self.maker, engine_url=self.engine.url,
                           hub_url=self.hub.url, cloud=CloudClient(self.cloud.url, self.cloud.token),
                           web_url="https://crowd.example", clock=self.clock)
        await self.c.check_hub()
        self._engine_task = asyncio.create_task(self.c.engine.run())
        await until(lambda: self.c.engine.connected)

    async def restart(self) -> None:
        """The Conductor stops as a crash would and a new one boots on the same gig folder."""
        if self._engine_task:
            self._engine_task.cancel()
            await asyncio.gather(self._engine_task, return_exceptions=True)
        await self.c.stop()
        await self.boot()

    async def shutdown(self) -> None:
        if self._engine_task:
            self._engine_task.cancel()
            await asyncio.gather(self._engine_task, return_exceptions=True)
        await self.c.stop()
        await self.engine.stop()
        await self.cloud.stop()
        await self.hub.stop()

    def add_idea(self, id: str, device: str = "d", created_at: float | None = None) -> None:
        self.c.store.add_idea(id, device, f"Nick {device}", f"prompt {id}", [], created_at or self.clock.now())

    def ready_piece(self, id: str, device: str | None = None, *, turn_s: float | None = None,
                    clip: str = "clip.mov") -> None:
        """An idea all the way to `ready`, through the same calls a Maker's run makes."""
        store = self.c.store
        self.add_idea(id, device or f"dev-{id}")
        store.lock_place(id)
        store.transition(id, "making")
        store.ensure_piece(id, str(self.paths.piece(id)))
        store.set_layer(id, "hero", {"select": {"all": True}, "effect": "videoClip", "params": {"image": {"clip": clip}}})
        self.c.submit_piece(id, f"Title {id}", "note", turn_s)

    async def reader_on_wall(self) -> None:
        """The operator's setup: reader in the draft, TAKE, arm."""
        assert (await self.c.actions.dispatch("add_reader"))["ok"]
        await self.engine.take()
        await until(lambda: self.c.scheduler.reading)
        assert (await self.c.actions.dispatch("arm", {"override": True}))["ok"]

    async def started_with(self, *ideas: str) -> None:
        """Pieces ready, the first one Started."""
        for id in ideas:
            self.ready_piece(id)
        await self.reader_on_wall()
        result = await self.c.actions.dispatch("start")
        assert result["ok"], result

    def fresh_on(self, linger_x: float = 2.0, every: int = 3, window_min: float = 15.0, cut_in_s: float = 20.0) -> None:
        for key, value in {"linger_x": linger_x, "every": every, "window_min": window_min, "cut_in_s": cut_in_s}.items():
            self.c.settings.set(f"fresh.{key}", value)

    async def turn(self, seconds: float) -> None:
        """Move the clock and let the scheduler act, then any cue it started land."""
        self.clock.t += seconds
        await self.c.scheduler.tick()
        task = self.c.scheduler._cue_task
        if task:
            await asyncio.gather(task, return_exceptions=True)

    def gos(self) -> list:
        return [g["params"]["id"] for g in self.engine.calls("feed.go")]

    def cues(self) -> list:
        return [g["params"]["id"] for g in self.engine.calls("feed.cue")]


@pytest_asyncio.fixture
async def rig(tmp_path):
    r = Rig(tmp_path)
    await r.start()
    yield r
    await r.shutdown()
