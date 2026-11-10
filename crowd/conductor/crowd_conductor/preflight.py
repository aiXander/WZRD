"""The preflight checks beyond what `conductor.py` holds: keys, audio, `claude`, home GPU, benches (D9, "When things
break"). `register(conductor)` appends them; each returns `{name, ok, detail, fix}`. All of them are free: nothing here
spends money or renders. `crowd conduct` registers them, tests of other parts don't, so no test wakes a real `claude`.

Arming runs preflight every time, and re-arming after a KILL must be quick in the dark, so a check that takes a network
or agent round trip keeps a pass for a while. A failure is always measured again, so a fix shows at once.
"""

from __future__ import annotations

import asyncio
import functools
import json
import time
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .hub import HubDown

if TYPE_CHECKING:
    from .conductor import Conductor

ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
GREEN_DIR = Path.home() / ".cache" / "wzrd-perf" / "green"  # per machine: the gate's last pass per scenario
BENCHES = ("feed-cue", "feed-go")
# Free calls with the key the hub's tools send (wzrd_mcp/fal_tools.py, google_tools.py, pika_tools.py::_headers). None
# proves there's credit on the account, only that the key is accepted.
KEY_PROBES = {
    "FAL_KEY": ("https://api.fal.ai/v1/models?limit=1", "Authorization", "Key {}"),
    "GEMINI_API_KEY": ("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1", "x-goog-api-key", "{}"),
    "PIKA_API_KEY": ("https://api.dev.pika.art/billing/balance", "X-API-Key", "{}"),
}
AUDIO_SAMPLE_S = 1.5
AUDIO_SILENCE = 0.01
KEY_PASS_S = 600.0
CLAUDE_PASS_S = 1800.0

Check = Callable[["Conductor"], Awaitable[dict]]


def result(name: str, ok: bool, detail: str = "", fix: str = "") -> dict:
    return {"name": name, "ok": ok, "detail": detail, "fix": "" if ok else fix}


def keep_pass(seconds: float) -> Callable[[Check], Check]:
    def wrap(check: Check) -> Check:
        passed: dict = {}

        @functools.wraps(check)
        async def run(c: Conductor) -> dict:
            if passed and time.monotonic() - passed["at"] < seconds:
                minutes = int((time.monotonic() - passed["at"]) / 60)
                return {**passed["result"], "detail": f"{passed['result']['detail']} (checked {minutes} min ago)"}
            out = await check(c)
            if out["ok"]:
                passed.update(at=time.monotonic(), result=out)
            else:
                passed.clear()
            return out
        return run
    return wrap


# -- keys --------------------------------------------------------------------------------------------------------------
def read_env(path: Path) -> dict[str, str]:
    """`KEY=value` lines. The hub reads the same file; the Conductor reads it by path and imports nothing of WZRD's."""
    out: dict[str, str] = {}
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        out[key.strip()] = value.strip().strip("'\"")
    return out


async def key_accepted(name: str, value: str) -> tuple[bool | None, str]:
    """(accepted, why). None: the service couldn't be reached, which says nothing about the key."""
    url, header, form = KEY_PROBES[name]
    try:
        async with httpx.AsyncClient(timeout=5.0) as http:
            reply = await http.get(url, headers={header: form.format(value)})
    except httpx.HTTPError as exc:
        return None, f"couldn't reach the service to try it ({type(exc).__name__})"
    if reply.status_code in (400, 401, 403):
        return False, f"the service refused it (HTTP {reply.status_code})"
    if reply.is_success:
        return True, "accepted by the service"
    return None, f"the service answered HTTP {reply.status_code}"


def _key_check(name: str, envs: tuple[str, ...], tools: tuple[str, ...]) -> Check:
    """*envs* in the hub's own order: the first one .env sets is the key the hub sends. One without a free probe in
    KEY_PROBES only has to be set."""
    wanted = " or ".join(envs)
    add_it = f"Add {wanted} to {ENV_FILE}, then restart the hub from its lamp: a running hub keeps its old keys."

    @keep_pass(KEY_PASS_S)
    async def check(c: Conductor) -> dict:
        needed = [t for t in c.settings.current().tools if t.startswith(tools)]
        if not needed:
            return result(name, True, "no tool in this gig needs it")
        found = read_env(ENV_FILE)
        env = next((e for e in envs if found.get(e)), None)
        if env is None:
            return result(name, False, f"{wanted} isn't in .env; {needed[0]} would fail", add_it)
        if env not in KEY_PROBES:
            return result(name, True, f"{env} is set; not tried (no free call takes it), so the first render tells.")
        accepted, why = await key_accepted(env, found[env])
        if accepted is None:
            return result(name, False, f"{env} is set; {why}", "Check the venue internet.")
        return result(name, accepted, f"{env}: {why}. Doesn't prove there's credit on the account.",
                      f"Replace {env} in {ENV_FILE}, then restart the hub from its lamp.")

    check.__name__ = name
    return check


# -- audio -------------------------------------------------------------------------------------------------------------
async def sample_audio(url: str, seconds: float = AUDIO_SAMPLE_S) -> float:
    """The loudest band over a moment, on a short connection of its own: the engine only builds its 30 Hz `audio`
    channel while someone subscribes, and the Conductor doesn't want that on all night."""
    peak = 0.0
    async with connect(url, open_timeout=3, ping_interval=None, max_size=None) as ws:
        await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "telemetry.subscribe",
                                  "params": {"channels": ["audio"]}}))
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), left))
            except TimeoutError:
                break
            params = msg.get("params") or {}
            if msg.get("method") == "telemetry.event" and params.get("channel") == "audio":
                bands = params.get("payload") or {}
                peak = max(peak, *(float(bands.get(k) or 0.0) for k in ("band_low", "band_mid", "band_high")))
    return peak


async def check_audio(c: Conductor) -> dict:
    if not c.engine.connected:
        return result("audio", False, "engine isn't connected, so Makers get AUDIO: none", "Start the app.")
    if c.engine.audio_state != "fresh":
        return result("audio", False, f"audio server {c.engine.audio_state or 'down'}: Makers get AUDIO: none and "
                      "drive with clocks", "Click the Audio lamp in the app's top bar.")
    try:
        peak = await sample_audio(c.engine.url)
    except (OSError, TimeoutError, WebSocketException) as exc:
        return result("audio", False, f"couldn't read levels: {exc}", "Start the app.")
    return result("audio", peak > AUDIO_SILENCE, f"loudest band {peak:.2f}",
                  "The audio server is up but its input is silent: pick the real input on its page, or play music.")


# -- claude ------------------------------------------------------------------------------------------------------------
async def check_claude(c: Conductor) -> dict:
    """One tiny real run, in `maker.py` because it has to use the Makers' own flags."""
    try:
        from .maker import check_claude as run
    except ImportError as exc:
        return result("claude", False, f"maker.check_claude isn't there: {exc}", "Build the real Maker.")
    settings = c.settings.current()
    out = await run(model=settings.model, hub_url=f"{c.hub.url}/mcp", effort=settings.effort)
    return {"name": "claude", "ok": bool(out["ok"]), "detail": out.get("detail", ""),
            "fix": "" if out["ok"] else out.get("fix", "Run `claude` once in a terminal and log in.")}


async def skip_claude(c: Conductor) -> dict:
    return result("claude", True, "not checked: this Conductor runs fake Makers")


# -- home GPU ----------------------------------------------------------------------------------------------------------
async def check_home_gpu(c: Conductor) -> dict:
    if "texture_flow" not in c.settings.current().tools:
        return result("home_gpu", True, "this gig doesn't allow texture_flow")
    try:
        up = await c.hub.local_textureflow_up()
    except HubDown as exc:
        return result("home_gpu", False, str(exc), "Start the hub (its lamp in the app).")
    return result("home_gpu", up, "desktop job server answering" if up else
                  "desktop job server isn't answering; Makers go without texture_flow",
                  "Start the desktop service from Studio's Render panel, or take texture_flow out of the gig.")


# -- benches -----------------------------------------------------------------------------------------------------------
async def check_benches(c: Conductor) -> dict:
    """Reads the perf gate's record of the last pass per scenario. Never runs a bench from here."""
    passes, missing = [], []
    for bench in BENCHES:
        path = GREEN_DIR / f"{bench}.json"
        try:
            record = json.loads(path.read_text())
            when = datetime.fromtimestamp(path.stat().st_mtime).strftime("%-d %b %H:%M")
            passes.append(f"{bench} {when} (binary {record.get('binary', '?')})")
        except (OSError, ValueError):
            missing.append(bench)
    if missing:
        return result("benches", False, f"no pass on this machine: {', '.join(missing)}",
                      f"Run `uv run scripts/perf_gate.py {' '.join(BENCHES)}` from the repo root.")
    return result("benches", True, "last passed: " + "; ".join(passes) + ". With Maker load: not measured by the gate.")


def register(c: Conductor, *, real_claude: bool = True) -> None:
    c.preflight_checks.extend([
        _key_check("fal_key", ("FAL_KEY",), ("kling",)),
        _key_check("pika_key", ("PIKA_API_KEY",), ("pika",)),
        # wzrd_mcp/google_tools.py::_client: the Gemini API key first, Vertex as the fallback.
        _key_check("gemini_key", ("GEMINI_API_KEY", "VERTEX_API_KEY"), ("nano_banana",)),
        check_audio,
        keep_pass(CLAUDE_PASS_S)(check_claude) if real_claude else skip_claude,
        check_home_gpu,
        check_benches,
    ])
