"""Entry point for running the WZRD MCP server locally.

Usage:
    python -m wzrd_mcp                    # the hub: HTTP on 127.0.0.1:8787 (/mcp + /api)
    python -m wzrd_mcp --port 8787
    python -m wzrd_mcp --idle-exit 0      # never exit when idle (default: 3600 s)
    python -m wzrd_mcp --host 0.0.0.0     # bind every interface (the hub still answers only loopback hosts)
    python -m wzrd_mcp --stdio            # stdio (Claude Desktop spawns this)

The HTTP server is the Studio hub (`hub.py`): one per machine, guarded by
`~/WZRD/media/.wzrd/hub.lock` — a second start finds the running hub and
exits 0. The app spawns it; Claude Code connects with
`claude mcp add --transport http wzrd http://127.0.0.1:8787/mcp`.

The hub has no key: it answers only requests addressed to a loopback host on
its port, and refuses browser requests from any origin but the app's
(`hub.LocalOnly`).
"""

from __future__ import annotations

import argparse


def _textureflow_spec_at_start() -> None:
    """Say which TextureFlow spec texture_flow was built from, warn about saved
    recipes it doesn't cover, and refresh the cache from the deployed app's
    spec() in the background (used from the next start; never blocks)."""
    from . import tf_spec
    from ._log import _emit

    cur = tf_spec.current()
    _emit(f"TextureFlow spec v{cur.spec.get('version')} from {cur.source} "
          f"(target {tf_spec.target()[1]}/{tf_spec.target()[0]})")
    try:
        tf_spec.check_recipes()
    except Exception as exc:  # noqa: BLE001 — a broken recipe folder must not stop the hub
        _emit(f"⚠ recipe check failed: {exc!r}")
    tf_spec.refresh_in_background()


def _ffmpeg_at_start() -> None:
    """Say in the hub log when this machine's ffmpeg can't do clips properly."""
    from wzrd.clips import ffmpeg_problems

    from ._log import _emit

    for problem in ffmpeg_problems():
        _emit(f"⚠ {problem}")


def main() -> None:
    parser = argparse.ArgumentParser(description="WZRD MCP Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    parser.add_argument("--debug", default=True, action=argparse.BooleanOptionalAction,
                        help="Enable debug logging (default: True)")
    parser.add_argument("--stdio", action="store_true",
                        help="Serve over stdio instead of HTTP (Claude Desktop "
                             "spawns the server itself; --host/--port ignored)")
    parser.add_argument("--idle-exit", type=float, default=None,
                        help="Exit after this many seconds with no request and no running job "
                             "(default 3600; 0 = never)")
    args = parser.parse_args()

    from . import _log
    _log.DEBUG = args.debug

    from .server import mcp

    _textureflow_spec_at_start()
    import threading  # two ffmpeg probes (~0.2 s) that only log: not worth holding the hub's start for
    threading.Thread(target=_ffmpeg_at_start, name="wzrd-ffmpeg-check", daemon=True).start()

    if args.stdio:
        # Desktop owns the process and speaks JSON-RPC over our stdout, so
        # nothing may print there — _log writes to stderr, and the FastMCP
        # startup banner is suppressed. TimingMiddleware is ASGI-only and has
        # no meaning here.
        mcp.run(transport="stdio", show_banner=False)
        return

    import atexit
    import os
    import sys

    from . import hub
    from ._log import _emit

    running = hub.acquire_lock(args.port)
    if running:
        _emit(f"WZRD hub already running (pid {running.get('pid')}) — nothing to do")
        sys.exit(0)
    atexit.register(hub.release_lock)
    hub.start_trash_flusher()
    from . import library
    library.ensure_projects_root()

    app = hub.asgi_app(args.port)

    import uvicorn

    class HubServer(uvicorn.Server):
        """Releases hub.lock inside uvicorn's graceful shutdown: uvicorn
        re-raises the SIGTERM it caught once it's done, so code after
        `run()` (and atexit) never runs on a signal."""

        async def startup(self, sockets=None):
            await super().startup(sockets)
            # Q8: local TextureFlow jobs a previous hub submitted keep rendering on the desktop — collect them.
            from . import tf_queue
            try:
                await tf_queue.adopt_all()
            except Exception as exc:  # noqa: BLE001 — never block the hub's start
                _emit(f"[hub] re-adopting local TextureFlow jobs failed: {exc!r}")
            # add_to_deck(<job id>) filings the previous hub was still waiting on.
            from . import shelf_tools
            try:
                await shelf_tools.resume_filings()
            except Exception as exc:  # noqa: BLE001 — never block the hub's start
                _emit(f"[hub] resuming deck filings failed: {exc!r}")

        async def shutdown(self, sockets=None):
            hub.STOPPING = True  # open /api/jobs long-polls return now
            try:
                await super().shutdown(sockets)
            finally:
                if not hub.RESTARTING:
                    hub.release_lock()

    server = HubServer(uvicorn.Config(app, host=args.host, port=args.port))

    def restart(why: str) -> None:
        _emit(f"[hub] {why} and nothing is using the hub — restarting onto the new code")
        hub.RESTARTING = True
        server.should_exit = True  # a clean stop that returns from run(), unlike a signal

    idle = args.idle_exit if args.idle_exit is not None else hub.IDLE_EXIT_S
    hub.start_idle_watch(idle, restart)
    try:
        server.run()
    finally:
        if not hub.RESTARTING:
            hub.release_lock()
    if hub.RESTARTING:
        # Same pid, so hub.lock stays ours: the app waits for this hub instead of spawning one.
        os.execv(sys.executable, [sys.executable, "-m", "wzrd_mcp", *sys.argv[1:]])


if __name__ == "__main__":
    main()
