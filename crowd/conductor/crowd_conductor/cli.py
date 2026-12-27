"""`crowd conduct | gig push | gig state | gig pull | gig lights | gig surface | gig purge | simulate`."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path

import uvicorn

from .conductor import PORT, Conductor, from_env
from .dispatcher import Maker
from .paths import GigPaths
from .settings import COLLECT, load_gig
from .surface import build_kit
from .sync import CloudClient, CloudDown, pull, push_lights


def _cloud() -> CloudClient:
    web, token = os.environ.get("CROWD_WEB_URL"), os.environ.get("CROWD_CONDUCTOR_TOKEN")
    if not web or not token:
        sys.exit("set CROWD_WEB_URL and CROWD_CONDUCTOR_TOKEN")
    return CloudClient(web, token)


def _maker_factory(args: argparse.Namespace) -> Callable[[Conductor], Maker]:
    if args.fake_maker:
        from .simulate import FakeMaker

        return lambda c: FakeMaker(c, args.fake_make_s)
    from .maker import build_maker

    return build_maker


def _open_when_up(port: int) -> None:
    """Opens the Console in the default browser once uvicorn accepts connections (gives up after 30 s)."""
    def wait() -> None:
        for _ in range(300):
            with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=0.2):
                webbrowser.open(f"http://127.0.0.1:{port}/")
                return
            time.sleep(0.1)

    threading.Thread(target=wait, daemon=True).start()


def conduct(args: argparse.Namespace) -> int:
    from . import console, preflight
    from .app import build_app

    gig = load_gig(args.slug)
    if gig.public.get("mode") == COLLECT:
        sys.exit(f"{args.slug} only collects drawings: a Conductor would start a paid Maker for each one. "
                 f"Fetch them with `crowd gig pull {args.slug}`.")
    conductor = from_env(gig, GigPaths.for_slug(args.slug), _maker_factory(args), port=args.port)
    preflight.register(conductor, real_claude=not args.fake_maker)
    if args.open:
        _open_when_up(args.port)
    uvicorn.run(build_app(conductor, console.routes(conductor)), host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def gig_push(args: argparse.Namespace) -> int:
    """Upserts the `public:` section of gig.yaml, so changing a date needs no redeploy. `agent:` never leaves here."""
    gig = load_gig(args.slug)

    async def go() -> dict:
        return await _cloud().push_gig({"gig": gig.slug, "public": gig.public})

    try:
        print(asyncio.run(go()))
    except CloudDown as exc:
        sys.exit(str(exc))
    return 0


def gig_state(args: argparse.Namespace) -> int:
    """Opens or closes a gig from here. With a Conductor running, use the Console: it owns the state then."""
    try:
        print(asyncio.run(_cloud().push_gig({"gig": args.slug, "state": args.state})))
    except CloudDown as exc:
        sys.exit(str(exc))
    return 0


def gig_pull(args: argparse.Namespace) -> int:
    """Copies a collect gig's drawings into `<gig folder>/drawings/<id>/`: `photo.jpg` and `idea.json`.

    Never answers the cloud, so it keeps offering every drawing and a pull is always complete and safe to repeat.
    """
    gig = load_gig(args.slug)
    if gig.public.get("mode") != COLLECT:
        sys.exit(f"{args.slug} is a live gig: its Conductor downloads the ideas")
    try:
        have, new, failed = asyncio.run(pull(_cloud(), args.slug, gig.folder / "drawings"))
    except CloudDown as exc:
        sys.exit(str(exc))
    print(f"{args.slug}: {have + new + len(failed)} drawings sent in, {new} new, {len(failed)} not downloaded")
    for line in failed:
        print(f"  {line}")
    return 1 if failed else 0


def gig_lights(args: argparse.Namespace) -> int:
    try:
        count = asyncio.run(push_lights(_cloud(), args.slug, load_gig(args.slug).folder / "drawings"))
    except CloudDown as exc:
        sys.exit(str(exc))
    print(f"{args.slug}: {count} new or changed light images sent to the drawings page")
    return 0


def gig_surface(args: argparse.Namespace) -> int:
    """Publishes a show's wall photo and regions, so phones have them before the Conductor first runs."""
    with tempfile.TemporaryDirectory() as out:
        kit = build_kit(Path(args.show_dir), Path(out))

        async def go() -> None:
            await _cloud().push_surface(args.slug, Path(kit.wall_jpg), kit.phone_regions)

        try:
            asyncio.run(go())
        except CloudDown as exc:
            sys.exit(str(exc))
    names = ", ".join(r["label"] for r in kit.phone_regions)
    print(f"{args.slug}: wall photo and {len(kit.phone_regions)} regions published: {names}")
    return 0


def gig_purge(args: argparse.Namespace) -> int:
    """Deletes the gig's blobs and rows in the cloud. The local folder is a plain delete, left to the operator."""
    async def go() -> dict:
        return await _cloud().purge(args.slug)

    try:
        print(asyncio.run(go()))
    except CloudDown as exc:
        sys.exit(str(exc))
    print(f"Local files stay in {GigPaths.for_slug(args.slug).root}: delete the folder to remove them.")
    return 0


def simulate(args: argparse.Namespace) -> int:
    if not args.fake_maker:
        sys.exit("simulate only runs with --fake-maker for now: fixture pieces, nothing spent")
    from .simulate import Night, run_cli

    return run_cli(Night(minutes=args.minutes, ideas=args.ideas, rate=args.rate, speed=args.speed,
                         make_s=args.make_s, quiet=args.quiet), keep=args.keep)


def main() -> None:
    parser = argparse.ArgumentParser(prog="crowd", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("conduct", help="run the Conductor for one gig")
    p.add_argument("slug")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--fake-maker", action="store_true", help="hand in fixture pieces instead of running agents")
    p.add_argument("--fake-make-s", type=float, default=150.0)
    p.add_argument("--open", action="store_true", help="open the Console in the browser once it is up")
    p.set_defaults(fn=conduct)

    gig = sub.add_parser("gig", help="the gig's row in the cloud").add_subparsers(dest="gig_command", required=True)
    p = gig.add_parser("push", help="publish gig.yaml's public: section")
    p.add_argument("slug")
    p.set_defaults(fn=gig_push)
    p = gig.add_parser("state", help="open or close the phone page of a gig that has no Conductor running")
    p.add_argument("slug")
    p.add_argument("state", choices=["before", "open", "paused", "closed"])
    p.set_defaults(fn=gig_state)
    p = gig.add_parser("pull", help="download a collect gig's drawings into its folder")
    p.add_argument("slug")
    p.set_defaults(fn=gig_pull)
    p = gig.add_parser("lights", help="send what was read off each drawing to the hidden drawings page")
    p.add_argument("slug")
    p.set_defaults(fn=gig_lights)
    p = gig.add_parser("surface", help="publish a show's wall photo and regions to the phones")
    p.add_argument("slug")
    p.add_argument("show_dir")
    p.set_defaults(fn=gig_surface)
    p = gig.add_parser("purge", help="delete the gig's blobs and rows in the cloud")
    p.add_argument("slug")
    p.set_defaults(fn=gig_purge)

    p = sub.add_parser("simulate", help="a whole night against a fake engine, cloud and hub")
    p.add_argument("--fake-maker", action="store_true")
    p.add_argument("--rate", type=float, default=2.0, help="ideas per minute")
    p.add_argument("--ideas", type=int, default=36)
    p.add_argument("--minutes", type=float, default=60.0, help="length of the night")
    p.add_argument("--speed", type=float, default=120.0, help="how compressed the clock is")
    p.add_argument("--make-s", type=float, default=150.0, help="how long a fake Maker takes")
    p.add_argument("--quiet", action="store_true", help="no timeline, only the result")
    p.add_argument("--keep", action="store_true", help="keep the temp folder")
    p.set_defaults(fn=simulate)

    args = parser.parse_args()
    logging.basicConfig(level=os.environ.get("CROWD_LOG", "INFO"), format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)
    if args.command == "simulate":
        logging.getLogger("crowd").setLevel(logging.WARNING)
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
