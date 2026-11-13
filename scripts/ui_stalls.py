#!/usr/bin/env python3
"""What froze the operator's desk, read back from the app log.

The app's stall recorder (operator-ui.md "Stall recorder") writes `ui-stall:`
lines to `~/WZRD/logs/wzrd-<date>.log`: the operator's own marks (the top bar's
Lag button), commands that held the app's main thread, main-thread stalls with
no command running, and what the page saw. The engine adds `perf spike:` lines
for its slow frames. This groups them per launch, so nobody greps.

    uv run scripts/ui_stalls.py           # what is new since the last --seen
    uv run scripts/ui_stalls.py --all     # everything in the kept logs
    uv run scripts/ui_stalls.py --seen    # print, then remember up to here
    uv run scripts/ui_stalls.py --daily   # once a day, and only if something is
                                          # new: for an agent at session start

The app keeps ten days of logs, so a mark worth chasing has to be copied out
(docs/TODO/backlog.md, "UI freeze hunt") before it ages away.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

LINE = re.compile(r"^(\d\d):(\d\d):(\d\d)\.(\d{3}) (\w+)\s+(\S+?): (.*)$")
MS = re.compile(r"(\d+(?:\.\d+)?) ms")
STAGE = re.compile(r"worst stage (\S+)")
# How far before a mark its context is read (the mark itself looks back 15 s).
BEFORE_MARK = timedelta(seconds=20)
CLIP = 230


@dataclass
class Event:
    at: datetime
    kind: str  # mark | command | main | page | frames | limited | engine | other
    text: str
    ms: float = 0.0
    unfocused: bool = False


@dataclass
class Launch:
    start: datetime
    debug: bool = False
    end: datetime | None = None
    events: list[Event] = field(default_factory=list)

    def of(self, kind: str) -> list[Event]:
        return [e for e in self.events if e.kind == kind]


def classify(at: datetime, level: str, message: str) -> Event | None:
    if message.startswith("ui-stall: "):
        body = message[len("ui-stall: ") :]
        ms = float(m.group(1)) if (m := MS.search(body)) else 0.0
        unfocused = "[window not focused]" in body
        if body.startswith("MARK"):
            return Event(at, "mark", body, 0.0, unfocused)
        if body.startswith("command "):
            return Event(at, "command", body, ms)
        if body.startswith("main thread "):
            return Event(at, "main", body, ms)
        if body.startswith("webview page thread blocked"):
            return Event(at, "page", body, ms, unfocused)
        if body.startswith("webview frames stopped"):
            return Event(at, "frames", body, ms, unfocused)
        if "not written" in body:
            return Event(at, "limited", body, float(body.split()[0]) if body.split()[0].isdigit() else 0.0)
        return None
    if message.startswith("perf spike: "):
        ms = float(m.group(1)) if (m := MS.search(message)) else 0.0
        return Event(at, "engine", message, ms)
    if level in ("WARN", "ERROR"):
        return Event(at, "other", message)
    return None


def read_logs(logs: Path) -> list[Launch]:
    launches: list[Launch] = []
    for path in sorted(logs.glob("wzrd-*.log")):
        try:
            day = date.fromisoformat(path.stem[len("wzrd-") :])
        except ValueError:
            continue
        last = None
        for raw in path.open(errors="replace"):
            m = LINE.match(raw.rstrip("\n"))
            if not m:
                continue
            h, mi, s, milli, level, _target, message = m.groups()
            at = datetime(day.year, day.month, day.day, int(h), int(mi), int(s), int(milli) * 1000)
            # A session that runs past midnight keeps writing the same file.
            if last and at < last - timedelta(hours=1):
                day += timedelta(days=1)
                at += timedelta(days=1)
            last = at
            if "launched (pid" in message:
                launches.append(Launch(at))
                continue
            if not launches:
                launches.append(Launch(at))
            cur = launches[-1]
            cur.end = at
            if message.startswith("debug build:"):
                cur.debug = True
            elif event := classify(at, level, message):
                cur.events.append(event)
    return launches


def clip(text: str) -> str:
    return text if len(text) <= CLIP else text[: CLIP - 1] + "…"


def worst(events: list[Event]) -> str:
    return f"worst {max(e.ms for e in events):.0f} ms"


def describe(launch: Launch, since: datetime | None) -> list[str]:
    """The launch's findings newer than `since`, as lines; empty when it has none."""
    new = [e for e in launch.events if since is None or e.at > since]
    marks = [e for e in new if e.kind == "mark"]
    by = {k: [e for e in new if e.kind == k] for k in ("command", "main", "page", "frames", "limited", "engine")}
    if not marks and not any(by[k] for k in ("command", "main", "page", "frames")):
        return []
    end = launch.end or launch.start
    minutes = max(1, round((end - launch.start).total_seconds() / 60))
    build = "DEBUG build (slower than a show build by design)" if launch.debug else "release build"
    out = [f"{launch.start:%Y-%m-%d %H:%M} → {end:%H:%M}  ({minutes} min, {build})"]
    for mark in marks:
        out.append(f"  ⚑ {mark.at:%H:%M:%S} MARK {mark.text[len('MARK ') :]}")  # whole: it is the evidence
        context = [
            e for e in launch.events if e.kind != "mark" and mark.at - BEFORE_MARK <= e.at <= mark.at + timedelta(seconds=2)
        ]
        for e in context[-10:]:
            out.append(f"      {e.at:%H:%M:%S.%f}"[:-3] + f"  {clip(e.text)}")
        if not context:
            out.append("      nothing else logged in the 20 s before it")
    if by["command"]:
        names = Counter(e.text.split()[1] for e in by["command"])
        tops = ", ".join(
            f"{name} ×{n} (max {max(e.ms for e in by['command'] if e.text.split()[1] == name):.0f} ms)"
            for name, n in names.most_common(4)
        )
        out.append(f"  commands holding the main thread: {len(by['command'])}: {tops}")
    if by["main"]:
        top = max(by["main"], key=lambda e: e.ms)
        out.append(f"  main thread stalled with no command: {len(by['main'])}, {worst(by['main'])} at {top.at:%H:%M:%S}: {clip(top.text)}")
    for kind, label in (("page", "page thread blocked"), ("frames", "frames stopped, page thread free")):
        if events := by[kind]:
            away = sum(e.unfocused for e in events)
            top = max(events, key=lambda e: e.ms)
            out.append(
                f"  {label}: {len(events)} ({away} with the window not focused), {worst(events)} at {top.at:%H:%M:%S}: {clip(top.text)}"
            )
    if by["limited"]:
        out.append(f"  rate limit held back {sum(e.ms for e in by['limited']):.0f} more lines")
    if events := by["engine"]:
        stages = Counter(m.group(1) for e in events if (m := STAGE.search(e.text)))
        tops = ", ".join(f"{stage} ×{n}" for stage, n in stages.most_common(3))
        out.append(f"  engine frames over the spike trigger: {len(events)}, {worst(events)}; worst stage: {tops}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all", action="store_true", help="everything in the kept logs, seen or not")
    ap.add_argument("--seen", action="store_true", help="after printing, remember up to the newest line")
    ap.add_argument("--daily", action="store_true", help="print at most once a day, and only when something is new")
    ap.add_argument("--logs", type=Path, default=Path.home() / "WZRD" / "logs")
    ap.add_argument("--state", type=Path, default=Path.home() / "WZRD" / "ui-stalls.seen")
    args = ap.parse_args()

    try:
        state = json.loads(args.state.read_text())
    except (OSError, ValueError):
        state = {}
    today = date.today().isoformat()
    if args.daily and state.get("daily") == today:
        return 0
    since = None if args.all or "through" not in state else datetime.fromisoformat(state["through"])

    launches = read_logs(args.logs)
    blocks = [lines for launch in launches if (lines := describe(launch, since))]
    newest = max((e.at for launch in launches for e in launch.events), default=None)

    if args.daily:
        state["daily"] = today
    if args.seen and newest:
        state["through"] = newest.isoformat()
    if args.daily or args.seen:
        args.state.write_text(json.dumps(state))

    if not blocks:
        if not args.daily:
            print("No new desk stalls" + ("." if since is None else f" since {since:%Y-%m-%d %H:%M}."))
        return 0
    marks = sum(line.lstrip().startswith("⚑") for lines in blocks for line in lines)
    scope = "in the kept logs" if since is None else f"since {since:%Y-%m-%d %H:%M}"
    print(f"Desk stalls {scope}: {len(blocks)} launch(es) with findings, {marks} operator mark(s).\n")
    for lines in blocks:
        print("\n".join(lines) + "\n")
    if not args.seen:
        print("Worked through them? `uv run scripts/ui_stalls.py --seen` remembers up to here.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
