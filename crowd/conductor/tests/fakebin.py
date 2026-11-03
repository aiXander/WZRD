"""Stand-in executables for the two programs the Conductor runs. They replay what a test scripts and record how they
were started, so the code under test does its real spawning, piping and signalling."""

from __future__ import annotations

import json
import stat
from pathlib import Path

FAKE_CLAUDE = r"""#!/usr/bin/env python3
import json, os, pathlib, signal, sys, time
root = pathlib.Path(os.environ["FAKE_CLAUDE_DIR"])
(root / "argv.json").write_text(json.dumps(sys.argv[1:]))
(root / "env.json").write_text(json.dumps(dict(os.environ)))
(root / "cwd.txt").write_text(os.getcwd())
(root / "pid.txt").write_text(str(os.getpid()))
def on_signal(num, frame):
    (root / "signals.txt").open("a").write(signal.Signals(num).name + "\n")
    if num == signal.SIGTERM or (root / "die_on_sigint").exists():
        os._exit(128 + num)
signal.signal(signal.SIGINT, on_signal)
signal.signal(signal.SIGTERM, on_signal)
for line in (root / "stream.jsonl").read_text().splitlines():
    print(line, flush=True)
then = (root / "then.txt").read_text()
if then.startswith("hang"):
    while True:
        time.sleep(0.05)
sys.exit(int(then))
"""

FAKE_ENGINE = r"""#!/usr/bin/env python3
import json, os, pathlib, sys, time
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--out") + 1])
at = [float(t) for t in args[args.index("--at") + 1].split(",")]
out.mkdir(parents=True, exist_ok=True)
root = pathlib.Path(os.environ["FAKE_ENGINE_DIR"])
with (root / "runs.txt").open("a") as f:
    f.write(f"start {time.monotonic()}\n")
(root / "argv.json").write_text(json.dumps(args))
time.sleep(float(os.environ.get("FAKE_ENGINE_SLEEP", "0")))
script = json.loads((root / "script.json").read_text())
if script.get("write", True):
    stills = []
    for i, t in enumerate(at):
        (out / f"still_{i:02}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        stills.append({"at": t, "path": str(out / f"still_{i:02}.jpg")})
    report = {"ok": True, "stills": stills, "warnings": [], "errors": [], "gpu_ms": {"total": 2.0, "passes": {}},
              "layers": 1, "clips": 0}
    report.update(script.get("report", {}))
    (out / "still.json").write_text(json.dumps(report))
with (root / "runs.txt").open("a") as f:
    f.write(f"end {time.monotonic()}\n")
sys.exit(script.get("exit", 0))
"""


def _install(path: Path, source: str) -> Path:
    path.write_text(source)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class FakeClaude:
    """`CROWD_CLAUDE` points here. `script` sets what the next run prints and how it ends."""

    def __init__(self, root: Path, monkeypatch) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("CROWD_CLAUDE", str(_install(root / "claude", FAKE_CLAUDE)))
        monkeypatch.setenv("FAKE_CLAUDE_DIR", str(root))

    def script(self, events: list[dict], then: str | int = 0, die_on_sigint: bool = True) -> None:
        (self.root / "stream.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        (self.root / "then.txt").write_text(str(then))
        marker = self.root / "die_on_sigint"
        marker.unlink(missing_ok=True)
        if die_on_sigint:
            marker.touch()

    @property
    def argv(self) -> list[str]:
        return json.loads((self.root / "argv.json").read_text())

    @property
    def env(self) -> dict:
        return json.loads((self.root / "env.json").read_text())

    @property
    def pid(self) -> int:
        return int((self.root / "pid.txt").read_text())

    @property
    def cwd(self) -> str:
        return (self.root / "cwd.txt").read_text()

    @property
    def signals(self) -> list[str]:
        path = self.root / "signals.txt"
        return path.read_text().split() if path.exists() else []

    def flag(self, name: str) -> str:
        return self.argv[self.argv.index(name) + 1]


class FakeEngineBinary:
    """`CROWD_RENDER_CORE` points here. Writes `still.json` as `--still` does, shaped by `script`."""

    def __init__(self, root: Path, monkeypatch) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("CROWD_RENDER_CORE", str(_install(root / "render-core", FAKE_ENGINE)))
        monkeypatch.setenv("FAKE_ENGINE_DIR", str(root))
        self.script()

    def script(self, *, write: bool = True, exit: int = 0, **report) -> None:
        (self.root / "script.json").write_text(json.dumps({"write": write, "exit": exit, "report": report}))

    @property
    def argv(self) -> list[str]:
        return json.loads((self.root / "argv.json").read_text())

    def intervals(self) -> list[tuple[float, float]]:
        lines = (self.root / "runs.txt").read_text().split("\n")
        starts = [float(x.split()[1]) for x in lines if x.startswith("start")]
        ends = [float(x.split()[1]) for x in lines if x.startswith("end")]
        return list(zip(starts, ends, strict=True))
