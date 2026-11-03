"""Boot a windowless engine on a free port with a real show's pack, the way `real_engine_check.py` does. Never :9123."""

import json
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "render-core" / "target" / "release" / "render-core"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def windowless(root: Path, pack: str, size: tuple[int, int], frames: int = 400_000) -> Iterator[str]:
    """Paced, with an empty scene and library effects, so it can stay up for a whole Maker run."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "scene.json").write_text(json.dumps({"version": 1, "pack": pack, "transport": {"bpm": 120}, "layers": []}))
    (root / "scenario.json").write_text(json.dumps({
        "description": "crowd real check", "scene": "scene.json", "size": list(size), "warmup_frames": 1,
        "frames": frames, "paced": True, "preview": {"size": list(size), "params": {"source": "live"}}}))
    if not (root / "effects").exists():
        shutil.copytree(Path.home() / "WZRD" / "effects", root / "effects")
    port = free_port()
    log = open(root / "engine.log", "w")  # noqa: SIM115  the engine holds it for its whole life
    proc = subprocess.Popen(
        [str(ENGINE), "--bench", str(root / "scenario.json"), "--bench-out", str(root / "bench.json"),
         "--ws-addr", f"127.0.0.1:{port}"], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(400):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise RuntimeError(f"engine never opened :{port}: {(root / 'engine.log').read_text()[-800:]}")
        yield f"ws://127.0.0.1:{port}"
    finally:
        proc.terminate()
        proc.wait(timeout=30)
