"""Project-local file store — the local replacement for the S3 publish path.

Every tool used to write into `/tmp` and then hand the file to
`file_io.upload()`, which pushed it to S3 and returned a public URL. That made
the offline pipeline unusable without cloud credentials, and left the engine
unable to consume its own packs (render-core reads masks off local disk).

Here, outputs land in a **project folder** on this machine and tools return
absolute local paths. Since `file_io.resolve_input()` already accepts local
paths, chaining tools keeps working unchanged.

Layout — the fixed folder map (`LAYOUT`, show-setup G4; created lazily)::

    projects/<name>/
      project.json        locked canvas (C1; absent = legacy project)
      assets.json         named assets (`assets.py`, A1) — the hub writes it
      scene.json          engine entry point (authored by the engine/UI)
      captures/           raw venue photos (import_photos)
      surfaces/           rectify_surface runs (<run>_lit/_surface/_ambient.png)
      segmentation/       colour region maps (nano_banana dest="project/segmentation")
      regions/<run>/      extract_color_regions mask runs
      styles/             style images for this show
      generated/          dest="project" generator outputs, subtraction stills
      video/              processed video (subtract / reproject / simulate)
      packs/<pack>/       packs (pack.json + masks/ + references/)
      prompts/<kind>/     this show's prompt templates (`prompts.py`, P1)

`packs/` sits next to `scene.json` deliberately: render-core resolves a scene's
`pack` relative to the scene file, so a project folder *is* a scene directory.
Effects aren't in a show: the app runs every show on one library, `~/WZRD/effects`
(`wzrd-app/src-tauri/src/effects_home.rs`). A show made before that may still hold
an `effects/` folder, which the app only reads to pick up shaders the library lacks.
Headless, pass it with `render-core --effects ~/WZRD/effects`.

The show a call resolves against (`active_show`): what the app's route or an
app-only tool's `project=` set for the call, else the show open in the app (the
Studio selection's `project`, which only the app writes), else the `WZRD_PROJECT`
env var (headless). No agent can aim at another show or set the value. With
neither, or a name with no folder, project tools refuse (`NO_SHOW`). Override the
root that projects live under with `WZRD_PROJECTS_ROOT`.

Generators (nano_banana, texture_flow, kling_*, …) no longer write here: their
outputs go to the media library (`library.output_path`); only venue tools and
`dest="project"` calls use `output_path` below.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tempfile
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

from fastmcp.exceptions import ToolError

_REPO_ROOT = Path(__file__).resolve().parent.parent

#: Output kind -> subdirectory. Passing an unknown kind just creates that dir.
SURFACES = "surfaces"
GENERATED = "generated"
VIDEO = "video"
REGIONS = "regions"
CAPTURES = "captures"
PACKS = "packs"
SEGMENTATION = "segmentation"
STYLES = "styles"
PROMPTS = "prompts"
EFFECTS = "effects"
CONDITIONING = "conditioning"  # wzrd.conditioning.FOLDER

#: The fixed folder map (G4): folder -> what goes there. Returned by
#: `describe()` (set_project, show_info, /api/project) so the UI and an
#: agent file things the same way.
LAYOUT: dict[str, str] = {
    CAPTURES: "raw venue photos — lit (projector white) and ambient (room lit)",
    SURFACES: "rectify_surface runs: <run>_lit.png, <run>_surface.png, <run>_ambient.png (once locked in: only the pinned run)",
    SEGMENTATION: "colour region maps (segmentation renders; once locked in: only the pinned map)",
    REGIONS: "region mask runs, one <run>/ per extract_color_regions call; after a build only <pack>/: the built regions, ids + labels in its islands.json",
    STYLES: "style images for this show",
    GENERATED: 'generator outputs sent here with dest="project", subtraction stills',
    VIDEO: "processed video (subtraction, reprojection, simulated views)",
    PACKS: "packs the engine loads (pack.json + masks/)",
    PROMPTS: "this show's prompt templates (<kind>/<name>.json)",
    CONDITIONING: "conditioning maps of the surface (edges, regions, depth…): <id>.png, pass as \"map:<id>\"; show setup remakes them",
}

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")

NO_SHOW = "no show open: ask the operator to open one in the app"
NO_SHOW_PIN = ""  # `call_project` value: this call started with no show, and stays without one

# The running tool call's show, pinned by `logged_tool` or a hub route. None = not
# pinned: read the selection now.
call_project: ContextVar[str | None] = ContextVar("wzrd_call_project", default=None)


# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------
def projects_root() -> Path:
    """Directory holding all projects (repo-local `projects/`, gitignored)."""
    env = os.getenv("WZRD_PROJECTS_ROOT")
    root = Path(env).expanduser() if env else _REPO_ROOT / "projects"
    return root.resolve()


def slugify(name: str) -> str:
    """Reduce a free-form project name to a safe single path segment."""
    slug = _SLUG_RE.sub("-", name.strip()).strip("-._")
    if not slug:
        raise ValueError(f"project name {name!r} has no usable characters")
    return slug


def active_show() -> str | None:
    """The show this call resolves against, or None (see the module docstring)."""
    pinned = call_project.get()
    if pinned is not None:
        return pinned or None
    name = None
    try:
        from . import library

        name = library.selection().get("project")
    except Exception:  # noqa: BLE001 — no library yet is not an error here
        pass
    name = name or os.getenv("WZRD_PROJECT")
    if not name:
        return None
    try:
        slug = slugify(name)
    except ValueError:
        return None
    # A scene dir that isn't a show (WZRD_SCENE=../render-core/examples) has no folder here.
    return slug if (projects_root() / slug).is_dir() else None


def active_project() -> str:
    """`active_show`, for what can't run without one: refuses when no show is open."""
    show = active_show()
    if not show:
        raise ToolError(NO_SHOW)
    return show


def set_project(name: str) -> Path:
    """Make *name* the project for the rest of this call, creating it if needed."""
    call_project.set(slugify(name))
    path = project_dir()
    path.mkdir(parents=True, exist_ok=True)
    # The folder map is real on disk from the start, so Finder, Studio's
    # tree and the setup wizard all see the same empty slots.
    for kind in LAYOUT:
        (path / kind).mkdir(exist_ok=True)
    return path


def project_dir(name: str | None = None) -> Path:
    """Absolute path of a project folder (not created)."""
    return projects_root() / (slugify(name) if name else active_project())


def kind_dir(kind: str) -> Path:
    """Absolute path of one output subdirectory, created on demand."""
    path = project_dir() / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_projects() -> list[str]:
    """Existing project names, newest-modified first."""
    root = projects_root()
    if not root.is_dir():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    return [p.name for p in sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)]


def layout(name: str | None = None) -> dict[str, dict]:
    """The folder map with absolute paths: folder -> {path, what}."""
    root = project_dir(name)
    return {k: {"path": str(root / k), "what": what} for k, what in LAYOUT.items()}


def describe(name: str | None = None) -> dict:
    """Summary of a project (default: the active one) — what `set_project`,
    `show_info` and `/api/project` report: folder map + named assets."""
    from . import assets

    name = slugify(name) if name else active_project()
    root = project_dir(name)
    meta = read_project_file(name) if root.is_dir() else None
    return {
        "project": name,
        "project_dir": str(root),
        "exists": root.is_dir(),
        "canvas": meta.get("canvas") if meta else None,
        "layout": layout(name),
        "assets": assets.list_assets(name) if root.is_dir() else {},
    }


# ---------------------------------------------------------------------------
# surface_reading.md — what a keyframe prompt needs to know about this wall. A file
# on purpose: the operator can edit it, and Crowd reads it from the show folder.
# ---------------------------------------------------------------------------
SURFACE_READING = "surface_reading.md"
SURFACE_READING_MAX = 1500


def surface_reading(name: str | None = None) -> str | None:
    path = project_dir(name) / SURFACE_READING
    return path.read_text(encoding="utf-8").strip() or None if path.is_file() else None


def save_surface_reading(reading: str) -> str:
    path = project_dir() / SURFACE_READING
    path.write_text(reading.strip() + "\n", encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# project.json — the locked canvas (C1, D7). Its old `spend_cap_usd` is
# ignored: the cap is daily and global now (`jobs.py`).
# ---------------------------------------------------------------------------
PROJECT_FILE = "project.json"
PROJECT_SCHEMA = 1
_TIERS = {1: "1K", 2: "2K", 4: "4K"}


def native_canvases() -> dict[str, tuple[int, int]]:
    """Every allowed canvas: Nano Banana's native sizes, "WxH" -> (w, h)."""
    from wzrd.utils import NANO_BANANA_SIZES

    return {
        f"{w * k}x{h * k}": (w * k, h * k)
        for (w, h) in NANO_BANANA_SIZES.values() for k in _TIERS
    }


def parse_canvas(value: str) -> tuple[int, int]:
    """'16:9' (that aspect's 1K size) or 'WxH' (must be a native size) -> (w, h)."""
    from wzrd.utils import NANO_BANANA_SIZES

    v = value.strip().lower().replace(" ", "")
    if v in NANO_BANANA_SIZES:
        return NANO_BANANA_SIZES[v]
    sizes = native_canvases()
    if v in sizes:
        return sizes[v]
    names = ", ".join(f"{k} ({w}x{h})" for k, (w, h) in NANO_BANANA_SIZES.items())
    raise ValueError(
        f"canvas {value!r} is not a Nano Banana native size. Give an aspect — {names} — "
        f"or one of those sizes doubled/quadrupled (2K/4K), e.g. '2752x1536'."
    )


def canvas_aspect(size: tuple[int, int]) -> tuple[str, str]:
    """(aspect name, resolution tier) of a native canvas, e.g. ('16:9', '2K')."""
    from wzrd.utils import NANO_BANANA_SIZES

    for name, (w, h) in NANO_BANANA_SIZES.items():
        for k, tier in _TIERS.items():
            if (w * k, h * k) == tuple(size):
                return name, tier
    raise ValueError(f"{size[0]}x{size[1]} is not a native canvas")


def project_file(name: str | None = None) -> Path:
    return project_dir(name) / PROJECT_FILE


def read_project_file(name: str | None = None) -> dict | None:
    """The project's `project.json`, or None for a legacy project."""
    path = project_file(name)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def write_project_file(data: dict, name: str | None = None) -> None:
    """Atomic write (temp file + rename) — the app may read it any time."""
    path = project_file(name)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def canvas() -> tuple[int, int] | None:
    """The active project's locked canvas (w, h), or None (legacy project, or no show open)."""
    if not active_show():
        return None
    meta = read_project_file()
    if meta and meta.get("canvas"):
        w, h = meta["canvas"]
        return int(w), int(h)
    return None


def _has_content(root: Path) -> bool:
    # Effects don't count: an older show holds a copy of the library before its
    # canvas locks, and shaders aren't authored in canvas pixels.
    return any(
        p.is_file() and not p.name.startswith(".") and p.name != PROJECT_FILE
        and not p.is_relative_to(root / EFFECTS)
        for p in root.rglob("*")
    )


def lock_canvas(value: str) -> tuple[int, int]:
    """Set the active project's canvas once (C1). Same value again is a no-op;
    a different one, or a canvas for a project that already holds files
    without one (legacy), is an error."""
    size = parse_canvas(value)
    root = project_dir()
    meta = read_project_file()
    if meta and meta.get("canvas"):
        current = tuple(meta["canvas"])
        if current != size:
            raise ValueError(
                f"project {active_project()!r} is locked to canvas {current[0]}x{current[1]}; "
                f"a canvas never changes — start a new project for {size[0]}x{size[1]}"
            )
        return size
    if root.is_dir() and _has_content(root):
        raise ValueError(
            f"project {active_project()!r} already holds files made without a canvas (a legacy "
            f"project); a canvas is chosen once, for new projects only — start a new project"
        )
    root.mkdir(parents=True, exist_ok=True)
    data = {"schema": PROJECT_SCHEMA, **(meta or {})}
    data["canvas"] = list(size)
    write_project_file(data)
    return size


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
def stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def unique(directory: Path, stem: str, ext: str) -> Path:
    """First free `<stem><ext>`, `<stem>_2<ext>`, … in *directory*."""
    candidate = directory / f"{stem}{ext}"
    n = 2
    while candidate.exists():
        candidate = directory / f"{stem}_{n}{ext}"
        n += 1
    return candidate


def output_path(tool: str, ext: str, kind: str = GENERATED, name: str = "") -> str:
    """Reserve a fresh output file path inside the active project.

    Tools write straight to this path, so nothing has to be copied afterwards.
    Libraries that emit sidecar files next to their output (the alignment-aid
    video, for instance) land in the project folder for free.
    """
    if ext and not ext.startswith("."):
        ext = f".{ext}"
    stem = slugify(name) if name else f"{tool}_{stamp()}"
    return str(unique(kind_dir(kind), stem, ext))


def output_dir(tool: str, kind: str = GENERATED, name: str = "") -> str:
    """Reserve a fresh output *directory* inside the active project."""
    stem = slugify(name) if name else f"{tool}_{stamp()}"
    path = unique(kind_dir(kind), stem, "")
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


# ---------------------------------------------------------------------------
# Storing files that were produced elsewhere
# ---------------------------------------------------------------------------
def store(
    src: str,
    tool: str = "file",
    kind: str = GENERATED,
    ext: str = "",
    name: str = "",
    move: bool | None = None,
) -> str:
    """Place an existing file into the active project; returns its new path.

    Used for files WZRD did not write directly — a download from FAL, a camera
    frame, a library output that chose its own path.

    `move=None` (default) moves the file when it sits in the system temp dir
    and copies otherwise, so a caller's own inputs are never consumed.
    """
    source = Path(src).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"cannot store missing file: {source}")

    if move is None:
        move = _is_temp(source)

    dest = Path(output_path(tool, ext or source.suffix, kind=kind, name=name))
    if move:
        shutil.move(str(source), dest)
    else:
        shutil.copy2(source, dest)
    return str(dest)


def _is_temp(path: Path) -> bool:
    try:
        return path.is_relative_to(Path(tempfile.gettempdir()).resolve())
    except AttributeError:  # pragma: no cover — Python < 3.9
        return str(path).startswith(tempfile.gettempdir())


# ---------------------------------------------------------------------------
# Downloading remote results straight into the project
# ---------------------------------------------------------------------------
async def download_async(
    url: str,
    tool: str = "download",
    kind: str = GENERATED,
    ext: str = "",
    name: str = "",
    dest: str | None = None,
) -> str:
    """Stream a remote result to *dest* (a reserved path — generators pass a
    `library.output_path`), else into the active project; returns the path.

    Results come home to disk instead of being re-hosted.
    """
    import httpx

    if not ext:
        from urllib.parse import urlparse

        ext = Path(urlparse(url).path).suffix

    dest = Path(dest) if dest else Path(output_path(tool, ext, kind=kind, name=name))
    async with httpx.AsyncClient(follow_redirects=True, timeout=300) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with dest.open("wb") as fh:
                async for chunk in resp.aiter_bytes():
                    fh.write(chunk)
    return str(dest)


# ---------------------------------------------------------------------------
# Async wrappers (file moves/copies can be slow for video)
# ---------------------------------------------------------------------------
async def store_async(
    src: str,
    tool: str = "file",
    kind: str = GENERATED,
    ext: str = "",
    name: str = "",
    move: bool | None = None,
) -> str:
    """Async version of `store` — offloads the copy/move to a thread."""
    return await asyncio.to_thread(store, src, tool, kind, ext, name, move)
