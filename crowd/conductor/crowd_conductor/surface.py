"""The surface kit (D6) and the QR image (D7).

The kit is built from whatever the show's pack says, at gig start: `regions_map.png` (photo, each region outlined and
named) and `regions.md` (id, label, group, box, plain position) for the Maker; `wall.jpg` (the clean photo) and each
region's traced outline for the phones. Both read the same names.

Reads the pack as files, like the engine: `pack.json`, with `<pack>/identity.json` merged over it (labels override
the manifest's; a group of the same id replaces its members; `[]` is a tombstone; unknown members drop).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import segno
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

_GRID = 320  # phones get outlines traced at this many cells across: finer only adds bytes to every state poll
_WALL_WIDTH = 1280  # about a 3x phone's width
_COLORS = ["#ff4d4d", "#4dd2ff", "#ffd24d", "#7dff4d", "#ff4dd2", "#4d7dff", "#ff9d4d", "#b84dff", "#4dffb8"]


class NoPack(Exception):
    pass


@dataclass(frozen=True)
class SurfaceKit:
    canvas: tuple[int, int]
    dark: str  # `nano_banana`'s image_1
    lit: str | None
    map_png: str
    regions_md: str  # the text, inlined in a Maker's first prompt
    regions: list[dict]  # public part for the web: id, label, group
    unlabelled: list[str]  # regions still named by their id
    pack_dir: str = ""  # `piece.json`'s `pack`
    groups: dict[str, list[str]] = field(default_factory=dict)  # every group, for the Gate's selector check
    wall_jpg: str = ""  # the clean photo the phones show
    phone_regions: list[dict] = field(default_factory=list)  # `regions` + `shape` and `at`, biggest first


def find_pack(show_dir: Path) -> Path:
    """The pack the show's scene points at, else its newest."""
    show_dir = Path(show_dir)
    scene = show_dir / "scene.json"
    if scene.is_file():
        try:
            pack = json.loads(scene.read_text()).get("pack")
        except ValueError:
            pack = None
        if pack:
            candidate = (show_dir / pack).resolve()
            if (candidate / "pack.json").is_file():
                return candidate
    packs = sorted((show_dir / "packs").glob("*/pack.json"))
    if not packs:
        raise NoPack(f"{show_dir} has no pack")
    return packs[-1].parent


def surface_stamp(show_dir: Path) -> tuple:
    """What a kit is built from, as (pack, files with mtime and size): a rebuilt pack, relabelled regions or a new
    surface crop changes it. Stats only, so it's cheap enough to run on every sync."""
    pack_dir = find_pack(Path(show_dir))
    files = [p for d in (pack_dir, pack_dir / "masks") if d.is_dir() for p in d.iterdir() if p.is_file()]
    return str(pack_dir), tuple(sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files))


def read_pack(pack_dir: Path) -> tuple[dict, list[dict], dict[str, list[str]]]:
    """(manifest, regions with merged labels, group id -> members)."""
    manifest = json.loads((pack_dir / "pack.json").read_text())
    try:
        identity = json.loads((pack_dir / "identity.json").read_text())
    except (OSError, ValueError):
        identity = {}
    labels = identity.get("labels") or {}
    regions = [dict(r, label=labels.get(r["id"]) or r.get("label") or r["id"])
               for r in manifest.get("regions") or manifest.get("layers") or []]
    known = {r["id"] for r in regions}
    groups: dict[str, list[str]] = {}
    for group in manifest.get("groups") or []:
        groups.setdefault(group["id"], []).extend(group.get("members") or [])
    for region in regions:  # an old pack's region `tags` are groups
        for tag in region.get("tags") or []:
            groups.setdefault(tag, []).append(region["id"])
    for group_id, members in (identity.get("groups") or {}).items():
        groups[group_id] = list(members)
    merged = {g: [m for m in dict.fromkeys(members) if m in known] for g, members in groups.items()}
    return manifest, regions, {g: members for g, members in merged.items() if members}


def _position(region: dict, canvas: tuple[int, int]) -> str:
    x0, y0, x1, y1 = region["bbox"]
    cx, cy = region.get("centroid") or ((x0 + x1) / 2, (y0 + y1) / 2)
    w, h = canvas
    wide, tall = (x1 - x0) / w, (y1 - y0) / h
    side = "across the whole width" if wide > 0.8 else ("left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "centre")
    level = "full height" if tall > 0.8 else ("upper" if cy < h / 3 else "lower" if cy > 2 * h / 3 else "middle")
    return f"{level} {side}"


def region_line(region: dict, groups: list[str], canvas: tuple[int, int]) -> str:
    """`` `dormer_2` "Second dormer": group dormers; upper left; box 212,88 74x96 ``"""
    x0, y0, x1, y1 = region["bbox"]
    parts = ([f"group {', '.join(groups)}"] if groups else []) + [
        _position(region, canvas), f"box {x0},{y0} {x1 - x0}x{y1 - y0}"]
    return f'`{region["id"]}` "{region["label"]}": ' + "; ".join(parts)


def _label_point(solid: Image.Image) -> tuple[float, float]:
    """The middle of a region's thickest part. Real regions are U-shaped or in several pieces, so their centroid can
    sit on something else entirely: a label there would name the wrong part of the building."""
    small = solid.copy()
    small.thumbnail((200, 200))
    scale = solid.width / small.width
    deepest = ImageOps.expand(small, 1, 0)  # so erosion also eats in from the canvas edge
    while (thinner := deepest.filter(ImageFilter.MinFilter(3))).getbbox():
        deepest = thinner
    box = deepest.getbbox()
    if box is None:
        return solid.width / 2, solid.height / 2
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lit = [(x, y) for y in range(y0, y1) for x in range(x0, x1) if deepest.getpixel((x, y))]
    x, y = min(lit, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
    return (x - 1) * scale, (y - 1) * scale


def _draw_map(photo: Path, pack_dir: Path, regions: list[dict], dest: Path) -> None:
    base = Image.open(photo).convert("RGB")
    thickness = max(3, base.width // 400) | 1  # MaxFilter takes odd sizes
    points = []
    for n, region in enumerate(regions):
        mask = Image.open(pack_dir / region["mask"]).convert("L").resize(base.size)
        solid = mask.point(lambda v: 255 if v >= 128 else 0)
        points.append(_label_point(solid))
        outline = ImageChops.subtract(solid, solid.filter(ImageFilter.MinFilter(thickness)))
        base.paste(Image.new("RGB", base.size, _COLORS[n % len(_COLORS)]), mask=outline)
    draw = ImageDraw.Draw(base)
    font = ImageFont.load_default(size=max(14, base.width // 70))
    placed: list[tuple[float, float, float, float]] = []
    for n, (region, (px, py)) in enumerate(zip(regions, points, strict=True)):
        left, top, right, bottom = draw.textbbox((0, 0), region["label"], font=font, stroke_width=2)
        w, h = right - left, bottom - top
        x = min(max(0.0, px - w / 2), base.width - w)
        y = min(max(0.0, py - h / 2), base.height - h)
        # Names of overlapping regions would print on top of each other: step down until there's room.
        while any(x < b[2] and x + w > b[0] and y < b[3] and y + h > b[1] for b in placed) and y + 2 * h < base.height:
            y += h + 2
        placed.append((x, y, x + w, y + h))
        draw.text((x, y), region["label"], font=font, fill=_COLORS[n % len(_COLORS)], stroke_width=2,
                  stroke_fill="black")
    base.save(dest, "PNG")


def _trace(solid: Image.Image) -> list[list[tuple[int, int]]]:
    """Closed outer and hole outlines of a binary image: every cell edge between filled and empty, chained into loops."""
    w, h = solid.size
    px = solid.tobytes()

    def filled(x: int, y: int) -> bool:
        return 0 <= x < w and 0 <= y < h and bool(px[y * w + x])

    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for y in range(h):
        for x in range(w):
            if not filled(x, y):
                continue
            if not filled(x, y - 1):
                edges.setdefault((x, y), []).append((x + 1, y))
            if not filled(x + 1, y):
                edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
            if not filled(x, y + 1):
                edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
            if not filled(x - 1, y):
                edges.setdefault((x, y + 1), []).append((x, y))
    loops = []
    while edges:
        start = next(iter(edges))
        loop, at = [start], start
        while True:
            ends = edges[at]
            to = ends.pop()
            if not ends:
                del edges[at]
            if to == start:
                break
            loop.append(to)
            at = to
        loops.append(loop)
    return loops


def _simplify(points: list[tuple[int, int]], tolerance: float) -> list[tuple[int, int]]:
    """Douglas-Peucker on an open run of points: takes the cell staircase out of diagonal edges."""
    keep = [0, len(points) - 1]
    stack = [(0, len(points) - 1)]
    while stack:
        first, last = stack.pop()
        (ax, ay), (bx, by) = points[first], points[last]
        dx, dy = bx - ax, by - ay
        length = (dx * dx + dy * dy) ** 0.5 or 1.0
        far, far_d = None, tolerance
        for i in range(first + 1, last):
            d = abs(dy * (points[i][0] - ax) - dx * (points[i][1] - ay)) / length
            if d > far_d:
                far, far_d = i, d
        if far is not None:
            keep.append(far)
            stack += [(first, far), (far, last)]
    return [points[i] for i in sorted(keep)]


def _loop_area(loop: list[tuple[int, int]]) -> float:
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(loop, loop[1:] + loop[:1], strict=True))) / 2


def _phone_shape(mask: Image.Image) -> tuple[str, list[int], int]:
    """(SVG path, the label's point, filled cells). Coordinates are 0-1000 on both axes, so they lie on the photo at any
    size: a phone stretches them over the image it shows and needs no canvas size. Specks and pinholes are dropped."""
    scale = _GRID / max(mask.size)
    size = (max(1, round(mask.width * scale)), max(1, round(mask.height * scale)))
    solid = mask.convert("L").resize(size).point(lambda v: 255 if v >= 128 else 0)
    subpaths = []
    for loop in _trace(solid):
        if _loop_area(loop) < 16:
            continue
        # A closed loop has no ends to anchor on: split it at the point farthest from its start and simplify each half.
        mid = max(range(len(loop)), key=lambda i: (loop[i][0] - loop[0][0]) ** 2 + (loop[i][1] - loop[0][1]) ** 2)
        points = _simplify(loop[:mid + 1], 1.0)[:-1] + _simplify([*loop[mid:], loop[0]], 1.0)[:-1]
        coords = [(round(x * 1000 / size[0]), round(y * 1000 / size[1])) for x, y in points]
        subpaths.append("M" + "L".join(f"{x} {y}" for x, y in coords) + "Z")
    px, py = _label_point(solid)
    return "".join(subpaths), [round(px * 1000 / size[0]), round(py * 1000 / size[1])], solid.histogram()[255]


def _phone_regions(pack_dir: Path, regions: list[dict], public: list[dict]) -> list[dict]:
    """Biggest first: the page stacks them in this order, so a small region on a big one stays tappable."""
    shaped = []
    for region, entry in zip(regions, public, strict=True):
        shape, at, cells = _phone_shape(Image.open(pack_dir / region["mask"]))
        if shape:
            shaped.append((cells, {**entry, "shape": shape, "at": at}))
    return [entry for _, entry in sorted(shaped, key=lambda item: -item[0])]


def build_kit(show_dir: Path, out_dir: Path) -> SurfaceKit:
    pack_dir = find_pack(Path(show_dir))
    manifest, regions, groups = read_pack(pack_dir)
    canvas = tuple(manifest.get("projector_resolution") or (0, 0))
    dark = pack_dir / manifest["surface"]
    lit = pack_dir / manifest["surface_lit"] if manifest.get("surface_lit") else None
    if lit and not lit.is_file():
        lit = None
    groups_of = {r["id"]: [g for g, members in groups.items() if r["id"] in members] for r in regions}
    out_dir.mkdir(parents=True, exist_ok=True)
    text = "\n".join(region_line(r, groups_of[r["id"]], canvas) for r in regions) + "\n"
    (out_dir / "regions.md").write_text(text)
    map_path = out_dir / "regions_map.png"
    _draw_map(lit or dark, pack_dir, regions, map_path)
    wall_path = out_dir / "wall.jpg"
    wall = Image.open(lit or dark).convert("RGB")
    wall.thumbnail((_WALL_WIDTH, _WALL_WIDTH))
    wall.save(wall_path, "JPEG", quality=82, optimize=True)
    public = [{"id": r["id"], "label": r["label"], "group": (groups_of[r["id"]] or [None])[0]} for r in regions]
    return SurfaceKit(
        canvas=canvas, dark=str(dark), lit=str(lit) if lit else None, map_png=str(map_path), regions_md=text,
        regions=public, unlabelled=[r["id"] for r in regions if r["label"] == r["id"]], pack_dir=str(pack_dir),
        groups=groups, wall_jpg=str(wall_path), phone_regions=_phone_regions(pack_dir, regions, public))


def make_qr(url: str, dest: Path) -> Path:
    """Error correction M, the standard 4-module white border, white squares: it replaces pixels on the wall (D7)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    segno.make(url, error="m", boost_error=False).save(str(dest), scale=16, border=4, dark="black", light="white")
    return dest
