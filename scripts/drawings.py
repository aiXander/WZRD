#!/usr/bin/env python
"""Drawings people sent in -> one clip each -> a deck. The mechanical half of the skill `render-drawings`.

  uv run python scripts/drawings.py CMD DIR [ID ...]      DIR: <show>/…/drawings, one folder per drawing: photo.jpg + idea.json

  prepare DIR                    square every new photo onto the canvas and make its free fallback clip
  prepare DIR ID X,Y X,Y X,Y X,Y …by hand, for a photo that was refused: the drawing's top-left, top-right, bottom-right and
                                 bottom-left corner in the photo, as fractions (0-1)
  status  DIR                    where every drawing stands, what is next, and what the waiting ones cost
  keys    DIR ID                 make the keyframes of <ID>/plan.json with Nano Banana (paid; only the missing or changed ones)
  queue   DIR ID ...             send the films of these plans to the GPU box (h3.py); safe to repeat
  pull    DIR                    fetch finished films, contact sheets, and the review page with its address
  redo    DIR ID WHY             throw away the last film before Xander sees it: it counts as a failed try
  flag    DIR ID WHY             ask Xander first: a card on the review page; 3+ makes it, 1-2 leaves it out
  deck    DIR [--final] [--deck Kids] [--show NAME]   approved films into the deck; --final: the fallback for all the rest

plan.json: {"keyframes": [{"name": "scan"}, {"name": "full", "prompt": "…", ["from": ["scan"]]}, …],
            "prompts": [one per transition], "seconds": [one per prompt], "sound": "…", ["style": "…"]}
A drawing's whole history is its folder: plan.json (yours), state.json (this script's). Xander's scores are in
DIR/_review/labels.json: 3-5 approved, 1-2 or any note = redo, two failures = the fallback.
"""
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from h3_local import h3  # noqa: E402

HUB = "http://127.0.0.1:8787"
PAGE = Path.home() / ".claude/skills/labeling-ui/assets"  # Xander's scoring page: label.html + serve.py
TRIES = 2
SIZE = "1024x576"
STYLE = "a child's own wobbly pen lines, kept crooked and unfinished, thick wet poster paint, jerky stop-motion, twelve drawings a second"
LOCKED = "The whole drawing, seen front-on, never moves or grows: {} Locked-off camera, no zoom, black stays pure black."
KEEP = ("image_1 is a real child's drawing as light on black. Keep every shape exactly where and how it is drawn: same place, "
        "same size, same wobble, same framing. ")
NO_TEXT = " No new figures, no new text or letters."
FILM_MIN = {1: 5.6, 2: 9.8}  # GPU minutes by number of transitions, as measured
IMAGE_USD = 0.055
ORDER = ("to square by hand", "ask Xander (flagged)", "to make", "to redo", "rendering", "to score", "approved", "fallback", "left out")
# twin: STATUS in crowd/web/src/app/g/[slug]/admin/[key]/page.tsx
PAGE_CODES = dict(zip(ORDER, ("square", "ask", "wait", "wait", "render", "review", "approved", "fallback", "out")))


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


class Drawing:
    def __init__(self, box, folder):
        self.box, self.dir, self.id = box, folder, folder.name
        self.job = f"{box.prefix}{self.id}_"  # job, card and file names: never the child's name
        self.state = {"keys": {}, "attempts": []} | read_json(folder / "state.json", {})
        self.idea = read_json(folder / "idea.json", {})

    def save(self):
        write_json(self.dir / "state.json", self.state)

    scan = property(lambda self: self.dir / "scan.light.png")
    fallback = property(lambda self: self.dir / f"{self.job}fallback.mp4")

    def verdict(self, a):
        """One try: bad | error | rendering | to score | good | usable (3+, but with a note: he wants it redone)."""
        label = self.box.labels.get(a["id"], {})
        score, note = label.get("score") or 0, (label.get("note") or "").strip()
        if a.get("rejected"):
            return "bad"
        if score >= 3:
            return "usable" if note else "good"
        if score or note:
            return "bad"
        if (self.box.review / f"{a['id']}.mp4").exists():
            return "to score"
        return "error" if a.get("error") else "rendering"

    def best(self):
        """The film for the wall: the newest approved one, else one he scored 3+ with a wish."""
        for want in ("good", "usable"):
            for a in reversed(self.state["attempts"]):
                if self.verdict(a) == want:
                    return self.box.review / f"{a['id']}.mp4"

    def phase(self):
        """(one of ORDER, why). Every folder has exactly one, so the counts always add up to what was sent in."""
        s, score = self.state, lambda card: self.box.labels.get(self.job + card, {}).get("score")
        if s.get("flag") and not score("flag"):
            return "ask Xander (flagged)", s["flag"]
        if s.get("flag") and score("flag") < 3 or (score("fallback") or 5) < 3:
            return "left out", s.get("flag") or "he rejected the fallback"
        if not self.scan.exists():
            return "to square by hand", s.get("problem") or "not prepared yet: run prepare"
        verdicts = [self.verdict(a) for a in s["attempts"]]
        last = verdicts[-1] if verdicts else None
        if last in (None, "error"):
            return "to make", f"the box failed, queue it again: {s['attempts'][-1]['error']}" if last else ""
        if last in ("rendering", "to score"):
            return last, ""
        if last == "good" or len([v for v in verdicts if v in ("bad", "usable")]) >= TRIES:
            return ("approved", "") if self.best() else ("fallback", "")
        a = s["attempts"][-1]
        return "to redo", a.get("rejected") or "Xander: {score}, {note!r}".format(**{"score": None, "note": ""} | self.box.labels[a["id"]])


class Box:
    """The folder of drawings."""

    def __init__(self, path):
        self.dir = Path(path).expanduser().resolve()
        self.show = next((p for p in self.dir.parents if (p / "print" / "sheets.json").exists()), None)
        if not self.dir.is_dir() or not self.show:
            sys.exit(f"{self.dir} is no drawings folder inside a show (the show has print/sheets.json)")
        self.prefix = f"{self.dir.parent.name}_kid_"  # job ids are unique for good on the GPU box
        self.review = self.dir / "_review"
        (self.review / "wall").mkdir(parents=True, exist_ok=True)
        self.labels = read_json(self.review / "labels.json", {}).get("labels", {})
        self.all = [Drawing(self, d) for d in sorted(self.dir.iterdir()) if d.is_dir() and d.name[0] not in "._"]

    def get(self, ids):
        if missing := set(ids) - {d.id for d in self.all}:
            sys.exit(f"no such drawing: {', '.join(sorted(missing))}")
        return [d for d in self.all if d.id in ids]


# -- prepare ---------------------------------------------------------------------------------------------------------

def alive(light, out, seconds=8, fps=24):
    """The free clip: their own strokes, lines wobbling as if still being drawn, up to six loose figures rocking and hopping. Loops."""
    H, W = light.shape[:2]
    light = cv2.dilate(light, np.ones((3, 3), np.uint8))  # a pen line is 1-2 px: thin on a facade
    near = cv2.dilate((light.max(-1) > 40).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    n, blobs, stats, _ = cv2.connectedComponentsWithStats(near)
    figures = [i for i in range(1, n) if stats[i, 2] < W * 0.45 and stats[i, 3] < H * 0.75 and stats[i, 4] > W * H * 0.003]
    figures = sorted(figures, key=lambda i: -stats[i, 4])[:6]
    rest = np.where(np.isin(blobs, figures)[..., None], 0, light).astype(np.uint8)
    layers = [(np.where((blobs == i)[..., None], light, 0).astype(np.uint8), stats[i]) for i in figures]
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    codec = "h264_videotoolbox" if sys.platform == "darwin" else "libx264"
    part = out.with_name("part_" + out.name)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                            "-c:v", codec, "-b:v", "8M", "-pix_fmt", "yuv420p", str(part)], stdin=subprocess.PIPE)
    for f in range(seconds * fps):
        t = f / (seconds * fps) * 2 * math.pi  # one turn = the clip, so whole multiples loop
        frame = rest.copy()
        for k, (img, (x, y, w, h, _)) in enumerate(layers):
            swing = math.sin(t * 5 + k * 1.7)
            m = cv2.getRotationMatrix2D((float(x + w / 2), float(y + h)), 5 * swing, 1)
            m[1, 2] -= 0.02 * H * abs(math.sin(t * 5 + k * 1.7))
            frame = np.maximum(frame, cv2.warpAffine(img, m, (W, H)))
        tick = f * 7 // fps * 13.7
        px, py = xx / W * 40 + tick, yy / W * 40 + tick * 0.53
        dx = np.sin(px * 1.7 + py * 2.9) + np.sin(px * 3.1 - py * 1.3 + 2)
        dy = np.sin(px * 2.3 - py * 1.9 + 4) + np.sin(px * 1.1 + py * 3.7 + 1)
        enc.stdin.write(cv2.remap(frame, xx + 0.7 * dx, yy + 0.7 * dy, cv2.INTER_LINEAR).tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg could not write the fallback clip")
    part.replace(out)


def prepare(box, *args):
    from wzrd.sheets import rectify_drawing

    corners = [tuple(map(float, a.split(","))) for a in args[1:]] or None
    for d in box.get(args[:1]) if args else box.all:
        if not corners and d.scan.exists() and d.fallback.exists():
            continue
        try:
            if corners or not d.scan.exists() or not d.state.get("scan"):
                r = rectify_drawing(d.dir / "photo.jpg", box.show, None, d.dir / "scan", corners=corners)
                Path(r["strokes"]).unlink()
                d.state["scan"] = {k: r[k] for k in ("fit", "page", "ink", "warnings")}
                d.save()
            alive(np.array(Image.open(d.scan).convert("RGB")), d.fallback)
            d.state["problem"] = None
        except Exception as exc:  # noqa: BLE001 - one bad photo must not stop the others
            d.state["problem"] = f"{type(exc).__name__}: {exc}"
        d.save()
        print(d.id, d.state["problem"] or f"ok {d.state['scan']}")


# -- status ----------------------------------------------------------------------------------------------------------

def status(box):
    phases, codes = {name: [] for name in ORDER}, {}
    for d in box.all:
        name, why = d.phase()
        codes[d.id] = PAGE_CODES[name]
        phases[name].append(d.id + (f": {why}" if why else ""))
    write_json(box.dir / "_status.json", codes)  # `crowd gig lights` shows it on the drawings page
    print(f"{len(box.all)} drawings: " + ", ".join(f"{len(v)} {k}" for k, v in phases.items() if v))
    for name, rows in phases.items():
        if rows and name != "approved":
            print(f"\n{name}\n  " + "\n  ".join(rows))
    if waiting := len(phases["to make"]) + len(phases["to redo"]):
        print(f"\n{waiting} films to make: " + " or ".join(
            f"{name} {waiting * FILM_MIN[n] / 60:.1f} GPU hours + ${waiting * n * IMAGE_USD:.2f}" for name, n in (("8 s", 1), ("two steps", 2))))
    print(f"spent on keyframes so far: ${sum(k.get('usd') or 0 for d in box.all for k in d.state['keys'].values()):.2f}"
          f" · scan warnings: {[(d.id, w) for d in box.all for w in (d.state.get('scan') or {}).get('warnings', [])]}")


# -- keyframes and films ---------------------------------------------------------------------------------------------

def hub(path, body=None):
    req = urllib.request.Request(HUB + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    for left in range(10, -1, -1):  # the hub restarts itself onto new code: a few seconds of silence
        try:
            return json.loads(urllib.request.urlopen(req, timeout=120).read())
        except urllib.error.HTTPError as exc:
            sys.exit(f"hub: {exc.read().decode()[:600]}")
        except urllib.error.URLError:
            if not left:
                sys.exit("the hub is down: start the app, or `uv run python -m wzrd_mcp`")
            time.sleep(2)


def image(d, name):
    path = str(d.scan) if name == "scan" else d.state["keys"].get(name, {}).get("path")
    if not path or not Path(path).exists():
        sys.exit(f"{d.id}: no keyframe {name!r} yet (run keys)")
    return path


def keys(box, id):
    d, = box.get([id])
    todo = [k for k in read_json(d.dir / "plan.json", {})["keyframes"] if k["name"] != "scan"]
    for k in todo:
        prompt, refs = KEEP + k["prompt"] + NO_TEXT, k.get("from", ["scan"])
        have = d.state["keys"].get(k["name"])
        if not have or have["prompt"] != prompt or have["from"] != refs or have.get("error"):
            args = {"prompt": prompt, "image_urls": [image(d, r) for r in refs], "resolution": "1K", "dest": str(d.dir)}
            job = hub("/api/render", {"tool": "nano_banana", "args": args, "project": box.show.name})["jobs"][0]["job"]
            have = d.state["keys"][k["name"]] = {"prompt": prompt, "from": refs, "job": job}
            d.save()  # before the wait: a crash here finds the paid image again instead of buying it twice
        while not have.get("path"):
            row = next((j for j in hub("/api/jobs?limit=500")["jobs"] if j["job"] == have["job"]), None)
            if row and row["status"] == "done":
                have |= {"path": row["outputs"][0], "usd": row.get("est_usd")}
            elif not row or row["status"] not in ("running", "queued", "waiting"):
                have["error"] = (row or {}).get("error") or "the job is gone"
                d.save()
                sys.exit(f"{d.id} {k['name']}: {have['error']}")
            else:
                time.sleep(2)
        d.save()
    # What to check: the keyframes in order, then the edges of the child's strokes in magenta over the last one made.
    cells = [Image.open(image(d, k["name"])).convert("RGB").resize((1376, 768)) for k in read_json(d.dir / "plan.json", {})["keyframes"]]
    over = np.array(Image.open(image(d, todo[-1]["name"])).convert("RGB").resize((1376, 768)))
    drawn = (np.array(Image.open(d.scan).convert("RGB").resize((1376, 768))).max(-1) > 90).astype(np.uint8)
    over[cv2.morphologyEx(drawn, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = (255, 0, 255)
    sheet(cells + [Image.fromarray(over)], d.dir / "keys.jpg", cols=2)
    print("\n".join(f"{k}: {v['path']}  ${v.get('usd') or 0:.3f}" for k, v in d.state["keys"].items()))


def sheet(cells, out, cols, w=688):
    h = round(w * cells[0].height / cells[0].width)
    page = Image.new("RGB", (w * cols, h * math.ceil(len(cells) / cols)))
    for n, c in enumerate(cells):
        page.paste(c.resize((w, h)), (n % cols * w, n // cols * h))
    page.save(out, quality=88)
    print("look at", out)


def queue(box, *ids):
    with open(box.dir / ".queue.lock", "w") as lock:  # several agents queue at once
        fcntl.flock(lock, fcntl.LOCK_EX)
        box = Box(box.dir)  # as it stands now: others wrote while this one waited
        on_box = {j["id"] for j in h3.state()[0]}
        for d in box.get(ids):
            tries = d.state["attempts"]
            if d.phase()[0] in ("to make", "to redo"):
                plan, id = read_json(d.dir / "plan.json", {}), f"{d.job}{len(tries) + 1}"
                job = {"id": id, "type": "story", "images": [image(d, k["name"]) for k in plan["keyframes"]], "seconds": plan["seconds"],
                       "prompts": [LOCKED.format(p) for p in plan["prompts"]], "sound": plan["sound"], "style": plan.get("style", STYLE),
                       "size": SIZE, "seed": len(tries) + 1}
                write_json(d.dir / "job.json", [job])
                h3.check(d.dir / "job.json")  # a wrong plan stops here, before it counts as a try
                tries.append({"id": id, "at": time.strftime("%F %T"), "job": job})
                d.save()
            if not tries or d.verdict(tries[-1]) != "rendering" or tries[-1]["id"] in on_box:
                print(f"{d.id}: {d.phase()[0]}")
                continue
            write_json(d.dir / "job.json", [tries[-1]["job"]])
            h3.queue(d.dir / "job.json")


# -- review ----------------------------------------------------------------------------------------------------------

def contact(d, video, out):
    cap = cv2.VideoCapture(str(video))
    n, cells = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), [Image.open(d.scan).convert("RGB")]
    for f in np.linspace(0, n - 2, 11).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, frame = cap.read()
        cells.append(Image.fromarray(frame[..., ::-1]) if ok else Image.new("RGB", (16, 9)))
    sheet(cells, out, cols=4, w=480)


def card(d, id, file, engine, text, tries=1):
    words = " ".join((d.idea.get("words") or "(no words)").split())
    write_json(d.box.review / f"{id}.json", {"image": file, "id": id, "concept": f"{d.id} · {words[:140]}", "prompt": f"{words}\n\n{text}",
                                             "engine": engine, "round": tries, "pair": d.id})


def pull(box):
    _, done = h3.state()
    for d in box.all:
        for a in d.state["attempts"]:
            r = done.get(a["id"])
            if r and "sec" not in a and "error" not in a:
                a |= {"sec": r["sec"]} if r["status"] == "success" else {"error": f"{r['status']}: {r.get('error') or ''}"[:300]}
                d.save()
    if waiting := [d.id for d in box.all if d.phase()[0] == "rendering"]:
        queue(box, *waiting)  # one whose sending was cut off goes out after all
        h3.start()  # and the box carries on after a reboot
    h3.pull(box.review, box.show, box.prefix)
    box, walls = Box(box.dir), []  # that took minutes: agents queued and Xander scored meanwhile
    for d in box.all:
        for n, a in enumerate(d.state["attempts"], 1):
            wall = box.review / "wall" / f"{a['id']}.mp4"
            if not wall.exists() or a.get("rejected"):
                (box.review / f"{a['id']}.json").unlink(missing_ok=True)
                continue
            if not (seen := box.review / f"{a['id']}_sheet.jpg").exists():
                contact(d, wall, seen)
            j = a["job"]
            card(d, a["id"], f"wall/{wall.name}", "film", "\n\n".join([*j["prompts"], f"Sound: {j['sound']}"]), n)
        phase = d.phase()[0]
        if d.state.get("flag"):
            pic = box.review / f"{d.job}flag.jpg"
            Image.open(d.scan if d.scan.exists() else d.dir / "photo.jpg").convert("RGB").save(pic, quality=88)
            card(d, f"{d.job}flag", pic.name, "asks you first", f"FLAGGED: {d.state['flag']}\n3 or more: make it. 1 or 2: leave it out.")
        if phase == "fallback":
            wall = box.review / "wall" / d.fallback.name
            if not wall.exists():
                walls.append((d.fallback, wall))
            card(d, f"{d.job}fallback", f"wall/{wall.name}", "fallback", "Two films failed: their own moving strokes go on the wall. 1 or 2: leave it out.")
    h3.on_wall(walls, box.show.name)
    page(box)
    status(Box(box.dir))


def page(box):
    for f in ("label.html", "serve.py"):
        shutil.copy(PAGE / f, box.review / f)
    if not (config := box.review / "label_config.json").exists():
        write_json(config, {"title": "Drawings: 3+ goes on the wall, 1-2 or a note = redo", "chips": ["recognisable", "story", "colour", "sound"]})
    log = box.review / "serve.log"
    url = log.read_text().strip().splitlines()[-1] if log.exists() and log.read_text().strip() else ""
    try:  # the port may belong to another folder's page by now
        up = json.loads(urllib.request.urlopen(url + "api/config", timeout=3).read())["folder"] == str(box.review)
    except (OSError, ValueError, KeyError):
        up = False
    if not up:
        with open(log, "w") as out:
            subprocess.Popen(["uv", "run", "--no-project", str(box.review / "serve.py")], stdout=out, stderr=out, start_new_session=True)
        while not (url := log.read_text().strip()):
            time.sleep(0.2)
    print("review page:", url)


def redo(box, id, *why):
    d, = box.get([id])
    if not d.state["attempts"]:
        sys.exit(f"{id} has no film yet")
    d.state["attempts"][-1]["rejected"] = " ".join(why) or "rejected"
    d.save()
    (box.review / f"{d.state['attempts'][-1]['id']}.json").unlink(missing_ok=True)
    print(id, *d.phase())


def flag(box, id, *why):
    d, = box.get([id])
    d.state["flag"] = " ".join(why) or "look at this one"
    d.save()
    print(id, *d.phase())


def deck(box, *args):
    opts = dict(zip(args, args[1:]))
    items, without = [], []
    for d in box.all:
        phase, why = d.phase()
        if phase in ("left out", "ask Xander (flagged)"):
            without.append(f"{d.id}: {phase}, {why}")
            continue
        final = "--final" in args  # until then, a film he wants changed waits for its new version
        clip = (d.best() if phase == "approved" or final else None) or (
            d.fallback if (phase == "fallback" or final) and d.fallback.exists() else None)
        if clip:
            items.append(str(clip))
        else:
            without.append(f"{d.id}: {phase}")
    if items:
        r = hub("/api/tool", {"tool": "add_to_deck", "args": {"items": items, "deck": opts.get("--deck", "Kids")},
                              "project": opts.get("--show", box.show.name)})
        there = [x for x in r["skipped"] if x["reason"].startswith("already")]
        without += [f"{Path(x['item']).stem}: refused, {x['reason']}" for x in r["skipped"] if x not in there]
        print(f"deck {r['deck']}: {len(r['added'])} added, {len(there)} were in it already")
    print(f"{len(box.all)} drawings, without a clip in the deck: {without or 'none'}")


CMD = dict(prepare=prepare, status=status, keys=keys, queue=queue, pull=pull, redo=redo, flag=flag, deck=deck)
if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in CMD:
        sys.exit(__doc__)
    try:
        CMD[sys.argv[1]](Box(sys.argv[2]), *sys.argv[3:])
    except subprocess.CalledProcessError as exc:
        if exc.cmd[0] not in ("ssh", "rsync"):
            raise
        sys.exit(f"the GPU box can't be reached ({(exc.stderr or '').strip()[-200:]}): nothing is lost, run this again")
