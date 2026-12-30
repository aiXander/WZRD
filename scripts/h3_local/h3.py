#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy"]
# ///
"""Render on Xander's GPU box (ssh rednax-beast, RTX 3090) with MiniMax H3 and Krea 2. Free. Craft: skill `h3-local`.

  h3.py queue JOBS.json          upload what the jobs name, append them to the box's queue, start the runner
  h3.py status [PREFIX]          done / running / left, seconds per job
  h3.py pull DEST SHOW PREFIX    copy finished outputs whose id starts with PREFIX to DEST, and write DEST/wall/<id>: the
                                 same light on the real wall (WZRD's light model). Curate from wall/. SHOW: projects/<show>
                                 DEST/deleted.txt: ids he threw away, never fetched again
  h3.py check JOBS.json          build the jobs and print length and size; sends nothing to the queue
  h3.py cancel ID...             take waiting jobs off the queue (a running one finishes)
  h3.py start                    start the runner again after it stopped (status says so)

JOBS.json is a list. Every job has `id` (unique for good, so start it with the show and batch: pan1_lava), an optional `folder`
(the batch's own folder in the box's ComfyUI/output/h3_lab/) and `type`:
  keyframe  prompt, map, [strength 1.0, end 1.0, size 1344x768, seed]        H3 still, shaped by the map (~1 min)
  krea      prompt, [size 1376x768, seed, lora, lora_strength .7]            Krea 2 still, ignores the surface (~15 s)
            [image, denoise .8]                                               painted over that picture instead of from nothing
  clip      images [a,b], prompts [a->b], [song, map, strength .7, end .7]   one 5 s morph (~3 min at 800x448)
  loop      images [2..n], prompts [n, the last returns to image 1], [song], … seamless loop (n=4: 18 s, ~11 min)
  story     images [2..n], prompts [n-1; n with "loop": true], seconds [one per prompt], sound "what is heard", [style, map, strength .4,
            end .7, size 1376x768, seed, motion_lora 0, motion]                    6-28 s, no song: H3 makes the sound itself
  seedvr2   video, [size 1920x1088]                                          upscale to that size
  relayvsr  video                                                            upscale x2 (input at most 960 px wide)
clip/loop also take: song_start (seconds, 0), style (added to every prompt), size 800x448, seed, length 124, motion anim2d|animatediff,
  base 1.0, peak 2.5 (beat LoRA strength), feature hybrid. No song: silent, nothing follows a beat, the motion LoRA holds at base, set {"node.input": value} for anything else.
map: a png from projects/<show>/conditioning/, plus map_grow (px, thickens thin lines), map_erase [[x0,y0,x1,y1]] in the
map's own pixels (e.g. a sign's lettering).
Paths are local; relative ones resolve from the jobs file's folder. Runs on the box itself too (all but pull).
"""
import hashlib, io, json, os, re, socket, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HOST, LAB, COMFY = "rednax-beast", "SSD2TB/h3-lab", "SSD2TB/Github_repos/ComfyUI"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONTROL = "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"
MOTION = {"anim2d": ("H3_Anim2D_Motion_V1_768.safetensors", "Anim2D, "), "animatediff": ("H3_AnimateDiff_V2_768.safetensors", "AnimateDiff, ")}
MAX_SIDE = 1920
node = lambda c, **i: dict(class_type=c, inputs=i)
ON_BOX = socket.gethostname() == HOST
ssh = lambda cmd, **k: subprocess.run(["bash", "-c", cmd] if ON_BOX else ["ssh", "-o", "ConnectTimeout=10", HOST, cmd], text=True, check=True, capture_output=True, cwd=Path.home(), **k).stdout
remote = lambda p: str(Path.home() / p) if ON_BOX else f"{HOST}:{p}"


class Uploads:
    """Local file -> content-named file in ComfyUI's input/h3_lab/."""
    def __init__(self, root): self.root, self.files = root, {}
    def _add(self, data, ext):
        n = hashlib.sha256(data).hexdigest()[:16] + ext; self.files[n] = data; return "h3_lab/" + n
    def path(self, p):
        p = Path(os.path.expanduser(p)); p = p if p.is_absolute() else self.root / p
        if not p.is_file(): sys.exit(f"missing file: {p}")
        return p
    def raw(self, p): p = self.path(p); return self._add(p.read_bytes(), p.suffix.lower())
    def song(self, p, start):
        if not start: return self.raw(p)
        return self._add(subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", "120", "-i", str(self.path(p)), "-vn", "-f", "flac", "-"], capture_output=True, check=True).stdout, ".flac")
    def silence(self): return self._add(subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "120", "-f", "flac", "-"], capture_output=True, check=True).stdout, ".flac")
    def image(self, p, w, h):
        from PIL import ImageOps
        b = io.BytesIO(); ImageOps.fit(Image.open(self.path(p)).convert("RGB"), (w, h), Image.LANCZOS).save(b, "PNG"); return self._add(b.getvalue(), ".png")
    def map(self, j):
        im = Image.open(self.path(j["map"])); a = np.asarray(im)
        im = Image.fromarray((a / a.max() * 255).astype("uint8")) if a.dtype != np.uint8 else im.convert("L")   # 16-bit depth
        for box in j.get("map_erase", []): ImageDraw.Draw(im).rectangle(box, fill=0)
        if j.get("map_grow"): im = im.filter(ImageFilter.MaxFilter(int(j["map_grow"]) // 2 * 2 + 1))
        b = io.BytesIO(); im.save(b, "PNG"); return self._add(b.getvalue(), ".png")


def size(j, default):
    w, h = map(int, j.get("size", default).split("x"))
    if w % 32 or h % 32 or max(w, h) > MAX_SIDE: sys.exit(f"{j['id']}: size must be multiples of 32, at most {MAX_SIDE} on a side")
    return w, h


def control(add, j, up, model, vae, strength, end):
    add |= {"c_patch": node("ModelPatchLoader", name=CONTROL), "c_map": node("LoadImage", image=up.map(j)),
            "c": node("MiniMaxH3FunControlNetApply", model=model, model_patch=["c_patch", 0], vae=vae, control_video=["c_map", 0],
                      strength=j.get("strength", strength), start_percent=0.0, end_percent=j.get("end", end))}


def build(j, up):
    t, add = j["type"], {}
    if not re.fullmatch(r"[A-Za-z0-9_-]+", j["id"]): sys.exit(f"id {j['id']!r}: letters, digits, _ and - only")
    out = dict(id=j["id"], timeout=j.get("timeout", 7200), add=add, set={}, drop=[], dropin=[], meta=dict(job=j)); s = out["set"]
    if j.get("folder"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", j["folder"]): sys.exit(f"{j['id']}: folder {j['folder']!r}: letters, digits, _ and - only")
        out["folder"] = j["folder"]
    if t == "krea":
        w, h = map(int, j.get("size", "1376x768").split("x"))
        s |= {"4.text": j["prompt"], "6.width": w, "6.height": h, "7.seed": j.get("seed", 1)}; out["base"] = "krea"
        if j.get("image"):   # paint over a picture: its shapes and places hold, the prompt gives the material
            add |= {"i": node("LoadImage", image=up.image(j["image"], w, h)), "ie": node("VAEEncode", pixels=["i", 0], vae=["3", 0])}
            s |= {"7.latent_image": ["ie", 0], "7.denoise": j.get("denoise", .8)}; out["drop"] = ["6"]; del s["6.width"], s["6.height"]
        if j.get("lora"):
            add["lora"] = node("LoraLoaderModelOnly", model=["1", 0], lora_name=j["lora"], strength_model=j.get("lora_strength", .7)); s["7.model"] = ["lora", 0]
    elif t == "keyframe":
        w, h = size(j, "1344x768"); out |= dict(base="ad", drop=["20", "28", "43"], dropin=["27.first_frame", "27.last_frame"])
        # A one-second H3 clip under the map; its middle frame is the still. The preset must start at sigma 1.0, or
        # the picture keeps a brown cast.
        s |= {"48.strength_model": 0.0, "27.prompt": j["prompt"], "27.width": w, "27.height": h, "27.length": 22,
              "42.preset": "I2V - Safe Surreal (shift 8, 1.0 anchor)", "7.noise_seed": j.get("seed", 1)}
        add |= {"pick": node("ImageFromBatch", image=["50:17", 0], batch_index=12, length=1), "save": node("SaveImage", images=["pick", 0], filename_prefix="x")}
        if j.get("map"): control(add, j, up, ["4", 0], ["50:15", 0], 1.0, 1.0); s["23.model"] = ["c", 0]
    elif t in ("clip", "loop"):
        w, h = size(j, "800x448"); n = len(j["images"]); loop = t == "loop"; out |= dict(base="ar", drop=["353", "354", "355", "356"])
        if len(j["prompts"]) != (n if loop else n - 1): sys.exit(f"{j['id']}: a {t} of {n} images needs {n if loop else n - 1} prompts")
        lora, trigger = MOTION[j.get("motion", "anim2d")]; tail = ", " + j["style"] if j.get("style") else ""
        out["dropin"] = [f"233.image_count.{x}" for i in range(1, 5) for x in (f"prompt_{i}", f"images.image_{i}")]
        s |= {"233.width": w, "233.height": h, "233.length": j.get("length", 124), "233.loop_all": loop, "343:391.loop_all": loop, "233.trigger_word": trigger,
              "233.image_count": str(n), "233.loop_prompt": (j["prompts"][-1] + tail) if loop else "", "343:15.noise_seed": j.get("seed", 1), "390.audio": up.song(j["song"], j.get("song_start", 0)) if j.get("song") else up.silence(),
              "397.lora_name": lora, "397.base_strength": j.get("base", 1.0), "397.peak_strength": j.get("peak", 2.5) if j.get("song") else j.get("base", 1.0), "397.feature": j.get("feature", "hybrid"), "398.max_duration_seconds": 120.0}
        if not j.get("song"): s["398.audio_cfg"] = 1.0
        for i, p in enumerate(j["images"], 1):
            add[f"img{i}"] = node("LoadImage", image=up.image(p, w, h)); s[f"233.image_count.images.image_{i}"] = [f"img{i}", 0]
            if i < n: s[f"233.image_count.prompt_{i}"] = j["prompts"][i - 1] + tail
        if j.get("map"): control(add, j, up, ["371", 0], ["343:11", 0], .7, .7); s["397.model"] = ["c", 0]   # between style anchor and beat LoRA
    elif t == "story":
        # The loop graph without its song: no audio nodes, so H3 samples picture and sound together. Each later window
        # overlaps the one before by 22 frames, so `seconds` (new footage per prompt) becomes a longer window.
        w, h = size(j, "1376x768"); n, loop = len(j["images"]), j.get("loop", False); m = n if loop else n - 1; sec = j["seconds"]
        if n < 2 or len(j["prompts"]) != m or len(sec) != m: sys.exit(f"{j['id']}: {n} images{' in a loop' if loop else ''} need {m} prompts and {m} seconds")
        win = [5 + 17 * round((x * 24 + (0 if i == 0 else 10 if loop and i == m - 1 else 22) - 5) / 17) for i, x in enumerate(sec)]
        out["frames"] = win[0] + sum(x - 22 for x in win[1:]) + 12 * loop   # the closing window grows by 34 and loses 22
        if not 144 <= out["frames"] <= 672: sys.exit(f"{j['id']}: {out['frames'] / 24:.1f} s, must be 6-28 s")
        tail = ", " + j["style"] if j.get("style") else ""
        out |= dict(base="ar", drop=["353", "354", "355", "356", "390", "397", "398", "399", "343:391", "343:392"])
        out["dropin"] = [f"233.image_count.{x}" for i in range(1, 5) for x in (f"prompt_{i}", f"images.image_{i}")] + ["343:217.song_audio", "343:217.audio_vae"]
        s |= {"233.width": w, "233.height": h, "233.length": win[0], "233.loop_all": loop, "233.trigger_word": "", "233.image_count": str(n), "233.custom_lengths": True,
              "233.custom_lengths_json": json.dumps({("loop" if loop and i == m - 1 else str(i + 1)): x for i, x in enumerate(win)}),
              "233.loop_prompt": j["prompts"][-1] + tail if loop else "", "233.shared_audio_prompt": j["sound"], "343:15.noise_seed": j.get("seed", 1),
              "343:217.context_frames": 22, "343:220.model": ["371", 0], "343:31.strength_model": j.get("motion_lora", 0.0)}
        if j.get("motion"): s["343:31.lora_name"], s["233.trigger_word"] = MOTION[j["motion"]]
        for i, p in enumerate(j["images"], 1):
            add[f"img{i}"] = node("LoadImage", image=up.image(p, w, h)); s[f"233.image_count.images.image_{i}"] = [f"img{i}", 0]
            if i < n: s[f"233.image_count.prompt_{i}"] = j["prompts"][i - 1] + tail
        if j.get("map"): control(add, j, up, ["371", 0], ["343:11", 0], .4, .7); s["343:220.model"] = ["c", 0]
    elif t in ("seedvr2", "relayvsr"):
        out["base"] = "empty"; ks = dict(steps=1, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
        add |= {"lv": node("LoadVideo", file=up.raw(j["video"])), "gv": node("GetVideoComponents", video=["lv", 0])}
        if t == "seedvr2":
            w, h = size(j, "1920x1088")
            add |= {"rs": node("ImageScale", image=["gv", 0], upscale_method="bicubic", width=w, height=h, crop="disabled"), "pp": node("SeedVR2Preprocess", resized_images=["rs", 0]),
                    "v": node("VAELoader", vae_name="seedvr2_ema_vae_fp16.safetensors"), "u": node("UNETLoader", unet_name="seedvr2_3b_int8_convrot.safetensors", weight_dtype="default"),
                    "en": node("VAEEncode", pixels=["pp", 0], vae=["v", 0]), "ch": node("SeedVR2TemporalChunk", latent=["en", 0], temporal_overlap=2, chunking_mode="auto"),
                    "co": node("SeedVR2Conditioning", model=["u", 0], vae_conditioning=["ch", 0]), "ks": node("KSampler", model=["u", 0], positive=["co", 0], negative=["co", 1], latent_image=["ch", 0], seed=1, **ks),
                    "mg": node("SeedVR2TemporalMerge", latents=["ks", 0], temporal_overlap=["ch", 1]), "de": node("VAEDecode", samples=["mg", 0], vae=["v", 0]),
                    "img": node("SeedVR2PostProcessing", images=["de", 0], original_resized_images=["rs", 0], color_correction_method="none")}
        else:
            wide = max(map(int, subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(up.path(j["video"]))], text=True).strip().strip(",").split(",")))
            if wide * 2 > MAX_SIDE: sys.exit(f"{j['id']}: relayvsr doubles {wide} px past {MAX_SIDE}; use seedvr2")
            add |= {"u": node("UNETLoader", unet_name="relayvsr_x2_lightx2v_int8_convrot.safetensors", weight_dtype="default"), "co": node("RelayVSRConditioning", model=["u", 0], images=["gv", 0]),
                    "ks": node("KSampler", model=["u", 0], positive=["co", 0], negative=["co", 0], latent_image=["co", 1], seed=1, **ks), "v": node("VAELoader", vae_name="relayvsr_flash_vae_x2_fp32.safetensors"),
                    "img": node("VSRDecode", vae=["v", 0], samples=["ks", 0], images=["gv", 0], detail=1.0)}
        add |= {"cv": node("CreateVideo", images=["img", 0], audio=["gv", 1], fps=24.0, bit_depth="auto", color_space="sRGB", chroma_subsampling="auto", codec="none"),
                "sv": node("SaveVideo", video=["cv", 0], filename_prefix="x", format="mp4", **{"format.codec": "auto", "codec": "h264", "codec.encoding": "auto"})}
    else: sys.exit(f"{j['id']}: unknown type {t}")
    s |= j.get("set", {}); return out


def queue(path):
    p = Path(path).resolve(); up = Uploads(p.parent); jobs = [build(j, up) for j in json.loads(p.read_text())]; ids = [j["id"] for j in jobs]
    if len(set(ids)) < len(ids): sys.exit("two jobs share an id")
    used = set(json.loads(ssh(f"cd {LAB}; touch queue.jsonl results.jsonl; cat queue.jsonl results.jsonl | python3 -c 'import json,sys;print(json.dumps([json.loads(l)[\"id\"] for l in sys.stdin if l.strip()]))'")))
    if clash := sorted(used & set(ids)): sys.exit(f"ids already used on the box: {clash}")
    with tempfile.TemporaryDirectory() as d:
        for n, b in up.files.items(): (Path(d) / n).write_bytes(b)
        if up.files: subprocess.run(["rsync", "-a", "--ignore-existing", d + "/", remote(f"{COMFY}/input/h3_lab/")], check=True)
    subprocess.run(["rsync", "-a", str(HERE / "box") + "/", remote(f"{LAB}/")], check=True)
    new = f"queue.new{time.time_ns()}"   # its own name: several agents queue at once
    ssh(f"cd {LAB} && cat > {new} && cat {new} >> queue.jsonl && rm {new}", input="".join(json.dumps(j) + "\n" for j in jobs))
    start()
    print(f"queued {len(jobs)}: {', '.join(ids)}")


def check(path):
    p = Path(path).resolve(); up = Uploads(p.parent)
    for j in json.loads(p.read_text()):
        b = build(j, up); print(f"ok {j['id']}" + (f"  {b['frames'] / 24:.1f} s  {len(j['images'])} images  {b['set']['233.width']}x{b['set']['233.height']}" if "frames" in b else ""))


def start():
    # Always a new runner: lab.py holds a lock, so an extra one waits for the first, finds nothing left and exits.
    ssh(f"tmux new-session -d -s h3-lab-{int(time.time())} \"cd ~/{LAB} && ~/{COMFY}/.venv/bin/python lab.py queue.jsonl 2>&1 | tee -a lab.log\"")


def state():
    q, r = ssh(f"cd {LAB}; cat queue.jsonl; echo =====; cat results.jsonl").split("=====\n")
    load = lambda x: [json.loads(l) for l in x.splitlines() if l.strip()]
    return load(q), {d["id"]: d for d in load(r)}


def status(prefix=""):
    q, done = state(); ids = [j["id"] for j in q if j["id"].startswith(prefix)]
    for i in ids:
        if i in done: d = done[i]; print(f"{d['status']:8} {i}  {d.get('sec', '')} s  {(d.get('error') or '')[:300]}")
    left = [i for i in ids if i not in done]; print(f"{len(left)} left: {', '.join(left)}"); alive = ssh("tmux ls 2>/dev/null | grep -c ^h3-lab || true").strip() != "0"; print("runner: " + ("on" if alive else "OFF" + (" (h3.py start)" if left else ""))); print(ssh(f"tail -1 {LAB}/lab.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader").strip()[:300])


def on_wall(pairs, show):
    """[(media, out)]: what the audience sees when `media` is sent as light (black = nothing sent)."""
    if len(pairs) > 4:   # a few at a time: a cut-off run keeps what it finished, one bad file stops only its own few
        for i in range(0, len(pairs), 4): on_wall(pairs[i:i + 4], show)
        return
    if not pairs: return
    parts = [out.with_name("part_" + out.name) for _, out in pairs]
    r = subprocess.run(["uv", "run", "python", str(HERE / "on_wall.py"), show, *(str(x) for (m, _), p in zip(pairs, parts) for x in (m, p))],
                       cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True)
    for (media, out), part in zip(pairs, parts):
        if r.returncode and part is next((p for p in reversed(parts) if p.exists()), None): part.unlink()   # cut off mid-write
        if not part.exists(): print(f"NO WALL VIEW for {media.name}"); continue
        if out.suffix == ".mp4":   # the model writes silent video: put the song back
            full = part.with_name("song_" + out.name)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(part), "-i", str(media), "-map", "0:v", "-map", "1:a?", "-c", "copy", str(full)], check=True); part.unlink(); part = full
        part.replace(out); print(out)
    if r.returncode: print(r.stderr.strip()[-500:])


def pull(dest, show, prefix):
    if not (Path(show) / "assets.json").exists(): sys.exit(f"{show} is no show folder (projects/<show>)")
    dest = Path(os.path.expanduser(dest)).resolve(); (dest / "wall").mkdir(parents=True, exist_ok=True); _, done = state(); got, views = 0, []
    gone = set((dest / "deleted.txt").read_text().split()) if (dest / "deleted.txt").exists() else ()
    for i, d in done.items():
        if i in gone or not i.startswith(prefix) or d["status"] != "success": continue
        for f in d.get("files", []):
            out = dest / (i + (".jpg" if f.endswith(".png") else Path(f).suffix))
            if not out.exists():
                with tempfile.TemporaryDirectory() as t:
                    if subprocess.run(["rsync", "-a", "-e", "ssh -o ConnectTimeout=15 -o ServerAliveInterval=15", f"{HOST}:{COMFY}/output/h3_lab/{f}", t + "/"]).returncode: print(f"COPY FAILED: {i}"); continue
                    part = out.with_name("part_" + out.name)
                    if f.endswith(".png"): Image.open(Path(t) / Path(f).name).convert("RGB").save(part, quality=92)
                    else: part.write_bytes((Path(t) / Path(f).name).read_bytes())
                    part.replace(out)
                got += 1; print(out)
            if not (wall := dest / "wall" / out.name).exists(): views.append((out, wall))
    on_wall(views, Path(show).resolve().name); print(f"{got} new")


def cancel(*ids):
    q, done = state(); last = [l.split()[-1] for l in ssh(f"grep ' start ' {LAB}/lab.log || true").splitlines()][-1:]
    gone = [j["id"] for j in q if j["id"] in ids and j["id"] not in done and j["id"] not in last]
    ssh(f"cd {LAB}; python3 -c 'import json,os,sys;L=[l for l in open(\"queue.jsonl\") if l.strip() and json.loads(l)[\"id\"] not in sys.argv[1:]];open(\"queue.tmp\",\"w\").writelines(L);os.replace(\"queue.tmp\",\"queue.jsonl\")' {' '.join(gone)}")
    print("cancelled:", ", ".join(gone) or "none"); [print(f"{i}: running or finished, left alone") for i in ids if i not in gone]


CMD = dict(queue=queue, check=check, status=status, pull=pull, cancel=cancel, start=start)
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CMD: sys.exit(__doc__)
    CMD[sys.argv[1]](*sys.argv[2:])
