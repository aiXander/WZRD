#!/usr/bin/env node
// Plays the Conductor's side of the sync contract (docs/TODO/crowd-live-gigs.md D11), so the page can be
// driven with no real daemon. Reads CROWD_CONDUCTOR_TOKEN from .env.local.
//
//   node scripts/fake-conductor.mjs push  --gig <slug> [--state open] [--title "..."] [--cooldown 30] [--max-waiting 5] [--starts-in-min 60]
//   node scripts/fake-conductor.mjs run   --gig <slug> [--step 8] [--turn 40]    loop: every idea goes waiting → making → ready → on_wall → played
//   node scripts/fake-conductor.mjs state --gig <slug> <before|open|paused|closed>
//   node scripts/fake-conductor.mjs peek  --gig <slug>                           one sync, acknowledges nothing, prints new_ideas + withdrawn
//   node scripts/fake-conductor.mjs set   --gig <slug> <idea id> <state>         one update for one idea
//   node scripts/fake-conductor.mjs ban   --gig <slug> <device> ...              replaces the banned list
//   node scripts/fake-conductor.mjs purge --gig <slug>
//
// --url overrides the deployment (default https://wzrd-crowd.vercel.app, or CROWD_WEB_URL).

import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const here = dirname(fileURLToPath(import.meta.url));
const envFile = join(here, "..", ".env.local");
if (existsSync(envFile)) process.loadEnvFile(envFile);

const [command, ...rest] = process.argv.slice(2);
const flags = {};
const positional = [];
for (let i = 0; i < rest.length; i++) {
  if (rest[i].startsWith("--")) flags[rest[i].slice(2)] = rest[++i];
  else positional.push(rest[i]);
}

const BASE = flags.url ?? process.env.CROWD_WEB_URL ?? "https://wzrd-crowd.vercel.app";
const TOKEN = process.env.CROWD_CONDUCTOR_TOKEN;
const GIG = flags.gig;
if (!command || !GIG || !TOKEN) {
  console.error("usage: fake-conductor <push|run|state|peek|set|ban|purge> --gig <slug>; needs CROWD_CONDUCTOR_TOKEN");
  process.exit(2);
}

async function call(path, body) {
  const res = await fetch(`${BASE}/api/conductor/${path}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const json = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(`${path} → ${res.status} ${JSON.stringify(json)}`);
  return json;
}

const sync = (body) => call("sync", { gig: GIG, ...body });

async function uploadAsset(name, svg) {
  const png = await sharp(Buffer.from(svg)).png().toBuffer();
  const form = new FormData();
  form.set("gig", GIG);
  form.set("file", new File([png], name, { type: "image/png" }));
  const res = await fetch(`${BASE}/api/conductor/asset`, {
    method: "POST",
    headers: { Authorization: `Bearer ${TOKEN}` },
    body: form,
  });
  if (!res.ok) throw new Error(`asset → ${res.status} ${await res.text()}`);
  return (await res.json()).url;
}

// A made-up facade, standing in for the real surface kit's regions_map.png.
const REGIONS = [
  { id: "roof_l", label: "Left roof", group: "roof", box: [60, 40, 260, 90] },
  { id: "roof_r", label: "Right roof", group: "roof", box: [680, 40, 260, 90] },
  { id: "clock", label: "Clock", group: "centre", box: [430, 30, 140, 140] },
  { id: "dormer_1", label: "First dormer", group: "dormers", box: [120, 150, 70, 80] },
  { id: "dormer_2", label: "Second dormer", group: "dormers", box: [810, 150, 70, 80] },
  { id: "wall_l", label: "Left wall", group: "walls", box: [60, 250, 300, 190] },
  { id: "wall_r", label: "Right wall", group: "walls", box: [640, 250, 300, 190] },
  { id: "door", label: "Door", group: "centre", box: [440, 300, 120, 140] },
];

function mapSvg() {
  const shapes = REGIONS.map(({ label, box: [x, y, w, h] }) => {
    return `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="rgba(255,229,138,0.08)" stroke="#ffe58a" stroke-width="3"/>
      <text x="${x + w / 2}" y="${y + h / 2 + 7}" fill="#fff" font-family="Helvetica" font-size="22" text-anchor="middle">${label}</text>`;
  }).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="470">
    <rect width="1000" height="470" fill="#141831"/>
    <path d="M40 470V230L200 30H800L960 230V470Z" fill="#2e3254"/>${shapes}</svg>`;
}

function stillSvg(title, hue) {
  const safe = title.replace(/[<&>]/g, "");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="470">
    <defs><radialGradient id="g" cx="${30 + (hue % 40)}%" cy="45%" r="60%">
      <stop offset="0" stop-color="hsl(${hue},95%,70%)"/><stop offset="1" stop-color="#05061a"/></radialGradient></defs>
    <rect width="1000" height="470" fill="url(#g)"/>
    <text x="50" y="430" fill="#fff" font-family="Georgia" font-size="34">${safe}</text></svg>`;
}

const iso = (ms) => new Date(ms).toISOString();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function run() {
  const stepS = Number(flags.step ?? 8);
  const turnS = Number(flags.turn ?? 40);
  const NOTES = ["sketching the composition", "painting the keyframes", "animating the keyframes", "checking it against the building"];

  const items = new Map(); // id → the idea + its progress
  let updates = [];
  let now = null; // { id, ends_at, replay }
  const say = (id, state, extra = {}) => updates.push({ id, state, ...extra });

  async function advance(t) {
    for (const it of items.values()) {
      if (it.state === "waiting" && t >= it.nextAt) {
        it.state = "making";
        it.noteIndex = 0;
        it.note = NOTES[0];
        it.nextAt = t + stepS * 1000;
        say(it.id, "making", { note: it.note });
      } else if (it.state === "making" && t >= it.nextAt) {
        it.noteIndex += 1;
        if (it.noteIndex < NOTES.length) {
          it.note = NOTES[it.noteIndex];
          it.nextAt = t + stepS * 1000;
          say(it.id, "making", { note: it.note });
        } else {
          it.title = (it.prompt || "Your photo").split(/\s+/).slice(0, 4).join(" ");
          it.note = "I made the wall answer you: one slow move, then darkness.";
          const hue = Math.floor(Math.random() * 360);
          it.stills = [await uploadAsset(`${it.id}-1.png`, stillSvg(it.title, hue)), await uploadAsset(`${it.id}-2.png`, stillSvg(it.title, (hue + 40) % 360))];
          it.state = "ready";
          say(it.id, "ready", { note: it.note, title: it.title, stills: it.stills });
        }
      }
    }
    const ready = [...items.values()].filter((i) => i.state === "ready");
    if ((!now || t >= now.endsAt) && ready.length > 0) {
      if (now && !now.replay) {
        const old = items.get(now.id);
        if (old) {
          old.state = "played";
          say(old.id, "played");
        }
      }
      const it = ready[0];
      it.state = "on_wall";
      now = { id: it.id, endsAt: t + turnS * 1000, replay: false };
      say(it.id, "on_wall");
    } else if (now && t >= now.endsAt) {
      // Running dry: replay what exists. A replay leaves the idea `played` (D5a).
      if (!now.replay) {
        const old = items.get(now.id);
        old.state = "played";
        say(old.id, "played");
      }
      const candidates = [...items.values()].filter((i) => i.state === "played");
      if (candidates.length) {
        const it = candidates[Math.floor(Math.random() * candidates.length)];
        now = { id: it.id, endsAt: t + turnS * 1000, replay: true };
      } else now = null;
    }
  }

  function snapshot(t) {
    const ordered = [...items.values()].filter((i) => ["waiting", "making", "ready"].includes(i.state));
    const nowItem = now && items.get(now.id);
    const firstTurnAt = now ? now.endsAt : t;
    const tickets = {};
    ordered.forEach((it, index) => {
      const startsAt = firstTurnAt + index * turnS * 1000;
      tickets[it.id] = {
        state: it.state,
        place: index + 1,
        eta_at: iso(startsAt),
        starts_at: it.state === "ready" ? iso(startsAt) : null,
        note: it.note ?? null,
        stills: it.stills ?? [],
      };
    });
    for (const it of items.values()) {
      if (!tickets[it.id] && it.state !== "withdrawn") {
        tickets[it.id] = { state: it.state, place: null, eta_at: null, starts_at: null, note: it.note ?? null, stills: it.stills ?? [] };
      }
    }
    const next = ordered
      .filter((i) => i.state === "ready")
      .map((i) => ({ id: i.id, title: i.title, nickname: i.nickname, starts_at: tickets[i.id].starts_at }));
    return {
      wall: {
        now: nowItem
          ? { id: nowItem.id, title: nowItem.title, nickname: nowItem.nickname, replay: now.replay, ends_at: iso(now.endsAt) }
          : null,
        next,
      },
      tickets,
    };
  }

  console.log(`fake conductor on ${BASE}, gig ${GIG}: step ${stepS} s, turn ${turnS} s`);
  for (;;) {
    const t = Date.now();
    try {
      await advance(t);
      const sending = updates;
      updates = [];
      let reply;
      try {
        reply = await sync({ updates: sending, snapshot: snapshot(t) });
      } catch (err) {
        updates = [...sending, ...updates]; // Lost: send them again next time.
        throw err;
      }
      for (const idea of reply.new_ideas) {
        if (items.has(idea.id)) continue;
        console.log(`  new idea ${idea.id} from ${idea.nickname}: ${idea.prompt.slice(0, 60)} (${idea.images.length} images)`);
        items.set(idea.id, { ...idea, state: "waiting", note: "Got it. Reading your idea.", nextAt: Date.now() + stepS * 1000 });
        say(idea.id, "waiting", { note: "Got it. Reading your idea." });
      }
      for (const id of reply.withdrawn) {
        console.log(`  withdrawn ${id}`);
        const it = items.get(id);
        if (it) it.state = "withdrawn";
        if (now?.id === id) now = null;
        say(id, "withdrawn");
      }
      for (const u of sending) console.log(`  ${u.id} → ${u.state}${u.note ? ` (${u.note})` : ""}`);
    } catch (err) {
      console.error(`  sync failed: ${err.message}`);
    }
    await sleep(2000);
  }
}

switch (command) {
  case "push": {
    const startsIn = Number(flags["starts-in-min"] ?? 60);
    // /asset needs no gig row: only its blob path names the gig.
    const map_url = await uploadAsset("regions_map.png", mapSvg());
    const result = await call("gig", {
      gig: GIG,
      public: {
        title: flags.title ?? "Paint the Chateau",
        starts_at: iso(Date.now() + startsIn * 60_000),
        ends_at: iso(Date.now() + (startsIn + 240) * 60_000),
        cooldown_s: Number(flags.cooldown ?? 30),
        max_waiting: Number(flags["max-waiting"] ?? 5),
        max_images: 4,
        prompt_max: 5000,
      },
      regions: REGIONS.map(({ id, label, group }) => ({ id, label, group })),
      map_url,
      ...(flags.state ? { state: flags.state } : {}),
    });
    console.log(result);
    break;
  }
  case "run":
    await run();
    break;
  case "state":
    console.log((await sync({ gig_state: positional[0] })).gig);
    break;
  case "peek":
    console.log(JSON.stringify(await sync({}), null, 2));
    break;
  case "set":
    console.log((await sync({ updates: [{ id: positional[0], state: positional[1] }] })).gig);
    break;
  case "ban":
    console.log((await sync({ banned: positional })).gig);
    break;
  case "purge":
    console.log(await call("purge", { gig: GIG }));
    break;
  default:
    console.error(`unknown command ${command}`);
    process.exit(2);
}
