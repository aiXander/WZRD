#!/usr/bin/env node
// Real requests against a deployment: every guard on the web's write routes (D11), and the "no cursor"
// rule. Creates its own throwaway gig and purges it afterwards.
//
//   node scripts/check-guards.mjs [--url <deployment>]   (default: CROWD_WEB_URL, else PRODUCTION_URL)

import { randomBytes } from "node:crypto";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { put } from "@vercel/blob/client";
import { ulid } from "ulid";
import { PRODUCTION_URL } from "./deployment.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const envFile = join(here, "..", ".env.local");
if (existsSync(envFile)) process.loadEnvFile(envFile);

const urlFlag = process.argv.indexOf("--url");
const BASE = urlFlag > 0 ? process.argv[urlFlag + 1] : (process.env.CROWD_WEB_URL ?? PRODUCTION_URL);
const TOKEN = process.env.CROWD_CONDUCTOR_TOKEN;
const GIG = `check-${randomBytes(8).toString("hex")}`;
const COOLDOWN_S = 8;
const MAX_WAITING = 2;

let failures = 0;
function check(name, ok, detail = "") {
  console.log(`${ok ? "pass" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
  if (!ok) failures += 1;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** A phone: fetch that keeps its device cookie. Each has its own name, since a name belongs to the first phone using it. */
let phones = 0;
function phone() {
  let cookie = "";
  const nickname = `Checker ${++phones}`;
  const request = async (path, init = {}) => {
    const res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(cookie ? { Cookie: cookie } : {}), ...init.headers },
    });
    const set = res.headers.get("set-cookie");
    if (set) cookie = set.split(";")[0];
    return res;
  };
  return Object.assign(request, { nickname });
}

const conductor = (path, body, token = TOKEN) =>
  fetch(`${BASE}/api/conductor/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: JSON.stringify(body),
  });
const sync = async (body) => (await conductor("sync", { gig: GIG, ...body })).json();
const send = (p, prompt, extra = {}) =>
  p(`/api/g/${GIG}/ideas`, { method: "POST", body: JSON.stringify({ prompt, nickname: p.nickname, ...extra }) });

const tokenRequest = (p, pathname) =>
  p(`/api/g/${GIG}/upload`, {
    method: "POST",
    body: JSON.stringify({
      type: "blob.generate-client-token",
      payload: { pathname, callbackUrl: `${BASE}/noop`, multipart: false, clientPayload: null },
    }),
  });

// --- conductor routes refuse without the bearer token
for (const route of ["sync", "gig", "asset", "purge"]) {
  const none = await conductor(route, { gig: GIG }, "");
  const wrong = await conductor(route, { gig: GIG }, "not-the-token");
  check(`/${route} without token refused`, none.status === 401 && wrong.status === 401, `${none.status}, ${wrong.status}`);
}

await conductor("gig", {
  gig: GIG,
  public: { title: "Guard check", cooldown_s: COOLDOWN_S, max_waiting: MAX_WAITING, max_images: 4, prompt_max: 100 },
});

// --- the surface kit's push carries no `public` (Conductor start-up), and must not reset anything
const surface = await conductor("gig", { gig: GIG, regions: [{ id: "clock", label: "Clock", group: "centre" }], map_url: "https://example.com/map.png" });
const afterSurface = await (await fetch(`${BASE}/api/g/${GIG}/state?surface=1`)).json();
check(
  "a push of only regions + map works and keeps public",
  surface.status === 200 && afterSurface.regions.length === 1 && afterSurface.gig.title === "Guard check" && afterSurface.gig.state === "before",
);
check("a surface push for an unknown gig is a 404", (await conductor("gig", { gig: `${GIG}-x`, regions: [] })).status === 404);

// --- gig not open
const a = phone();
const early = await send(a, "too early");
check("idea refused before the gig opens", early.status === 409);
check("the ideas route creates the device cookie, signed and httpOnly", /crowd_device=.+\..+;.*HttpOnly/i.test(early.headers.get("set-cookie") ?? ""));
check("upload token refused before the gig opens", (await tokenRequest(a, `g/${GIG}/ideas/x.webp`)).status === 409);
await sync({ gig_state: "open" });

// --- no cursor: an idea is re-delivered until a state comes back
const first = await send(a, "first idea");
const firstBody = await first.json();
check("idea accepted", first.status === 201, firstBody.id);
const id = firstBody.id;
const delivered1 = await sync({});
const delivered2 = await sync({});
const device = delivered1.new_ideas.find((i) => i.id === id)?.device;
check("sync delivers the idea", !!device);
check("a lost response re-delivers it", delivered2.new_ideas.some((i) => i.id === id));
const acked = await sync({ updates: [{ id, state: "waiting" }] });
check("a returned state stops the delivery", !acked.new_ideas.some((i) => i.id === id));

// --- cooldown
const cool = await send(a, "too soon");
check("cooldown refuses a second idea", cool.status === 429 && (await cool.json()).code === "cooldown");
check("cooldown refuses an upload token", (await tokenRequest(a, `g/${GIG}/ideas/x.webp`)).status === 429);

// --- images
const b = phone();
const foreign = await send(b, "bad image", { images: ["https://example.com/g/x/a.jpg"] });
check("image URL outside the store refused", foreign.status === 400 && (await foreign.json()).code === "bad_image");
const otherGig = await send(b, "bad image", {
  images: [`https://${process.env.BLOB_READ_WRITE_TOKEN.split("_")[3].toLowerCase()}.public.blob.vercel-storage.com/g/other-gig/a.jpg`],
});
check("image URL under another gig refused", otherGig.status === 400 && (await otherGig.json()).code === "bad_image");
const long = await send(b, "x".repeat(101));
check("prompt over the limit refused", long.status === 400 && (await long.json()).code === "too_long");
check("empty idea refused", (await send(b, "   ")).status === 400);

// --- upload type: the token carries the limits and the store enforces them. Tokens are bound to one pathname.
const tryPut = async (name, contentType, body) => {
  const pathname = `g/${GIG}/ideas/${name}`;
  const { clientToken } = await (await tokenRequest(b, pathname)).json();
  if (!clientToken) return "no token";
  try {
    await put(pathname, body, { access: "public", token: clientToken, contentType });
    return "uploaded";
  } catch (err) {
    return `refused: ${err.message.slice(0, 90)}`;
  }
};
const gif = await tryPut("check.gif", "image/gif", Buffer.from("GIF89a"));
check("upload with a disallowed type refused by the store", /content type/i.test(gif), gif);
const html = await tryPut("check.html", "text/html", Buffer.from("<script>"));
check("upload of text/html refused by the store", /content type/i.test(html), html);
const big = await tryPut("big.png", "image/png", Buffer.alloc(10 * 1024 * 1024 + 1));
check("upload over 10 MB refused by the store", big.startsWith("refused"), big);
const ok = await tryPut("check.png", "image/png", Buffer.from("not really a png, only the type is checked"));
check("upload with an allowed type works", ok === "uploaded", ok);
const outside = await tokenRequest(b, `g/some-other-gig/x.webp`);
check("upload token refused outside this gig's folder", outside.status === 400);

// --- withdraw
const idea2 = (await (await send(b, "for withdrawing")).json()).id;
const c = phone();
await send(c, "c gets a cookie");
check("withdraw refused from another device", (await c(`/api/g/${GIG}/ideas/${idea2}`, { method: "DELETE" })).status === 403);
check("withdraw refused with no cookie", (await phone()(`/api/g/${GIG}/ideas/${idea2}`, { method: "DELETE" })).status === 403);
const wReply = await sync({});
check("an unwithdrawn idea isn't reported as withdrawn", !wReply.withdrawn.includes(idea2));
check("own withdraw works", (await b(`/api/g/${GIG}/ideas/${idea2}`, { method: "DELETE" })).status === 200);
const afterW = await sync({});
check("sync reports the withdrawal", afterW.withdrawn.includes(idea2));
check("a withdrawn idea is no longer offered as new", !afterW.new_ideas.some((i) => i.id === idea2));
const afterAck = await sync({ updates: [{ id: idea2, state: "withdrawn" }] });
check("withdrawn stops once acknowledged", !afterAck.withdrawn.includes(idea2));
const reset = await send(b, "withdrawing reset my cooldown");
check("withdrawing resets the cooldown", reset.status === 201);
const idea3 = (await reset.json()).id;
await sync({ updates: [{ id: idea3, state: "on_wall" }] });
const late = await b(`/api/g/${GIG}/ideas/${idea3}`, { method: "DELETE" });
check("withdraw refused once on_wall", late.status === 409 && (await late.json()).code === "too_late");
// The race a phone can't see: withdrawn while `ready`, as the Conductor put it on the wall. Its state answers.
const f = phone();
const idea4 = (await (await send(f, "withdrawn as it goes on the wall")).json()).id;
await sync({ updates: [{ id: idea4, state: "ready" }] });
check("withdraw works while ready", (await f(`/api/g/${GIG}/ideas/${idea4}`, { method: "DELETE" })).status === 200);
const raced = await sync({ updates: [{ id: idea4, state: "on_wall" }] });
check("a too-late withdrawal stops once the Conductor answers with its state", !raced.withdrawn.includes(idea4));

// --- max_waiting
const d = phone();
const d1 = await send(d, "one");
await sleep((COOLDOWN_S + 1) * 1000);
const d2 = await send(d, "two");
await sleep((COOLDOWN_S + 1) * 1000);
const d3 = await send(d, "three");
check("max_waiting refuses the third", d1.status === 201 && d2.status === 201 && d3.status === 429 && (await d3.json()).code === "max_waiting");

// --- ban
const e = phone();
const eBody = await (await send(e, "about to be banned")).json();
const eDevice = (await sync({})).new_ideas.find((i) => i.id === eBody.id)?.device;
await sync({ banned: [eDevice] });
await sleep((COOLDOWN_S + 1) * 1000);
const banned = await send(e, "still here");
check("banned device refused", banned.status === 403 && (await banned.json()).code === "banned");
check("banned device refused an upload token", (await tokenRequest(e, `g/${GIG}/ideas/x.webp`)).status === 403);

// --- closed
await sync({ gig_state: "closed" });
check("idea refused once closed", (await send(phone(), "too late")).status === 409);

// --- the read routes stay cacheable and never carry the device
const state = await fetch(`${BASE}/api/g/${GIG}/state`);
const stateText = await state.text();
check("state has no Set-Cookie", !state.headers.get("set-cookie"));
check("state never exposes a device id", !stateText.includes(device) && !stateText.includes(eDevice));
const detail = await fetch(`${BASE}/api/g/${GIG}/ideas/${id}`);
check("idea route has no Set-Cookie, no device id", !detail.headers.get("set-cookie") && !(await detail.text()).includes(device));

// --- a collect gig: no limit per phone, but a photo and a yes are required, and nothing is listed
await conductor("gig", { gig: GIG, public: { title: "Collect check", mode: "collect", cooldown_s: 60, max_waiting: 1 }, state: "open" });
const parent = phone();
const photoUrl = `https://${process.env.BLOB_READ_WRITE_TOKEN.split("_")[3].toLowerCase()}.public.blob.vercel-storage.com/g/${GIG}/ideas/x.jpg`;
const drawing = (extra) => send(parent, "", { nickname: "Emma", images: [photoUrl], consent: true, ...extra });
check("collect: refused without consent", (await (await drawing({ consent: false })).json()).code === "no_consent");
check("collect: refused without a photo", (await drawing({ images: [] })).status === 400);
const sameId = ulid();
const sends = [await drawing({}), await drawing({}), await drawing({ id: sameId }), await drawing({ id: sameId })];
check("collect: one phone sends several without waiting", sends.every((r) => r.status === 201), sends.map((r) => r.status).join(", "));
check("collect: a repeated send is one drawing", (await sync({})).new_ideas.filter((i) => i.id === sameId).length === 1);
const listed = await (await fetch(`${BASE}/api/g/${GIG}/state?collect=1`)).json();
check("collect: names and drawings aren't listed", listed.ideas.length === 0 && !JSON.stringify(listed).includes("Emma"));

const purge = await (await conductor("purge", { gig: GIG })).json();
check("purge removes the gig and its blobs", purge.gig_removed === true && purge.blobs >= 1, `${purge.blobs} blobs`);
check("purged gig is gone", (await fetch(`${BASE}/api/g/${GIG}/state?gone=1`)).status === 404);

console.log(failures ? `\n${failures} failed` : "\nall passed");
process.exit(failures ? 1 : 0);
