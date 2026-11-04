"""The Makers' logs as one page an operator can read: `/log`, every idea that has had a Maker, newest start first.

Each job starts folded to who sent it, their prompt and images, and how long it has run; unfolding fetches its
`runs/<idea>.jsonl` (the `claude -p --output-format stream-json` stream) rendered by `body()`. One section per run (a retry appends a second `crowd_run` marker to the same file). Inside it, a timeline: what the
Maker said, each tool call with its arguments, how long it took and what came back, with images shown as images instead
of base64. Stream noise (heartbeats, token counters, allowed rate-limit pings, thinking signatures) is dropped; an event
this page doesn't know is shown folded, base64 cut out. Everything from the stream is escaped: audience text rides in it.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from html import escape
from typing import Any

IMAGE_MEDIA = {"image/png", "image/jpeg", "image/webp", "image/gif"}
BASE64 = re.compile(r"^[A-Za-z0-9+/=\s]*$")
FOLD_CHARS = 1200  # a tool result longer than this starts folded, with a preview
PREVIEW_CHARS = 240
ONE_LINE = 100  # JSON up to this long stays on one line


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def _short_tool(name: str) -> str:
    """`mcp__wzrd__nano_banana` → `nano_banana`."""
    return name.split("__", 2)[-1] if name.startswith("mcp__") else name


def _when(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def _clock(seconds: float) -> str:
    s = max(0, round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def _strip_base64(value: Any) -> Any:
    """`value` with every base64 image payload replaced by its size, for the folded raw view."""
    if isinstance(value, dict):
        if value.get("type") == "base64" and isinstance(value.get("data"), str):
            return {**value, "data": f"<{len(value['data']) * 3 // 4 // 1024} KB base64>"}
        return {k: _strip_base64(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_base64(v) for v in value]
    return value


def _raw(event: Any, label: str) -> str:
    body = json.dumps(_strip_base64(event), indent=2, ensure_ascii=False)
    return f'<details class="raw"><summary>{_e(label)}</summary><pre>{_e(body)}</pre></details>'


def _json(value: Any) -> str:
    """JSON on one line when short, indented when not."""
    flat = json.dumps(value, ensure_ascii=False)
    return flat if len(flat) <= ONE_LINE else json.dumps(value, ensure_ascii=False, indent=2)


def _pretty(text: str) -> str:
    """A tool's text output, pretty-printed when it is JSON."""
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return text
    return _json(parsed) if isinstance(parsed, (dict, list)) else text


def _text_block(text: str, cls: str = "") -> str:
    text = _pretty(text)
    if len(text) <= FOLD_CHARS:
        return f'<pre class="{cls}">{_e(text)}</pre>'
    preview = text[:PREVIEW_CHARS].replace("\n", " ")
    return (f'<details class="fold"><summary><span class="pv">{_e(preview)}…</span>'
            f'<span class="dim"> {len(text):,} chars</span></summary><pre class="{cls}">{_e(text)}</pre></details>')


def _image(block: dict) -> str:
    src = block.get("source") or {}
    media, data = src.get("media_type"), src.get("data")
    if src.get("type") != "base64" or media not in IMAGE_MEDIA or not isinstance(data, str) or not BASE64.match(data):
        return f'<p class="dim">[image: {_e(src.get("type") or "?")} {_e(media or "")}]</p>'
    return f'<img class="shot" src="data:{media};base64,{data}" alt="" loading="lazy">'


def _result_body(block: dict) -> str:
    content = block.get("content")
    if content is None:
        return '<p class="dim">(no output)</p>'
    if isinstance(content, str):
        return _text_block(content, "err" if block.get("is_error") else "")
    parts, shots = [], []
    for inner in content if isinstance(content, list) else [content]:
        kind = inner.get("type") if isinstance(inner, dict) else None
        if kind == "text":
            if shots:
                parts.append(f'<div class="shots">{"".join(shots)}</div>')
                shots = []
            parts.append(_text_block(inner.get("text", ""), "err" if block.get("is_error") else ""))
        elif kind == "image":
            shots.append(_image(inner))
        else:
            parts.append(_raw(inner, f"{kind or 'unknown'} block"))
    if shots:
        parts.append(f'<div class="shots">{"".join(shots)}</div>')
    return "".join(parts) or '<p class="dim">(no output)</p>'


def _args(tool_input: Any) -> str:
    if not isinstance(tool_input, dict) or not tool_input:
        return "" if not tool_input else f'<pre>{_e(json.dumps(tool_input, ensure_ascii=False))}</pre>'
    rows = []
    for key, value in tool_input.items():
        shown = value if isinstance(value, str) else _json(value)
        rows.append(f'<dt>{_e(key)}</dt><dd>{_e(shown)}</dd>')
    return f'<dl class="args">{"".join(rows)}</dl>'


class _Run:
    """One `crowd_run`'s timeline, built event by event."""

    def __init__(self, marker: dict | None):
        self.marker = marker or {}
        self.items: list[str | dict] = []  # html, or a tool call dict filled in when its result arrives
        self.calls: dict[str, dict] = {}
        self.start: datetime | None = None
        self.finished: dict | None = None
        self.cost = 0.0
        self.last_said = ""

    def _at(self, event: dict) -> str:
        when = _when(event.get("timestamp"))
        if when is None:
            return ""
        if self.start is None:
            self.start = when
        return f'<span class="t num">+{_clock((when - self.start).total_seconds())}</span>'

    def add(self, event: dict) -> None:
        kind, sub = event.get("type"), event.get("subtype")
        if kind == "system" and sub == "init":
            self.items.append(self._init(event))
        elif kind == "system" and sub == "thinking_tokens" or kind == "tool_progress":
            return
        elif kind == "rate_limit_event":
            info = event.get("rate_limit_info") or {}
            if info.get("status") != "allowed":
                self.items.append(f'<div class="note warn">Rate limit: {_e(info.get("status"))} '
                                  f'({_e(info.get("rateLimitType"))})</div>')
        elif kind == "assistant":
            self._assistant(event)
        elif kind == "user":
            self._user(event)
        elif kind == "result":
            self.finished = event
            self.cost = event.get("total_cost_usd") or 0.0
            self.items.append(self._result(event))
        else:
            self.items.append(_raw(event, f"{kind}{'/' + sub if sub else ''}"))

    def _init(self, e: dict) -> str:
        servers = " ".join(
            f'<span class="{"ok" if s.get("status") == "connected" else "err"}">{_e(s.get("name"))}'
            f'{"" if s.get("status") == "connected" else " " + _e(s.get("status"))}</span>'
            for s in e.get("mcp_servers") or [])
        tools = e.get("tools") or []
        listed = ", ".join(_short_tool(t) for t in tools)
        return (f'<div class="init"><b>Started</b> <span class="dim">model</span> {_e(e.get("model"))} '
                f'<span class="dim">· servers</span> {servers or "none"} '
                f'<details class="inline"><summary>{len(tools)} tools</summary><p class="dim">{_e(listed)}</p>'
                f'</details></div>')

    def _assistant(self, e: dict) -> None:
        at = self._at(e)
        sub = '<span class="tag">subagent</span>' if e.get("parent_tool_use_id") else ""
        for block in (e.get("message") or {}).get("content") or []:
            kind = block.get("type")
            if kind == "text" and block.get("text", "").strip():
                self.items.append(f'<div class="say">{at}{sub}<p>{_e(block["text"])}</p></div>')
                self.last_said = block["text"].strip()
            elif kind == "thinking":
                ms = e.get("thinking_duration_ms")
                took = f" {ms / 1000:.1f}s" if isinstance(ms, (int, float)) else ""
                text = block.get("thinking", "").strip()
                if text:
                    self.items.append(f'<details class="think">{at}<summary>thinking{took}</summary>'
                                      f'<pre>{_e(text)}</pre></details>')
                else:
                    self.items.append(f'<div class="think dim">{at}thinking{took}</div>')
            elif kind == "tool_use":
                call = {"name": _short_tool(block.get("name", "?")), "input": block.get("input"), "at": at,
                        "when": _when(e.get("timestamp")), "result": None, "sub": sub}
                self.calls[block.get("id", "")] = call
                self.items.append(call)
            elif kind != "text":
                self.items.append(_raw(block, f"assistant {kind}"))

    def _user(self, e: dict) -> None:
        content = (e.get("message") or {}).get("content")
        if isinstance(content, str):
            self.items.append(f'<div class="note">{self._at(e)}<pre>{_e(content)}</pre></div>')
            return
        for block in content or []:
            if block.get("type") == "tool_result" and block.get("tool_use_id") in self.calls:
                call = self.calls[block["tool_use_id"]]
                call["result"] = block
                done = _when(e.get("timestamp"))
                call["took"] = (done - call["when"]).total_seconds() if done and call["when"] else None
            elif block.get("type") == "text":
                self.items.append(f'<div class="note">{self._at(e)}<pre>{_e(block.get("text", ""))}</pre></div>')
            else:
                self.items.append(_raw(block, f"user {block.get('type')}"))

    def _result(self, e: dict) -> str:
        bad = e.get("is_error") or e.get("subtype") != "success"
        facts = [f'{_e(e.get("subtype"))}', f'{_e(e.get("num_turns"))} turns',
                 _clock((e.get("duration_ms") or 0) / 1000), f'${self.cost:.2f} model']
        if e.get("permission_denials"):
            facts.append(f'{len(e["permission_denials"])} permission denials')
        text = e.get("result")
        if isinstance(text, str) and text.strip() == self.last_said:
            text = None  # the Maker's last message, already shown just above
        return (f'<div class="end {"bad" if bad else ""}"><b>{"Ended with an error" if bad else "Finished"}</b> '
                f'<span class="num">{" · ".join(facts)}</span>'
                f'{f"<p>{_e(text)}</p>" if isinstance(text, str) and text.strip() else ""}</div>')

    def _call_html(self, call: dict) -> str:
        res = call["result"]
        if res is None:
            state, body = '<span class="run">running…</span>', ""
        else:
            took = call.get("took")
            state = ('<span class="err">error</span>' if res.get("is_error") else "") + (
                f' <span class="num dim">{_clock(took) if took >= 60 else f"{took:.0f}s"}</span>'
                if took is not None and took >= 1 else "")
            body = f'<div class="out">{_result_body(res)}</div>'
        return (f'<div class="call{" bad" if res and res.get("is_error") else ""}">'
                f'<div class="ch">{call["at"]}{call["sub"]}<b>{_e(call["name"])}</b> {state}</div>'
                f'{_args(call["input"])}{body}</div>')

    def html(self) -> str:
        m = self.marker
        title = f'Run {_e(m.get("run", "?"))}' + (f' · attempt {_e(m["attempt"])}' if m.get("attempt") else "")
        if not m:
            title = "Run"
        body = "".join(i if isinstance(i, str) else self._call_html(i) for i in self.items)
        return f'<section class="runsec"><h2>{title}</h2>{body or "<p class=dim>Nothing yet.</p>"}</section>'


def parse(text: str) -> list[_Run]:
    runs: list[_Run] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if not isinstance(event, dict):
            if not runs:
                runs.append(_Run(None))
            runs[-1].items.append(f'<pre class="dim">{_e(line[:500])}</pre>')
            continue
        if event.get("type") == "crowd_run":
            runs.append(_Run(event))
            continue
        if not runs:
            runs.append(_Run(None))
        runs[-1].add(event)
    return runs


def body(text: str, truncated: bool = False) -> str:
    """One job's unfolded timeline: its runs, newest first."""
    runs = parse(text)
    cut = '<p class="note warn">The log is long: this shows only its end.</p>' if truncated else ""
    return cut + ("".join(r.html() for r in reversed(runs)) if runs else '<p class="dim">No events yet.</p>')


def _job(j: dict) -> str:
    """One folded job. `j`: id, who, title, prompt, state, inputs (media urls), started, ended, usd, runs, live."""
    pics = "".join(f'<img class="thumb" src="{_e(u)}" alt="">' for u in j["inputs"])
    title = f'<span class="title">{_e(j["title"])}</span>' if j.get("title") else ""
    retries = f' · {j["runs"]} runs' if j["runs"] > 1 else ""
    ended = "" if j["ended"] is None else f' data-ended="{j["ended"]}"'
    return (f'<details class="job{" live" if j["live"] else ""}" id="job-{_e(j["id"])}" data-id="{_e(j["id"])}"'
            f' data-started="{j["started"]}"{ended}><summary>'
            f'<div class="who"><b>{_e(j["who"])}</b>{title}</div>'
            f'<div class="meta num"><span class="state s-{_e(j["state"])}">{_e(j["state"])}</span>'
            f'<span class="dur"></span><span class="dim">${j["usd"]:.2f}{retries}</span></div>'
            f'<p class="prompt">{_e(j["prompt"] or "")}</p>'
            f'{f"<div class=pics>{pics}</div>" if pics else ""}</summary>'
            f'<div class="body"><p class="dim">Loading…</p></div>'
            f'<p class="rawl"><a href="/api/log/{_e(j["id"])}" target="_blank" rel="noopener">raw jsonl</a></p>'
            f'</details>')


def job_list(jobs: list[dict]) -> str:
    return "".join(_job(j) for j in jobs) or '<p class="dim">No Maker has run yet.</p>'


def page(jobs: list[dict], now: float) -> str:
    return PAGE.replace("{now}", repr(now)).replace("{jobs}", job_list(jobs))


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Maker logs</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="data:,">
<style>
:root { color-scheme: dark; --sky:#0e1019; --slate:#161a27; --raised:#212537; --line:#313650; --stone:#efe9dc;
  --dim:#a19d93; --faint:#6e6b66; --amber:#ffc247; --red:#f2332b; --ok:#63c9a4;
  --num:"DIN Alternate","Bahnschrift","Roboto","Avenir Next",sans-serif; --text:"Avenir Next","Segoe UI",sans-serif;
  --mono:ui-monospace,"SF Mono",Menlo,monospace; }
* { box-sizing:border-box; }
body { margin:0; background:var(--sky); color:var(--stone); font:15px/1.45 var(--text); }
main { max-width:1100px; margin:0 auto; padding:20px 24px 80px; }
h1 { margin:0 0 4px; font-size:22px; font-weight:600; } h2 { font-size:13px; font-weight:600; color:var(--dim);
  text-transform:uppercase; letter-spacing:.06em; margin:22px 0 10px; }
a { color:var(--amber); } .dim { color:var(--dim); } .num { font-family:var(--num); }
.ok { color:var(--ok); } .err { color:#ff8a84; font-weight:600; } .run { color:var(--amber); }
.job { margin:10px 0; border:1px solid var(--line); border-radius:10px; background:var(--slate); }
.job > summary { list-style:none; cursor:pointer; padding:12px 16px; display:grid;
  grid-template-columns:1fr auto; gap:4px 16px; }
.job > summary::-webkit-details-marker { display:none; }
.job[open] > summary { border-bottom:1px solid var(--line); }
.job.live { border-color:var(--amber); }
.who b { font-size:17px; } .title { color:var(--dim); margin-left:10px; }
.meta { display:flex; gap:12px; align-items:baseline; justify-self:end; }
.state { font-size:12px; text-transform:uppercase; letter-spacing:.05em; color:var(--dim); }
.s-making { color:var(--amber); } .s-failed, .s-expired { color:#ff8a84; } .s-ready { color:var(--ok); }
.live .state::before { content:""; display:inline-block; width:7px; height:7px; border-radius:50%;
  background:var(--amber); margin-right:6px; animation:p 1.4s infinite; }
@keyframes p { 50% { opacity:.3; } }
.dur { font-size:15px; }
.job > summary .prompt { grid-column:1 / -1; margin:2px 0 0; white-space:pre-wrap; }
.pics { grid-column:1 / -1; display:flex; gap:8px; margin-top:6px; }
img.thumb { height:84px; border-radius:4px; background:#000; }
.body { padding:4px 16px 8px; } .rawl { padding:0 16px 12px; margin:0; font-size:12px; }
.job:not([open]) .rawl { display:none; }
.t { color:var(--faint); font-size:12px; margin-right:8px; min-width:3.2em; display:inline-block; }
.tag { font-size:11px; color:var(--sky); background:var(--dim); border-radius:3px; padding:0 5px; margin-right:6px; }
pre { font:12.5px/1.45 var(--mono); white-space:pre-wrap; word-break:break-word; margin:6px 0; color:#d8d3c6; }
.say { margin:14px 0; padding:10px 14px; background:var(--raised); border-radius:8px; }
.say p { margin:4px 0 0; white-space:pre-wrap; font-size:16px; }
.think { margin:6px 0; font-size:13px; }
.init, .note { margin:8px 0; font-size:13px; } .warn { color:var(--amber); }
.call { margin:8px 0; border:1px solid var(--line); border-radius:8px; background:var(--sky); padding:8px 12px; }
.call.bad { border-color:var(--red); }
.ch b { font-family:var(--mono); font-size:13.5px; color:var(--amber); }
.args { display:grid; grid-template-columns:max-content 1fr; gap:2px 12px; margin:6px 0 0; font-size:13px; }
.args dt { color:var(--dim); font-family:var(--mono); font-size:12px; padding-top:1px; }
.args dd { margin:0; white-space:pre-wrap; word-break:break-word; }
.out { border-top:1px dashed var(--line); margin-top:8px; padding-top:4px; }
.shots { display:flex; flex-wrap:wrap; gap:8px; margin:6px 0; }
img.shot { max-height:200px; max-width:100%; border-radius:4px; cursor:zoom-in; background:#000; }
img.shot.big { max-height:none; width:100%; cursor:zoom-out; }
.body details summary { cursor:pointer; color:var(--dim); } details.inline { display:inline; }
details.inline[open] { display:block; } .pv { font:12.5px var(--mono); color:#d8d3c6; }
.raw summary { font-size:12px; color:var(--faint); }
.end { margin:16px 0; padding:10px 14px; border-radius:8px; border:1px solid var(--ok); }
.end.bad { border-color:var(--red); } .end p { margin:6px 0 0; white-space:pre-wrap; }
</style></head>
<body data-now="{now}">
<main><h1>Maker logs</h1><p class="dim">Newest first. Click a job for its full log; running ones refresh every 5 s.</p>
<div id="jobs">{jobs}</div></main>
<script>
// Durations tick from the server's clock: `now` at load, plus time since.
let serverNow = +document.body.dataset.now, loadedAt = Date.now();
const clock = s => { s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60;
  return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(s % 60).padStart(2, "0"); };
function tick() {
  const now = serverNow + (Date.now() - loadedAt) / 1000;
  document.querySelectorAll(".job").forEach(j => {
    const ended = j.dataset.ended;
    j.querySelector(".dur").textContent = ended ? "took " + clock(ended - j.dataset.started)
      : (j.classList.contains("live") ? "running " : "stopped after ") + clock(now - j.dataset.started);
  });
}
// A job's body is fetched when it opens, and again every poll while it runs.
async function loadBody(job) {
  const r = await fetch("/log/" + encodeURIComponent(job.dataset.id), {cache: "no-store"});
  const box = job.querySelector(".body"), html = r.ok ? await r.text() : "<p class=err>Couldn't load the log.</p>";
  if (box.dataset.len === String(html.length)) return;
  const open = [...box.querySelectorAll("details")].map(d => d.open);
  box.innerHTML = html; box.dataset.len = html.length;
  box.querySelectorAll("details").forEach((d, i) => { if (open[i]) d.open = true; });
}
document.addEventListener("toggle", e => {
  if (e.target.classList?.contains("job") && e.target.open && !e.target.querySelector(".body").dataset.len)
    loadBody(e.target);
}, true);
document.addEventListener("click", e => { if (e.target.matches("img.shot")) e.target.classList.toggle("big"); });
// The list: new jobs appear on top, summaries update in place, open bodies stay as they are.
async function poll() {
  const r = await fetch("/log?part=list", {cache: "no-store"}); if (!r.ok) return;
  serverNow = +r.headers.get("X-Now"); loadedAt = Date.now();
  const fresh = new DOMParser().parseFromString("<div>" + await r.text() + "</div>", "text/html").body.firstChild;
  const list = document.getElementById("jobs"), old = new Map([...list.querySelectorAll(".job")].map(j => [j.id, j]));
  const order = [...fresh.querySelectorAll(".job")].map(n => {
    const j = old.get(n.id); if (!j) return n;
    j.className = n.className; j.dataset.started = n.dataset.started;
    if (n.dataset.ended) j.dataset.ended = n.dataset.ended; else delete j.dataset.ended;
    j.querySelector("summary").replaceWith(n.querySelector("summary"));
    if (j.open && j.classList.contains("live")) loadBody(j);
    return j;
  });
  if (order.length) list.replaceChildren(...order);
  tick();
}
// The Console's Open log lands on `/log#<idea>`: that job opens.
function openHash() {
  const job = document.getElementById("job-" + decodeURIComponent(location.hash.slice(1)));
  if (job) { job.open = true; job.scrollIntoView(); }
}
addEventListener("hashchange", openHash); openHash();
tick(); setInterval(tick, 1000); setInterval(poll, 5000);
</script></body></html>
"""
