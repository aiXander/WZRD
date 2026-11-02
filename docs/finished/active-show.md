# Active show: agents only ever see the show open in the app

> **Landed.** No tool on `/mcp` takes `project=`; the show is `selection.project` (else `WZRD_PROJECT`), pinned at
> call start and named in replies; with none open, project tools refuse. The app keeps explicit shows (a top-level
> `project` on `/api/render` + `/api/tool`, the arg on app-only tools). `subtract_background_video` gained `dest=`,
> keeping the show's `video/` as its default.

Nothing is open here. This husk stays only because [crowd-live-gigs.md](crowd-live-gigs.md) links to it: move it to
`docs/finished/` when that plan stops doing so.

Done — see [mcp-server.md](../reference/mcp-server.md) "Which project a call uses".
