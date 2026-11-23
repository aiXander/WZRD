# Open-sourcing WZRD — what another VJ needs to clone, install and build on it

> **Status: agent proposal, not agreed with Xander** (survey of 2026-11-22, asked "what would it take to open source
> this and distribute it to other VJs"). Not decided whether to open-source at all. The paid-night / licensed-operator
> path is a different plan: [commercial-readiness.md](commercial-readiness.md).

## Survey findings (state on 2026-11-22)

- **Personal residue (cleaned 2026-11-23).** Code, `.env.example`, `hubMock.ts` and the 3090 samples file no longer
  carry the Vertex project id, Tailscale IP or ssh alias (`GOOGLE_CLOUD_PROJECT` is now required for the Vertex path).
  `gitleaks` over all history and the uncommitted diff: no leaks. **Still personal, Xander to decide:** `CLAUDE.md`
  (vault paths, gig names, his bio), `docs/` (local repo paths such as `~/Documents/GitHub/...`, the crowd add-on's
  Vercel/Neon project names), `Makefile` (`GIG`, the crowd URL), `wzrd-app/src-tauri/src/rig.rs` (ledctl's
  checkout path on the Pi, `~/audio_LED/Animated_LED`). The WZRD repo and `textureflow-lab` are private; `Realtime_PyAudio_FFT` (audio server) is public.
- **Engine is portable in fact, not only by rule:** `render-core` `cargo check --release` passes for
  `x86_64-unknown-linux-gnu` and `x86_64-pc-windows-msvc`. Never built, linked or run there.
- **App shell (`wzrd-app/src-tauri`) unverified off macOS.** Cross-check from a Mac fails only on GTK / SQLite C build
  scripts, not on WZRD code. It has `cfg(not(target_os = "macos"))` branches (the preview falls back to the
  borderless child window); none was ever compiled.
- **Mac-only features:** frame interpolation (`wzrd/interpolate.py`, VideoToolbox via a Swift helper, macOS 15.4+;
  `available()` hides it elsewhere). Depth (`wzrd/depth.py`) has MLX (Apple Silicon) and torch (Linux + NVIDIA,
  needs Triton) backends: nothing on Intel Macs, Windows or AMD.
- **HAP/DXV encoding** needs an ffmpeg built with `hap` (Homebrew `ffmpeg-full` on a Mac; most full Linux/Windows
  builds include it). `wzrd/clips.py`'s hint only names the Homebrew fix.
- **TextureFlow can't be shared as-is:** `tools.py` / `tf_spec.py` call `modal.Cls.from_name` /
  `Function.from_name` in Modal env `wzrd`, which needs the caller's Modal token to belong to Xander's workspace.
- **Agents work through any MCP client** (hub at `127.0.0.1:8787/mcp`); `crowd/` additionally needs the `claude` CLI.

## Proposed work, in order

1. **OS1 — Make a Mac clone work cold.** README rewritten for a newcomer 2026-11-23 (prerequisites, clone, keys,
   audio server, show setup, screenshots in `assets/screenshots/`). Left: a fresh-account install test following `README.md` only; one
   `scripts/doctor` (uv, Rust via rustup, Node + pnpm, ffmpeg with `hap`, Xcode CLT, keys present → which tools are
   live); per-OS ffmpeg hint in `clips.py`; the still-personal files above. (Licence, gitleaks: done.)
   The free toolkit + engine + app must run with zero API keys, paid tools refusing with a clear message.
2. **OS2 — TextureFlow for others.** Two routes, can coexist; both built in `textureflow-lab`, never here
   (CLAUDE.md blast radius).
   - **Bring your own Modal:** make `textureflow-lab` public; a VJ deploys to their own Modal account
     (`WZRD_MODAL_ENV`/`TEXTUREFLOW_APP` already point the client elsewhere).
   - **Hosted credits gateway** (Xander asked 2026-11-22): a public `@modal.asgi_app` in front of the existing
     `TextureFlow` class. Modal's `requires_proxy_auth` tokens are workspace-wide, so the gateway does its own auth:
     hashed per-user API keys, a credit ledger (reserve at submit from `tf_eta`'s estimate, settle on real GPU
     seconds, refund on failure), per-key rate + concurrency limits, top-ups via a payment webhook (a merchant of
     record such as Paddle / Lemon Squeezy handles EU VAT). Speak `textureflow_local.py`'s frozen wire contract v1
     (`/v1/render`, `/v1/jobs/{id}`…) so the WZRD client is a new `TEXTUREFLOW_BACKEND=hosted` + key on the existing
     code path. Plan: [textureflow-hosted-api.md](textureflow-hosted-api.md).
3. **OS3 — CI**: GitHub Actions on macOS + Ubuntu (+ Windows) running `cargo build` for both crates, `test.py --all`
   and `pnpm build`. This is what keeps rule 1 (portability) true once others contribute.
4. **OS4 — Linux app**: first real build on Ubuntu + NVIDIA, fix what breaks; output window to a second display.
5. **OS5 — Cross-platform interpolation + depth**: a RIFE backend behind `interpolate.available()` (planned in its
   docstring); depth on CPU/other GPUs (torch MoGe without Triton, or a smaller ONNX depth model).
6. **OS6 — Windows**: only after OS4; same steps.
7. **Release builds**: signed + notarised macOS `.dmg` (Apple Developer account, money → ask Xander); until then,
   build-from-source only.

## Open decisions (Xander)

| Decision | Proposal until he says otherwise |
|---|---|
| Open-source at all, and when | His call; OS1 + OS3 are worth doing either way |
| Licence | **Decided 2026-11-22: FSL-1.1-ALv2** (`LICENSE.md`; SPDX id in `pyproject.toml`, both `Cargo.toml`s, `wzrd-app/package.json`). Source-available: no competing commercial products, paid gigs fine, each version becomes Apache 2.0 after 2 years. Not PolyForm Noncommercial: it would bar VJs from paid gigs. Before accepting outside contributions: a CLA, so Xander can still relicense |
| TextureFlow for others | Hosted credits gateway as the default for VJs; public `textureflow-lab` optional for tinkerers |
| Share the effects library + skills | Yes: they are the most reusable part for other VJs |
