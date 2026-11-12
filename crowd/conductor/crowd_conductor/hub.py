"""HTTP client for the WZRD hub's `/api/*` (shapes: wzrd_mcp/hub.py, wzrd_mcp/jobs.py). Used by the Ledger,
the Dispatcher's lookups and the health check. `HubDown` is every way the hub can fail to answer."""

from __future__ import annotations

from typing import Any

import httpx


class HubDown(Exception):
    pass


# Local lane states in which the desktop job server answers (wzrd_mcp/tf_queue.py, LocalLane). Anything else
# (service_down, unconfigured, unreachable, unknown, ...) would leave a job held in `waiting_backend`.
TF_LOCAL_UP = {"ready", "idle", "busy", "starting", "waiting_gpu"}


class HubClient:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        self.http = httpx.AsyncClient(base_url=self.url, timeout=5.0)

    async def _get(self, path: str, params: dict | None = None, timeout: float | None = None) -> dict:
        try:
            r = await self.http.get(path, params=params, timeout=timeout or 5.0)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise HubDown(f"{path}: {exc}") from exc

    async def hello(self) -> dict:
        return await self._get("/api/hello")

    async def project(self, name: str | None = None) -> dict:
        """No name: the show open in the app. Holds `project` + `project_dir`."""
        return await self._get("/api/project", {"project": name} if name else None)

    async def spend(self) -> dict:
        return await self._get("/api/spend")

    async def jobs(self, version: int | None = None, wait: float = 0.0, since: float | None = None,
                   limit: int = 200) -> dict:
        """The long poll: returns when the job set changed, or after `wait` seconds (the hub caps it at 30)."""
        params: dict[str, Any] = {"limit": limit}
        if version is not None:
            params |= {"version": version, "wait": wait}
        if since is not None:
            params["since"] = since
        return await self._get("/api/jobs", params, timeout=wait + 5.0)

    async def cancel(self, job: str) -> dict:
        try:
            r = await self.http.post("/api/jobs/cancel", json={"job": job})
            return r.json() if r.content else {}
        except (httpx.HTTPError, ValueError) as exc:  # ValueError: a body that isn't JSON (a 500 page)
            raise HubDown(f"cancel: {exc}") from exc

    async def check_frames(self, media: str) -> dict:
        """The hub's `check_frames` tool, through `/api/tool`. Decodes the clip, so it gets the tool's own time limit."""
        try:
            r = await self.http.post("/api/tool", json={"tool": "check_frames", "args": {"media": media}}, timeout=130.0)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise HubDown(f"check_frames: {exc}") from exc

    async def rectify_drawing(self, photo: str, dest: str, show: str | None) -> dict:
        """The hub's `rectify_drawing` tool: a photo of a drawing sheet squared onto the show's canvas.

        A photo that isn't a sheet comes back as `{"error": ...}` (the hub's 400), not an exception."""
        try:
            r = await self.http.post("/api/tool", json={"tool": "rectify_drawing", "args": {"photo": photo, "dest": dest},
                                                        "project": show}, timeout=70.0)
            if r.status_code == 400:
                return {"error": str(r.json().get("error") or "refused")}
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise HubDown(f"rectify_drawing: {exc}") from exc

    async def local_textureflow_up(self) -> bool:
        """Is the home GPU answering? (`texture_flow` is left out of a Maker's tools when it isn't.)"""
        block = (await self._get("/api/tf/backends", timeout=10.0)).get("local") or {}
        return block.get("state") in TF_LOCAL_UP
