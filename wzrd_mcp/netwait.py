"""Keep a render alive through a network outage instead of failing its job.

`through_outages(op, host=…)` re-runs *op* when it dies of a connection problem:
it waits until *host* answers again (the job shows "waiting for internet"), then
goes again. Two uses, told apart by `free`:

- **Free to repeat** (polling a remote job on FAL, Modal or the desktop, fetching
  a finished result, uploading an input): the work still exists remotely, so a
  long budget, and failures only count while the network looks fine.
- **Sending a render** (Google has no job id: `generate_content` is one
  request/response, so a dropped reply is unrecoverable and the only move is to
  send it again): a failure after the request went out may already be billed,
  so those are capped. A connect failure with the network down was never sent
  and doesn't count.

Failures with the network up are capped either way: that's a real error (a
remote render can raise OSError too), not an outage.
"""

from __future__ import annotations

import asyncio
import functools
import time
from typing import Awaitable, Callable, Optional, TypeVar

from fastmcp.exceptions import ToolError

from . import jobs
from ._log import log_progress

T = TypeVar("T")

SEND_BUDGET_S = 900.0  # a render not sent yet waits this long, then fails with a clear error
POLL_BUDGET_S = 3600.0  # a remote job keeps its result for longer than any outage we'd sit out
MAX_RESENDS = 3  # re-sends after a request that may have been billed
MAX_FREE_RETRIES = 10  # consecutive failures with the network up: about 3.5 min of backoff
PROBE_EVERY_S = 5.0
PROBE_TIMEOUT_S = 10.0
MAX_BACKOFF_S = 30.0

@functools.cache
def _kinds() -> dict:
    """The error classes, imported on the first failure: aiohttp, grpclib and modal cost
    ~0.1 s at hub start, and most hub runs never see a network error."""
    import aiohttp
    import httpx
    from grpclib import GRPCError, Status
    from grpclib.exceptions import ProtocolError, StreamTerminatedError
    from modal import exception as modal_exc

    return {
        # Never reached the server: free to retry.
        "never_sent": (aiohttp.ClientConnectorError, httpx.ConnectError, httpx.ConnectTimeout),
        "network": (
            aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, httpx.TransportError,
            ConnectionError, TimeoutError, OSError,  # asyncio.TimeoutError is TimeoutError; gaierror is OSError
            StreamTerminatedError, ProtocolError, modal_exc.ConnectionError,
        ),
        "grpc": GRPCError,  # modal's ServiceError & co. subclass this
        "grpc_network": {Status.UNAVAILABLE, Status.DEADLINE_EXCEEDED, Status.UNKNOWN, Status.INTERNAL},
        "not_network": (FileNotFoundError, PermissionError, IsADirectoryError, modal_exc.FunctionTimeoutError,
                        modal_exc.OutputExpiredError),
        "timeout": modal_exc.TimeoutError,
    }


_probes: dict[str, asyncio.Task] = {}


def is_network_error(exc: BaseException) -> bool:
    k = _kinds()
    if isinstance(exc, k["not_network"]):
        return False
    if isinstance(exc, k["grpc"]):
        return exc.status in k["grpc_network"]
    if isinstance(exc, k["timeout"]):
        return True
    return isinstance(exc, k["network"])


async def _connect(host: str, port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), PROBE_TIMEOUT_S)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    return True


async def is_up(host: str, port: int = 443) -> bool:
    """Can we open a TCP connection to *host*? One probe at a time per host: a stalled DNS lookup
    holds an executor thread, and eight waiting renders must not fill that pool with lookups."""
    key = f"{host}:{port}"
    probe = _probes.get(key)
    if probe is None or probe.done():
        probe = _probes[key] = asyncio.create_task(_connect(host, port))
    return await asyncio.shield(probe)


async def through_outages(
    op: Callable[[], Awaitable[T]], *, host: str, port: int = 443, tool: str,
    free: bool = False, budget_s: Optional[float] = None,
) -> T:
    """`await op()`, re-running it across connection failures (module doc). Any other error passes
    straight through; once the caps are hit, a ToolError names the last network error."""
    max_failures = MAX_FREE_RETRIES if free else MAX_RESENDS
    budget_s = budget_s or (POLL_BUDGET_S if free else SEND_BUDGET_S)
    failures, waited = 0, 0.0
    while True:
        try:
            return await op()
        except Exception as exc:  # noqa: BLE001 — filtered on the next line
            if not is_network_error(exc):
                raise
            err = exc
        up = await is_up(host, port)
        if up or not (free or isinstance(err, _kinds()["never_sent"])):
            failures += 1
            if failures > max_failures:
                raise ToolError(
                    f"{host} failed {failures} times in a row (last: {type(err).__name__}{f': {err}' if str(err) else ''}). "
                    "Already retried: it is probably slow or down, so wait a few minutes before calling again."
                ) from err
        if up:  # the network is fine and the call still failed: back off, it may be the server
            log_progress(tool, f"{type(err).__name__} talking to {host}; retry {failures}/{max_failures}")
            await asyncio.sleep(min(2.0 ** failures, MAX_BACKOFF_S))
            continue
        waited += await _wait_until_up(host, port, tool, budget_s - waited, err)


async def _wait_until_up(host: str, port: int, tool: str, budget_s: float, err: Exception) -> float:
    t0 = time.monotonic()
    log_progress(tool, f"lost the connection to {host} ({type(err).__name__}); waiting for it to come back")
    jobs.net_wait_begin()
    try:
        while not await is_up(host, port):
            if time.monotonic() - t0 > budget_s:
                raise ToolError(f"no connection to {host} for {max(1, round(budget_s / 60))} min — gave up. Last error: {err}")
            await asyncio.sleep(PROBE_EVERY_S)
    finally:
        jobs.net_wait_end()
    elapsed = time.monotonic() - t0
    log_progress(tool, f"connection to {host} is back after {elapsed:.0f} s; retrying")
    return elapsed
