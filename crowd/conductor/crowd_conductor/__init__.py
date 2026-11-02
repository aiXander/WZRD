"""Crowd's Conductor: the local daemon between the cloud, the Maker agents and the engine.

Talks to WZRD only over HTTP, WebSocket and MCP. Never imports `wzrd` or `wzrd_mcp`.
Contract: docs/TODO/crowd-live-gigs.md (D3, D4, D5a, D7, D9, D10, D11).
"""
