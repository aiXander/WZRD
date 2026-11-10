"""Crowd's Conductor: the local daemon between the cloud, the Maker agents and the engine.

Talks to WZRD only over HTTP, WebSocket and MCP. Never imports `wzrd` or `wzrd_mcp`.
Contract: docs/reference/crowd.md (its table decodes the D-numbers the comments cite).
"""
