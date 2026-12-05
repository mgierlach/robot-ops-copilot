"""MCP server over the ops store (stdio by default; `--http` for a local streamable-HTTP endpoint).

usage: python -m opscopilot.server            # stdio (for MCP clients / the local agent)
       python -m opscopilot.server --http     # http://127.0.0.1:8808/mcp
Ticket approval is deliberately NOT a tool: agents can only draft tickets; a human approves via the CLI.
"""
from __future__ import annotations

import os
import sys

from mcp.server.mcpserver import MCPServer  # MCP Python SDK 2.x (FastMCP was renamed)

from . import tools as T

store = T.Store(os.environ.get("OPS_DB", T.DB))
mcp = MCPServer("robot-ops", instructions="Operations data for a fleet of tactile pick-and-place robots: KPIs per "
                "policy version, episode traces, failure triage, serving telemetry, curation flags and tickets.")


@mcp.tool()
def list_versions() -> list[dict]:
    """Deployed policy versions with controller description, deployment day and episode counts."""
    return T.list_versions(store)


@mcp.tool()
def kpi(version: str | None = None, category: str | None = None, operator: str | None = None,
        group_by: str | None = None, metric: str | None = None) -> list[dict]:
    """Outcome rates and episode counts. Optional filters: version (v1..v4), category (egg_carton, crisps_bag, fruit),
    operator (op-A, op-B, op-C). group_by: version | category | operator | day. metric (success | crushed | dropped |
    timeout | not_grasped): return only that outcome's rate and count, sorted highest first — use it for 'which is
    highest/lowest' and 'how many' questions."""
    return T.kpi(store, version, category, operator, group_by, metric)


@mcp.tool()
def compare(metric: str, a: str, b: str, category: str | None = None) -> dict:
    """Change in an outcome rate (success, crushed, dropped, timeout, not_grasped) from version a to version b, in
    percentage points (b - a), with both rates. Use this for any 'how much did X change' question."""
    return T.compare(store, metric, a, b, category)


@mcp.tool()
def query_episodes(version: str | None = None, category: str | None = None, outcome: str | None = None,
                   operator: str | None = None, traced_only: bool = False, limit: int = 20) -> list[dict]:
    """List episodes matching filters (ids, day, category, outcome, peak grip force)."""
    return T.query_episodes(store, version, category, outcome, operator, traced_only, limit)


@mcp.tool()
def trace_summary(episode_id: str) -> dict:
    """Sensor-only summary of an episode's pad-force trace: phases reached, grasp, peak force and phase, grip-loss
    event, force at the end, per-phase force stats. Contains no outcome label."""
    return T.trace_features(store, episode_id)


@mcp.tool()
def rule_triage(episode_id: str) -> dict:
    """Transparent rule-based failure classification from the trace (baseline; may be wrong)."""
    return T.rule_triage(T.trace_features(store, episode_id))


@mcp.tool()
def similar_failures(episode_id: str, k: int = 5) -> list[dict]:
    """The k most similar other traced episodes (by trace features) with their recorded outcomes."""
    return T.similar_failures(store, episode_id, k)


@mcp.tool()
def telemetry(mode: str | None = None, latency_ms: float | None = None) -> list[dict]:
    """Serving telemetry from the latency study: per (mode sync|async, injected latency ms) success rate, episode
    duration, fraction of ticks holding, action age p50/p99."""
    return T.telemetry(store, mode, latency_ms)


@mcp.tool()
def flag_episode(episode_id: str, reason: str) -> dict:
    """Flag an episode for curation review (does not delete anything)."""
    return T.flag_episode(store, episode_id, reason)


@mcp.tool()
def propose_ticket(title: str, body: str, episode_ids: list[str] | None = None) -> dict:
    """Draft a curation / retraining ticket. It stays pending until a human approves it."""
    return T.propose_ticket(store, title, body, episode_ids)


@mcp.tool()
def list_tickets(status: str | None = None) -> list[dict]:
    """List tickets, optionally by status (pending | approved | rejected)."""
    return T.list_tickets(store, status)


if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.run(transport="streamable-http", host="127.0.0.1", port=8808)
    else:
        mcp.run(transport="stdio")
