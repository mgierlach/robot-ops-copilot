# robot-ops-copilot

An MCP server over a robot fleet's operations data plus a **local** LLM agent (Qwen3-8B 4-bit on MLX) that answers
ops questions, triages failed episodes from sensor traces and drafts curation tickets for human approval.
Built on the results of the rest of this portfolio (see `DECISIONS.md` for how the deployment log is framed).

```
uv run python scripts/build_store.py                 # data/ops.db from portfolio results
uv run python -m opscopilot.server [--http]          # MCP server (stdio, or 127.0.0.1:8808/mcp)
uv run python -m opscopilot.agent "Which version crushes the fewest egg cartons?"
uv run python -m opscopilot.cli tickets | approve <id> | reject <id>     # humans only
uv run python scripts/run_evals.py --out results     # QA + triage evals
uv run pytest
```

## Tools
`list_versions`, `kpi`, `query_episodes`, `telemetry` (serving latency study), `trace_summary` (sensor-only, no
outcome label), `rule_triage`, `similar_failures` (kNN over trace features, leave-one-out), `flag_episode`,
`propose_ticket` (always `pending`), `list_tickets`. There is no approve/reject tool by design (tested).

## Results (Qwen3-8B-4bit, local, thinking off)
| eval | result |
|---|---|
| Ops QA, 31 questions with programmatic gold | pass@1 **87.1%**, pass^3 **77.4%** |
| — single-lookup questions | 27/27 |
| — multi-number questions (differences, rate × count) | 0/4 |
| Triage, 71 held-out teleop episodes: rules | 73.2% |
| Triage: kNN majority vote | **87.3%** |
| Triage: agent with all trace tools | 73.2% (always deferred to `rule_triage`) |
| Triage: agent without rule tool, no evidence gate | 42.3% (fabricated "12.5 N" evidence, no tool calls) |
| Triage: agent without rule tool, evidence gate | 64.8% |

What this says: the local model is a reliable *reader* of tools and an unreliable *calculator and aggregator*.
Next steps are tools (counts in `kpi`, a `compare` tool) and keeping classification deterministic, with the LLM
explaining and drafting. Details in `DECISIONS.md`.
