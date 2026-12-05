# Decisions: robot-ops-copilot (A8)

## Data: a framed deployment log over real results
- No real fleet exists, so the store is built from this portfolio's genuine evaluation outputs. The timeline is
  framing: v1 = vision-only planner (600 traced episodes), v2 = scripted force loop (300), v3 = SAC proprio-only
  (900, 3 seeds), v4 = SAC + touch (900). Days are synthetic; outcomes, categories and traces are real sim results.
- Teleop = `tacsim-fragile-noisy`: 450 demos from three "operators" (expert_noise 0 / 0.002 / 0.004 rad joint
  noise, plus tactile sensor noise). A first version used 0.01 rad and was useless: 0/30 successes when
  isolated (the noise alone causes it; tactile noise alone barely matters, 21/30 vs 23/30 clean). Regenerated.

## Triage sees sensors only
- `trace_summary`, `rule_triage` and `similar_failures` read pad forces, phases and frame counts. The outcome of the
  episode being triaged is never in their output (test: `test_trace_features_have_no_label`); kNN excludes the
  episode itself (leave-one-out).
- Rule iterations on v1 traces (accuracy vs recorded outcome): 17.2% → 90.8% → 92.0% → 96.8%.
  1. "Reached home" as success failed: v1 episodes end at `release` in the logs.
  2. Drop = force < 20% of running peak during lift/carry/lower: `lower` legitimately unloads the pads.
  3. Reference = peak *holding* force, not the closing impact spike.
  4. Contact chatter on light items (crisps) makes single-frame dips common in successes: a drop now needs the
     force to collapse **and never recover** above 50% for the rest of lift/carry. 52 → 11 false drops.
  Remaining errors: 4 drops called crushed (the item fell late in carry and the run ended while the jaw was still
  squeezing), 11 successes called dropped.

## MCP
- Python MCP SDK 2.3: `FastMCP` was renamed `MCPServer` and `Tool.inputSchema` is `input_schema`. Ported.
- Tools are plain functions in `tools.py` (unit-tested); `server.py` is a thin wrapper. stdio by default,
  `--http` serves streamable HTTP on 127.0.0.1 only.
- **Human approval gate**: agents can `flag_episode` and `propose_ticket` (status `pending`); there is no
  approve/reject/delete tool. A human runs `python -m opscopilot.cli approve <id>`. A test asserts the server
  exposes no such tool.

## Local agent
- Qwen3-8B 4-bit via mlx-lm, thinking disabled, JSON-action protocol (one object per turn: tool call or answer),
  talking to the server through a real MCP stdio client session. No native tool-calling needed, so any local
  instruct model works.
- Two prompt fixes from the first try: the model filled every optional filter (e.g. `operator="op-A"` on a
  deployment question → empty results). Tool lines now mark optional args with `?` and say "omit unless asked";
  empty results return an explicit "NO ROWS MATCHED ... remove filters" message.
- Known failure mode (smoke test): arithmetic. It read v1 16.2% and v4 11.7% crush correctly and answered "-7.1 pp"
  instead of -4.5. Candidate fix (not done, to keep the eval honest): a `compare` tool that returns differences.

## Evals
- Ops QA: 31 templated questions (rates, argmax entities, signed deltas, counts, serving telemetry, operators).
  Gold answers are computed from the same tool functions, so gold = what a perfect reader of the tools says.
  Grading: numbers within ±0.15 pp (or exact counts; ±0.05 s; ±1 ms); entities must be named alone.
  pass@1 = greedy; pass^3 = all 3 samples at T=0.7 correct (reliability, not best-of).
- Triage: teleop episodes (not the v1 traces the rules were tuned on), stratified by outcome; compare rules vs kNN
  majority vote (k=5) vs the agent restricted to the three trace tools.

## Results (2026-12-05, Qwen3-8B-4bit, thinking off)
- **Ops QA: pass@1 87.1% (27/31), pass^3 77.4% (24/31)** (3 samples at T=0.7, all must be correct).
- All 4 greedy misses are multi-number questions (difference or rate × count); single-lookup questions are 27/27:
  - signed deltas: "v1→v4 crush" answered −7.1 pp (gold −4.5; both rates read correctly, subtraction wrong);
    "v2→v3 drop" answered +8.9 (gold +5.7; it misread v2's drop rate 2.3% as 0.0%).
  - counts that need rate × episodes: "v4 egg-carton crushes" answered 285 (that is the episode count, not the
    crushes); "v2 not grasped" answered 30.
- So the next fix is a tool, not a bigger model: return counts alongside rates in `kpi` and add a `compare`
  tool for differences. Deliberately not done before this eval, so the number reflects the first design.
- **Triage on held-out teleop episodes (n=71, stratified; only 8 drops, 8 not-grasped and 1 timeout exist):**
  rules 73.2%, kNN (k=5, leave-one-out) 87.3%, agent with all three trace tools 73.2%.
  - The agent's number is not a coincidence: in all 71 cases it called only `rule_triage` and repeated its label.
    A tool labelled "baseline; may be wrong" was still treated as the answer: the agent adds nothing over its tool.
  - The rules overfit the v1 traces they were tuned on: 7/8 not-grasped teleop episodes are called "success",
    because the scripted operator still runs through the release phase without the item. Not patched (it would
    be tuning on the test set); the fix would be "success needs load on the pads during carry".
  - kNN wins because it learns from recorded outcomes of similar traces; its weak spot is drops (3/8).
- **Ablation without `rule_triage`: the agent fabricated evidence.** Given only `trace_summary` and
  `similar_failures`, it called no tool and answered "crushed … peak force of 12.5 N" for all 71 episodes (42.3% =
  the crushed share). The system prompt's "get every number from a tool" was not enough.
  Fix in the harness, not the prompt: an **evidence gate** (`min_tool_calls=1`) refuses an answer given before any
  tool call. Re-run → `results/triage_norule_gated.csv`.
  - Gated re-run: the agent now calls `trace_summary` (71/71) and `similar_failures` (61/71) and quotes real numbers,
    accuracy **64.8%**. It is worse than a majority vote over the very kNN results it read (87.3%): it labels
    "crushed" whenever any evidence hints at it (14/16 drops and not-grasped → crushed/success; 8 successes → crushed).
  - Takeaway for the design: with an 8B local model, let deterministic tools do the classification (kNN/rules) and
    use the LLM for retrieval, explanation and drafting tickets; gate answers on evidence; measure the agent
    against its own tools, not just against nothing.

## Tool design iterations, same model, same 31 questions (2026-12-05)
| tools | pass@1 | pass^3 | notes |
|---|---|---|---|
| v1: `kpi` returns all 5 rates per group | 87.1% | 77.4% | 4 misses: differences and rate×count |
| v2: + all 5 counts per row, + `compare` | 80.6%* | 77.4% | fixed the arithmetic, **broke 4 argmax questions** |
| v3: `kpi(metric=...)` → one rate + count, sorted; `compare` | **96.8%** | **93.5%** | 1 greedy miss |
\* re-graded: the grader now accepts direction words ("decreased by 4.5 pp" = −4.5). v1 is unchanged by the
re-grade (87.1%); v2 was 77.4% before it. pass^3 is from the original grading (sampled answers not stored).
- v2's regression was not truncation (the MCP response was 1,165 chars). With 11 numbers per row the model misread
  rows (v3's 8.0% drop, the highest, called "lowest") and once filtered to fruit for an overall question.
- v3's remaining miss: "lowest drop rate" with output sorted highest-first; it took the wrong end of the list.
- **Takeaway: for a local 8B model, output shape is part of the tool's interface.** Narrow, sorted answers to the
  question asked beat complete tables; compute (differences, counts) belongs in tools.
