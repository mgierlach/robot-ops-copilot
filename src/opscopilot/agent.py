"""Local ops agent: an MLX LLM (default Qwen3-8B 4-bit) that uses the robot-ops MCP server's tools.

Protocol (works with any local instruct model, no native tool-calling needed): every turn the model replies with
ONE JSON object, either {"tool": "<name>", "args": {...}} or {"answer": "<final answer>"}. Tool results are fed back
as the next user message. The agent talks to the server through a real MCP client session over stdio.

usage: python -m opscopilot.agent "Which version has the lowest crush rate on egg cartons?"
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass, field

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = "mlx-community/Qwen3-8B-4bit"
SYSTEM = """You are an operations analyst for a fleet of tactile pick-and-place robots handling fragile items
(egg_carton, crisps_bag, fruit). Policy versions v1..v4 were deployed in sequence; teleoperation demos come from
operators op-A, op-B, op-C. Outcomes: success, crushed, dropped, timeout, not_grasped.

You can call these tools:
{tools}

Reply with exactly ONE JSON object and nothing else:
  {{"tool": "<tool name>", "args": {{...}}}}    to call a tool, or
  {{"answer": "<final answer>"}}                when you are done.
Arguments marked ? are optional: OMIT them unless the question is about that specific value.
Rules: get every number from a tool, never guess; if the data is not available, say so instead of answering. Rates are fractions in tool output; in answers give percentages
with one decimal (e.g. 12.3%). Keep final answers short and specific; name versions/categories/operators exactly."""


@dataclass
class Trace:
    question: str
    steps: list = field(default_factory=list)
    answer: str | None = None
    seconds: float = 0.0


def _first_json(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += text[i] == "{"
            depth -= text[i] == "}"
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


def _describe(t) -> str:
    """One line per tool: name, required args, optional args (omit unless the question needs them), description."""
    sch = t.input_schema or {}
    props, req = sch.get("properties", {}), set(sch.get("required", []))
    args = [f"{k}" for k in props if k in req] + [f"{k}?" for k in props if k not in req]
    desc = " ".join((t.description or "").split())
    return f"- {t.name}({', '.join(args)}): {desc}"


class LocalLLM:
    def __init__(self, model: str = MODEL):
        from mlx_lm import load
        self.model, self.tok = load(model)

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 400) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                              enable_thinking=False)
        return generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens,
                        sampler=make_sampler(temp=temperature))


async def run_agent(question: str, llm: LocalLLM, session: ClientSession, temperature: float = 0.0,
                    max_steps: int = 8, obs_chars: int = 2500, allowed: set[str] | None = None,
                    min_tool_calls: int = 1) -> Trace:
    """min_tool_calls: evidence gate. An answer given before any tool call is refused and the model is told to
    call a tool (a local 8B model otherwise invents plausible numbers; see DECISIONS)."""
    tools = [t for t in (await session.list_tools()).tools if allowed is None or t.name in allowed]
    tool_txt = "\n".join(_describe(t) for t in tools)
    names = {t.name for t in tools}
    msgs = [{"role": "system", "content": SYSTEM.format(tools=tool_txt)}, {"role": "user", "content": question}]
    tr, t0 = Trace(question), time.time()
    for _ in range(max_steps):
        out = llm.chat(msgs, temperature=temperature)
        msgs.append({"role": "assistant", "content": out})
        act = _first_json(out)
        if act is None:
            msgs.append({"role": "user", "content": "Reply with exactly one JSON object as instructed."})
            tr.steps.append({"error": "no json", "raw": out[:200]})
            continue
        if "answer" in act:
            if sum("tool" in st for st in tr.steps) < min_tool_calls:
                tr.steps.append({"gate": "answer refused: no tool called yet"})
                msgs.append({"role": "user", "content": "Refused: you have not called any tool, so that answer has "
                             "no evidence. Call a tool first."})
                continue
            tr.answer = str(act["answer"])
            break
        name, args = act.get("tool"), act.get("args") or {}
        if name not in names:
            obs = f"Unknown tool {name!r}. Available: {sorted(names)}"
        else:
            try:
                res = await session.call_tool(name, args)
                obs = "\n".join(c.text for c in res.content if hasattr(c, "text")).strip()
                if obs in ("", "[]", "{}"):
                    obs = "NO ROWS MATCHED these arguments. Remove filters you were not asked about and retry."
            except Exception as e:  # noqa: BLE001 - tool errors are shown to the model, like an API error
                obs = f"Tool error: {e}"
        tr.steps.append({"tool": name, "args": args, "obs_chars": len(obs)})
        msgs.append({"role": "user", "content": f"Tool result ({name}):\n{obs[:obs_chars]}"})
    tr.seconds = time.time() - t0
    return tr


def server_params() -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=["-m", "opscopilot.server"])


async def ask(questions: list[str], temperature: float = 0.0, model: str = MODEL) -> list[Trace]:
    llm = LocalLLM(model)
    async with stdio_client(server_params()) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        return [await run_agent(q, llm, s, temperature) for q in questions]


if __name__ == "__main__":
    for t in asyncio.run(ask([" ".join(sys.argv[1:])])):
        for st in t.steps:
            print("  ->", json.dumps(st)[:200])
        print(f"ANSWER ({t.seconds:.0f}s):", t.answer)
