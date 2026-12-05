"""A8 evals: ops QA (pass@1 greedy, pass^k sampled) and failure triage (rule / kNN / LLM agent).

usage: python scripts/run_evals.py --out results [--k 3] [--triage_n 120]
"""
import argparse
import asyncio
import collections
import json
from pathlib import Path

import pandas as pd
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from opscopilot.agent import LocalLLM, run_agent, server_params
from opscopilot.evals import grade, questions, triage_items
from opscopilot.tools import Store, rule_triage, similar_failures, trace_features

LABELS = ["success", "crushed", "dropped", "timeout", "not_grasped"]
TRIAGE_TOOLS = {"trace_summary", "rule_triage", "similar_failures"}     # no access to recorded outcomes


def first_label(text: str | None) -> str:
    if not text:
        return "none"
    t = text.lower().replace("not grasped", "not_grasped").replace("crush", "crushed").replace("crusheded", "crushed")
    hits = [(t.find(lab), lab) for lab in LABELS if lab in t]
    return min(hits)[1] if hits else "none"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--triage_n", type=int, default=120)
    ap.add_argument("--skip_qa", action="store_true")
    ap.add_argument("--skip_triage", action="store_true")
    ap.add_argument("--no_rule_tool", action="store_true", help="ablation: agent gets only raw trace + kNN tools")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    s = Store()
    llm = LocalLLM()
    async with stdio_client(server_params()) as (r, w), ClientSession(r, w) as sess:
        await sess.initialize()
        if not a.skip_qa:
            rows = []
            for q in questions(s):
                runs = [await run_agent(q.text, llm, sess, temperature=0.0)]
                runs += [await run_agent(q.text, llm, sess, temperature=0.7) for _ in range(a.k)]
                ok = [grade(q, t.answer) for t in runs]
                rows.append(dict(qid=q.qid, question=q.text, gold=q.gold, greedy_answer=runs[0].answer,
                                 pass1=ok[0], passk=all(ok[1:]), sampled_correct=sum(ok[1:]),
                                 tool_calls=len(runs[0].steps), seconds=runs[0].seconds))
                print(json.dumps({k: rows[-1][k] for k in ("qid", "pass1", "passk", "greedy_answer")})[:300], flush=True)
            qa = pd.DataFrame(rows); qa.to_csv(out / f"qa{a.tag}.csv", index=False)
            print(f"QA: pass@1 {qa.pass1.mean():.3f}  pass^{a.k} {qa.passk.mean():.3f}  n={len(qa)}", flush=True)

        if a.skip_triage:
            return
        items = triage_items(s)
        fails = [i for i in items if i["outcome"] != "success"]
        succ = [i for i in items if i["outcome"] == "success"]
        fdf = pd.DataFrame(fails)        # stratified: up to triage_n/4 per failure type, plus triage_n/5 successes
        sample = [r for o in sorted(fdf.outcome.unique())
                  for r in fdf[fdf.outcome == o].sample(min((fdf.outcome == o).sum(), a.triage_n // 4),
                                                        random_state=0).to_dict("records")]
        sample += pd.DataFrame(succ).sample(min(len(succ), a.triage_n // 5), random_state=0).to_dict("records")
        trows = []
        for it in sample:
            eid = it["episode_id"]
            rule = rule_triage(trace_features(s, eid))["label"]
            nn = similar_failures(s, eid, k=5)
            knn = collections.Counter(x["outcome"] for x in nn).most_common(1)[0][0]
            t = await run_agent(f"Triage episode {eid}: did it succeed, or fail by crushed, dropped, timeout or "
                                "not_grasped? Use the trace tools. Answer with the label first, then one sentence of "
                                "evidence.", llm, sess,
                                allowed=TRIAGE_TOOLS - {"rule_triage"} if a.no_rule_tool else TRIAGE_TOOLS)
            trows.append(dict(episode_id=eid, operator=it["operator"], category=it["category"], truth=it["outcome"],
                              rule=rule, knn=knn, agent=first_label(t.answer), agent_answer=t.answer,
                              agent_tools=[st.get("tool") for st in t.steps]))
            print(json.dumps({k: trows[-1][k] for k in ("episode_id", "truth", "rule", "knn", "agent")}), flush=True)
        tri = pd.DataFrame(trows); tri.to_csv(out / f"triage{a.tag}.csv", index=False)
        for m in ("rule", "knn", "agent"):
            print(f"triage {m}: accuracy {(tri[m] == tri.truth).mean():.3f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
