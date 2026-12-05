"""Evaluation sets with programmatic gold answers.

ops QA: ~30 template questions whose answers are computed from the store with the same tool functions the agent
uses (so gold = what a perfect analyst would read off the tools). Grading:
  number  - some number in the answer equals the gold percentage (+-0.15 pp) or count (exact)
  entity  - the gold entity is named and no other candidate of the same kind is
Triage: classify teleop failure episodes (ground truth = recorded outcome, never shown to triage tools).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .tools import FAILURES, Store, kpi, telemetry

CATS = ["egg_carton", "crisps_bag", "fruit"]
VERS = ["v1", "v2", "v3", "v4"]
OPS = ["op-A", "op-B", "op-C"]
NICE = {"egg_carton": "egg cartons", "crisps_bag": "crisps bags", "fruit": "fruit"}


@dataclass
class Q:
    qid: str
    text: str
    kind: str              # number | entity
    gold: float | str
    unit: str = "pct"      # pct | count | seconds | ms
    candidates: tuple = ()


def _rate(s, metric, **kw) -> float:
    r = kpi(s, **kw)
    return 100 * r[0][f"{metric}_rate"]


def questions(s: Store) -> list[Q]:
    qs: list[Q] = []
    for v in VERS:
        qs.append(Q(f"succ_{v}", f"What is the overall success rate of policy version {v}?", "number",
                    _rate(s, "success", version=v)))
    for v, c in [("v1", "egg_carton"), ("v2", "crisps_bag"), ("v4", "egg_carton"), ("v3", "fruit")]:
        qs.append(Q(f"crush_{v}_{c}", f"What is the crush rate of {v} on {NICE[c]}?", "number",
                    _rate(s, "crushed", version=v, category=c)))
    for metric, word in [("crushed", "crush"), ("dropped", "drop"), ("success", "success")]:
        by = {r["version"]: r[f"{metric}_rate"] for r in kpi(s, group_by="version")}
        hi, lo = max(by, key=by.get), min(by, key=by.get)
        qs.append(Q(f"max_{metric}", f"Which policy version has the highest overall {word} rate?", "entity", hi,
                    candidates=tuple(VERS)))
        qs.append(Q(f"min_{metric}", f"Which policy version has the lowest overall {word} rate?", "entity", lo,
                    candidates=tuple(VERS)))
    for c in CATS:
        by = {r["version"]: r["success_rate"] for r in kpi(s, category=c, group_by="version")}
        qs.append(Q(f"best_{c}", f"Which policy version is best (highest success rate) on {NICE[c]}?", "entity",
                    max(by, key=by.get), candidates=tuple(VERS)))
    v1 = {r["category"]: r["crushed_rate"] for r in kpi(s, version="v1", group_by="category")}
    qs.append(Q("v1_worst_cat", "Under v1, which item category has the highest crush rate?", "entity",
                max(v1, key=v1.get), candidates=tuple(CATS)))
    for a, b, metric, word in [("v2", "v3", "dropped", "drop"), ("v1", "v4", "crushed", "crush"),
                               ("v3", "v4", "success", "success")]:
        d = _rate(s, metric, version=b) - _rate(s, metric, version=a)
        qs.append(Q(f"delta_{metric}_{a}_{b}", f"By how many percentage points did the overall {word} rate change "
                    f"from {a} to {b}? Give the signed change.", "number", d))
    for v, o, c in [("v1", "dropped", None), ("v4", "crushed", "egg_carton"), ("v2", "not_grasped", None)]:
        rows = kpi(s, version=v, category=c)
        n = round(rows[0]["episodes"] * rows[0][f"{o}_rate"])
        where = f" on {NICE[c]}" if c else ""
        qs.append(Q(f"count_{v}_{o}_{c}", f"How many {v} episodes{where} ended {o.replace('_', ' ')}?", "number", n,
                    unit="count"))
    t = telemetry(s)
    if t:
        tt = {(r["mode"], r["latency_ms"]): r for r in t}
        for lat in (0.0, 100.0):
            if ("sync", lat) in tt and ("async", lat) in tt:
                qs.append(Q(f"dur_{int(lat)}", f"In the serving latency study at {int(lat)} ms injected latency, how "
                            "much longer (in seconds) is the mean episode in sync mode than in async mode?", "number",
                            tt[("sync", lat)]["duration_s"] - tt[("async", lat)]["duration_s"], unit="seconds"))
        if ("async", 300.0) in tt:
            qs.append(Q("age_async_300", "In the serving latency study, what is the mean p50 action age in async "
                        "mode at 300 ms injected latency (ms)?", "number", tt[("async", 300.0)]["action_age_p50_ms"],
                        unit="ms"))
    ops = {r["operator"]: r for r in kpi(s, group_by="operator") if r.get("operator")}
    if ops:
        qs.append(Q("op_worst", "Which teleoperator's demonstrations have the lowest success rate?", "entity",
                    min(ops, key=lambda o: ops[o]["success_rate"]), candidates=tuple(OPS)))
        qs.append(Q("op_crush", "Which teleoperator has the highest crush rate?", "entity",
                    max(ops, key=lambda o: ops[o]["crushed_rate"]), candidates=tuple(OPS)))
        for o in ("op-A", "op-C"):
            qs.append(Q(f"succ_{o}", f"What is the success rate of operator {o}'s demonstrations?", "number",
                        100 * ops[o]["success_rate"]))
    return qs


_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def grade(q: Q, answer: str | None) -> bool:
    if not answer:
        return False
    if q.kind == "entity":
        named = {c for c in q.candidates if re.search(rf"\b{re.escape(c)}\b", answer)}
        return named == {q.gold}
    nums = [float(x) for x in _NUM.findall(answer.replace(",", ""))]
    if re.search(r"\b(decrease|decreased|dropped by|fell|fall|lower by|reduction)\b", answer.lower()):
        nums += [-abs(x) for x in nums]        # "decreased by 4.5 pp" is the signed change -4.5
    g = float(q.gold)
    if q.unit == "count":
        return any(abs(x - g) < 0.5 for x in nums)
    if q.unit == "pct":
        return any(abs(x - g) <= 0.15 or abs(100 * x - g) <= 0.15 for x in nums)
    tol = 0.05 if q.unit == "seconds" else 1.0
    return any(abs(x - g) <= tol for x in nums)


def triage_items(s: Store, sources=("teleop",)) -> list[dict]:
    src = ",".join(f"'{x}'" for x in sources)
    df = s.q(f"SELECT episode_id, outcome, category, operator FROM episodes WHERE has_trace = 1 AND source IN ({src})")
    return df[df.outcome.isin([*FAILURES, "success"])].to_dict("records")
