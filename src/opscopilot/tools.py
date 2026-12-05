"""Ops tools over the store. Pure functions (testable); `server.py` exposes them over MCP.

Triage tools only ever see sensor-derived trace features, never the stored outcome of the episode being triaged.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).resolve().parents[2] / "data" / "ops.db"
OUTCOMES = ["success", "crushed", "dropped", "timeout", "not_grasped"]
FAILURES = ["crushed", "dropped", "timeout", "not_grasped"]
GRIP_PHASES = ["lift", "carry"]          # in "lower" the tray takes the load, so pad force falls legitimately
LATE_PHASES = ["release", "retreat", "settle", "home"]


class Store:
    def __init__(self, path: Path | str = DB):
        self.path = Path(path)

    def q(self, sql: str, params=()) -> pd.DataFrame:
        with sqlite3.connect(self.path) as con:
            return pd.read_sql_query(sql, con, params=params)

    def x(self, sql: str, params=()):
        with sqlite3.connect(self.path) as con:
            cur = con.execute(sql, params); con.commit()
            return cur.lastrowid


# ------------------------------------------------------------------ fleet / KPI tools
def list_versions(s: Store) -> list[dict]:
    m = s.q("SELECT * FROM models ORDER BY deployed_day")
    n = s.q("SELECT version, COUNT(*) AS episodes FROM episodes WHERE version IS NOT NULL GROUP BY version")
    return m.merge(n, on="version", how="left").to_dict("records")


def kpi(s: Store, version: str | None = None, category: str | None = None, operator: str | None = None,
        group_by: str | None = None, metric: str | None = None) -> list[dict]:
    """Outcome rates (success, crushed, dropped, timeout, not_grasped) with episode counts.
    Filter by version / category / operator; group_by one of: version, category, operator, day."""
    where, params = [], []
    for col, val in (("version", version), ("category", category), ("operator", operator)):
        if val:
            where.append(f"{col} = ?"); params.append(val)
    df = s.q("SELECT * FROM episodes" + (" WHERE " + " AND ".join(where) if where else ""), params)
    if df.empty:
        return []
    keys = [group_by] if group_by in ("version", "category", "operator", "day") else []
    groups = df.groupby(keys) if keys else [((), df)]
    out = []
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key, strict=True), episodes=len(g))
        if metric in OUTCOMES:      # narrow output: one metric, with its count (small models misread wide rows)
            row.update({f"{metric}_rate": round(float((g.outcome == metric).mean()), 4),
                        f"{metric}_count": int((g.outcome == metric).sum())})
        else:
            row.update({f"{o}_rate": round(float((g.outcome == o).mean()), 4) for o in OUTCOMES})
        out.append(row)
    if metric in OUTCOMES and len(out) > 1:
        out.sort(key=lambda r: -r[f"{metric}_rate"])
    return out


def compare(s: Store, metric: str, a: str, b: str, category: str | None = None) -> dict:
    """Change of an outcome rate from version a to version b, in percentage points (b - a), plus both rates."""
    if metric not in OUTCOMES:
        return {"error": f"metric must be one of {OUTCOMES}"}
    ra, rb = kpi(s, version=a, category=category), kpi(s, version=b, category=category)
    if not ra or not rb:
        return {"error": "no episodes for one of the versions"}
    pa, pb = 100 * ra[0][f"{metric}_rate"], 100 * rb[0][f"{metric}_rate"]
    return {"metric": metric, "category": category, f"{a}_rate_pct": round(pa, 2), f"{b}_rate_pct": round(pb, 2),
            "change_pp": round(pb - pa, 2), "direction": "increase" if pb > pa else "decrease" if pb < pa else "same"}


def query_episodes(s: Store, version: str | None = None, category: str | None = None, outcome: str | None = None,
                   operator: str | None = None, traced_only: bool = False, limit: int = 20) -> list[dict]:
    where, params = [], []
    for col, val in (("version", version), ("category", category), ("outcome", outcome), ("operator", operator)):
        if val:
            where.append(f"{col} = ?"); params.append(val)
    if traced_only:
        where.append("has_trace = 1")
    sql = ("SELECT episode_id, source, version, operator, day, category, outcome, peak_grip FROM episodes"
           + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY episode_id LIMIT ?")
    return s.q(sql, [*params, int(limit)]).to_dict("records")


def telemetry(s: Store, mode: str | None = None, latency_ms: float | None = None) -> list[dict]:
    """Serving telemetry (rtserve latency study): success, duration, holding fraction and action age per
    (mode, injected latency)."""
    df = s.q("SELECT * FROM telemetry")
    if mode:
        df = df[df["mode"] == mode]
    if latency_ms is not None:
        df = df[df.latency_ms == float(latency_ms)]
    g = df.groupby(["mode", "latency_ms"]).agg(episodes=("seed", "size"), success_rate=("success", "mean"),
                                               duration_s=("duration_s", "mean"), held_frac=("held_frac", "mean"),
                                               action_age_p50_ms=("action_age_p50_ms", "mean"),
                                               action_age_p99_ms=("action_age_p99_ms", "mean")).reset_index()
    return g.round(3).to_dict("records")


# ------------------------------------------------------------------ trace / triage tools
def trace_features(s: Store, episode_id: str) -> dict:
    """Sensor-only summary of one episode (no outcome label): per-phase force statistics and derived events."""
    t = s.q("SELECT * FROM traces WHERE episode_id = ? ORDER BY frame", (episode_id,))
    if t.empty:
        return {"error": f"no trace for {episode_id}"}
    f = np.maximum(t.force_l.to_numpy(), t.force_r.to_numpy())
    phases = t.phase.tolist()
    first = {}
    for i, p in enumerate(phases):
        first.setdefault(p, i)
    grasp_idx = next((i for i, v in enumerate(f) if v > 0.3), None)
    peak_i = int(np.argmax(f))
    held = [i for i, p in enumerate(phases) if p in GRIP_PHASES]
    loss_frame, loss_phase = None, None
    if grasp_idx is not None and held:
        ref = 0.0                       # peak *holding* force (excludes the closing impact spike)
        for n, i in enumerate(held):
            ref = max(ref, f[i])
            # a drop = force collapses AND never comes back for the rest of lift/carry (contact chatter on light
            # objects makes momentary single-frame dips common in successful episodes)
            if ref > 0.5 and f[i] < 0.2 * ref and f[held[n:]].max() < 0.5 * ref:
                loss_frame, loss_phase = i, phases[i]
                break
    per_phase = {}
    for p in dict.fromkeys(phases):
        idx = [i for i, q in enumerate(phases) if q == p]
        per_phase[p] = {"frames": len(idx), "force_max": round(float(f[idx].max()), 3),
                        "force_mean": round(float(f[idx].mean()), 3)}
    return {
        "episode_id": episode_id, "frames": len(t), "phases_reached": list(per_phase), "last_phase": phases[-1],
        "reached_home": "home" in first, "reached_release": any(p in first for p in LATE_PHASES),
        "grasp_established": grasp_idx is not None,
        "grasp_frame": grasp_idx, "peak_force": round(float(f[peak_i]), 3), "peak_phase": phases[peak_i],
        "peak_frame": peak_i, "force_at_end": round(float(f[-1]), 3),
        "end_force_over_peak": round(float(f[-1] / max(f.max(), 1e-6)), 3),
        "grip_lost_frame": loss_frame, "grip_lost_phase": loss_phase, "per_phase": per_phase,
    }


def rule_triage(feat: dict) -> dict:
    """Transparent baseline classifier from trace features -> failure category (or success)."""
    if "error" in feat:
        return {"label": "unknown", "why": feat["error"]}
    if not feat["grasp_established"]:
        return {"label": "not_grasped", "why": "pad force never exceeded 0.3 N"}
    if feat["grip_lost_phase"] is not None:
        return {"label": "dropped", "why": f"force fell below 20% of its peak during {feat['grip_lost_phase']}"}
    if feat["reached_release"]:
        return {"label": "success", "why": "carried and lowered without losing grip; reached release"}
    if feat["last_phase"] in ("close", "lift", "carry", "lower") and feat["end_force_over_peak"] > 0.5 \
            and feat["frames"] < 380:
        return {"label": "crushed", "why": f"episode terminated mid-{feat['last_phase']} while still squeezing"}
    return {"label": "timeout", "why": f"ran {feat['frames']} frames without finishing (last phase {feat['last_phase']})"}


_FEAT_COLS = ["frames", "peak_force", "end_force_over_peak", "force_at_end"]


def _vector(feat: dict) -> np.ndarray:
    ph = feat["phases_reached"]
    return np.array([feat["frames"] / 300, feat["peak_force"] / 5, feat["end_force_over_peak"], feat["force_at_end"] / 5,
                     float(feat["grasp_established"]), float(feat["grip_lost_phase"] is not None),
                     float(feat["reached_release"]), len(ph) / 10])


def similar_failures(s: Store, episode_id: str, k: int = 5) -> list[dict]:
    """k nearest *other* traced episodes by trace features, with their recorded outcomes (case retrieval)."""
    me = trace_features(s, episode_id)
    if "error" in me:
        return [me]
    pool = s.q("SELECT episode_id, outcome, category, operator, version FROM episodes WHERE has_trace = 1 "
               "AND episode_id != ?", (episode_id,))
    cache = _feature_cache(s)
    v = _vector(me)
    pool = pool[pool.episode_id.isin(cache)]
    d = np.array([np.linalg.norm(cache[e] - v) for e in pool.episode_id])
    top = pool.assign(distance=d).nsmallest(int(k), "distance")
    return top.round(3).to_dict("records")


_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _feature_cache(s: Store) -> dict[str, np.ndarray]:
    key = str(s.path)
    if key not in _CACHE:
        ids = s.q("SELECT episode_id FROM episodes WHERE has_trace = 1").episode_id
        _CACHE[key] = {e: _vector(trace_features(s, e)) for e in ids}
    return _CACHE[key]


# ------------------------------------------------------------------ curation / tickets (human approval gate)
def flag_episode(s: Store, episode_id: str, reason: str) -> dict:
    s.x("INSERT INTO flags VALUES (?, ?, ?)", (episode_id, reason, dt.datetime.now().isoformat(timespec="seconds")))
    return {"flagged": episode_id, "reason": reason}


def propose_ticket(s: Store, title: str, body: str, episode_ids: list[str] | None = None) -> dict:
    """Draft a curation/retraining ticket. It stays `pending` until a human approves it (not possible via MCP)."""
    tid = s.x("INSERT INTO tickets(title, body, episode_ids, status, created) VALUES (?, ?, ?, 'pending', ?)",
              (title, body, json.dumps(episode_ids or []), dt.datetime.now().isoformat(timespec="seconds")))
    return {"ticket_id": tid, "status": "pending", "note": "requires human approval: `opscopilot approve <id>`"}


def list_tickets(s: Store, status: str | None = None) -> list[dict]:
    df = s.q("SELECT * FROM tickets" + (" WHERE status = ?" if status else ""), (status,) if status else ())
    return df.to_dict("records")
