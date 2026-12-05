"""Ops store: a SQLite deployment log built from this portfolio's real results (simulated deployment story).

Tables
  models(version, controller, description, deployed_day)
  episodes(episode_id, source, version, operator, site, day, seed, category, outcome, peak_grip, has_trace,
           trace_dataset, trace_episode)
  traces(episode_id, frame, phase, force_l, force_r, jaw, torque)     -- per-frame sensor data (teleop + v1)
  telemetry(mode, latency_ms, seed, success, duration_s, held_frac, action_age_p50_ms, action_age_p99_ms, jerk)
  flags(episode_id, reason, created)                                   -- curation flags
  tickets(ticket_id, title, body, episode_ids, status, created)        -- status: pending | approved | rejected

The deployment timeline is a framing device over genuine evaluation results (documented in README): v1 = vision-only
planner (tacsim-fragile-visiononly), v2 = scripted force loop, v3 = SAC without touch, v4 = SAC with touch
(all evaluated on the same 300 held-out instances). Teleop = the mixed-quality demonstration dataset (3 operators).
"""
from __future__ import annotations

import glob
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

PHASES = ["hover", "descend", "close", "lift", "carry", "lower", "release", "retreat", "settle", "home"]
MODELS = [
    ("v1", "vision_only planner", "category-average grip force, open-loop torque", 1),
    ("v2", "scripted force loop", "category force target + closed-loop force tracking on pad sensors", 8),
    ("v3", "SAC residual, no touch", "RL force correction on top of v1; proprioception only", 11),
    ("v4", "SAC residual, with touch", "RL force correction on top of v1; pad force features", 15),
]
OPERATORS = {0.0: "op-A", 0.002: "op-B", 0.004: "op-C"}


def _frames(root: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(root / "data" / "chunk-*" / "*.parquet")))
    cols = ["episode_index", "frame_index", "observation.state", "observation.grip_force", "action", "phase"]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    gf = np.stack(d["observation.grip_force"].to_numpy())
    st = np.stack(d["observation.state"].to_numpy())
    act = np.stack(d["action"].to_numpy())
    ph = np.stack(d["phase"].to_numpy())[:, 0]
    return pd.DataFrame({"episode_index": d.episode_index, "frame": d.frame_index,
                         "phase": [PHASES[int(i)] for i in ph], "force_l": gf[:, 0], "force_r": gf[:, 1],
                         "jaw": st[:, 5], "torque": act[:, 6]})


def build(out: Path, visiononly: Path, noisy: Path | None, experts_csv: Path, rl_runs: Path,
          telemetry_csv: Path | None, rows_per_day: int = 90) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    eps, traces = [], []
    rng = np.random.default_rng(0)

    def add_dataset(root: Path, source: str, prefix: str, version_of, operator_of, day0: int, days: int):
        m = pd.read_parquet(root / "meta" / "tacsim_episodes.parquet")
        fr = _frames(root)
        for r in m.itertuples():
            eid = f"{prefix}-{r.episode_index:04d}"
            eps.append(dict(episode_id=eid, source=source, version=version_of(r), operator=operator_of(r),
                            site="warsaw-lab", day=day0 + int(rng.integers(days)), seed=int(r.seed),
                            category=r.inst_category, outcome=r.outcome, peak_grip=float(r.peak_grip), has_trace=1,
                            trace_dataset=root.name, trace_episode=int(r.episode_index)))
        traces.append(fr.assign(episode_id=fr.episode_index.map(lambda i: f"{prefix}-{i:04d}")).drop(columns="episode_index"))

    add_dataset(visiononly, "deployment", "v1", lambda r: "v1", lambda r: None, 1, 7)
    if noisy is not None and (noisy / "meta" / "tacsim_episodes.parquet").exists():
        add_dataset(noisy, "teleop", "tel", lambda r: None,
                    lambda r: OPERATORS.get(round(float(r.expert_noise), 3), "op-?"), 1, 18)
    ex = pd.read_csv(experts_csv)
    for r in ex[ex["mode"] == "tactile_reactive"].itertuples():
        eps.append(dict(episode_id=f"v2-{r.seed}", source="deployment", version="v2", operator=None, site="warsaw-lab",
                        day=8 + int(rng.integers(3)), seed=int(r.seed), category=r.category, outcome=r.outcome,
                        peak_grip=float(getattr(r, "peak_grip", np.nan)), has_trace=0, trace_dataset=None,
                        trace_episode=None))
    for t, version, day0 in ((0, "v3", 11), (1, "v4", 15)):
        for run in sorted(Path(rl_runs).glob(f"sac_t{t}_sparse_s*")):
            f = pd.read_csv(run / "final_eval.csv")
            s = run.name.rsplit("_s", 1)[1]
            for r in f.itertuples():
                eps.append(dict(episode_id=f"{version}-s{s}-{r.seed}", source="deployment", version=version,
                                operator=None, site="warsaw-lab", day=day0 + int(rng.integers(4)), seed=int(r.seed),
                                category=r.category, outcome=r.outcome, peak_grip=np.nan, has_trace=0,
                                trace_dataset=None, trace_episode=None))
    E = pd.DataFrame(eps)
    T = pd.concat(traces, ignore_index=True)
    con = sqlite3.connect(out)
    pd.DataFrame(MODELS, columns=["version", "controller", "description", "deployed_day"]).to_sql("models", con, index=False)
    E.to_sql("episodes", con, index=False)
    T.to_sql("traces", con, index=False)
    con.execute("CREATE INDEX idx_traces ON traces(episode_id)")
    if telemetry_csv is not None and Path(telemetry_csv).exists():
        tel = pd.read_csv(telemetry_csv)
        tel[["mode", "latency_ms", "seed", "success", "duration_s", "held_frac", "action_age_p50_ms",
             "action_age_p99_ms", "jerk"]].to_sql("telemetry", con, index=False)
    con.execute("CREATE TABLE flags(episode_id TEXT, reason TEXT, created TEXT)")
    con.execute("CREATE TABLE tickets(ticket_id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, body TEXT, "
                "episode_ids TEXT, status TEXT, created TEXT)")
    con.commit(); con.close()
    return {"episodes": len(E), "traced": int(E.has_trace.sum()), "frames": len(T),
            "by_version": E.version.value_counts().to_dict(), "by_operator": E.operator.value_counts().to_dict()}
