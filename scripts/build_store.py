"""Build data/ops.db from the portfolio's results.

usage: python scripts/build_store.py
"""
import json
from pathlib import Path

from opscopilot.store import build

LP = Path(__file__).resolve().parents[2]
CRM = LP / "contact-rich-manipulation"

if __name__ == "__main__":
    info = build(out=Path(__file__).resolve().parents[1] / "data" / "ops.db",
                 visiononly=CRM / "data" / "tacsim-fragile-visiononly",
                 noisy=CRM / "data" / "tacsim-fragile-noisy",
                 experts_csv=CRM / "packages" / "tacsim" / "results" / "experts_fragile_s50000.csv",
                 rl_runs=CRM / "packages" / "griprl" / "runs_v2",
                 telemetry_csv=LP / "realtime-policy-serving" / "results" / "latency_replay" / "episodes.csv")
    print(json.dumps(info, indent=1))
