import shutil

import pytest

from opscopilot import tools as T
from opscopilot.evals import Q, grade, questions


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    if not T.DB.exists():
        pytest.skip("run scripts/build_store.py first")
    p = tmp_path_factory.mktemp("ops") / "ops.db"
    shutil.copy(T.DB, p)
    return T.Store(p)


def test_kpi_rates_sum_to_one(store):
    for r in T.kpi(store, group_by="version"):
        assert abs(sum(r[f"{o}_rate"] for o in T.OUTCOMES) - 1) < 1e-3


def test_trace_features_have_no_label(store):
    eid = T.query_episodes(store, traced_only=True, limit=1)[0]["episode_id"]
    f = T.trace_features(store, eid)
    assert not {"outcome", "label"} & set(f)
    assert "outcome" not in str(f)


def test_similar_failures_excludes_self(store):
    eid = T.query_episodes(store, traced_only=True, limit=1)[0]["episode_id"]
    assert all(r["episode_id"] != eid for r in T.similar_failures(store, eid, k=5))


def test_ticket_starts_pending_and_server_has_no_approve():
    import asyncio

    from opscopilot import server
    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert "propose_ticket" in names
    assert not any("approve" in n or "reject" in n or "delete" in n for n in names)


def test_propose_ticket_pending(store):
    r = T.propose_ticket(store, "t", "b", ["x"])
    assert r["status"] == "pending"
    assert T.list_tickets(store, "pending")[-1]["ticket_id"] == r["ticket_id"]


def test_grader():
    assert grade(Q("a", "", "number", 12.34), "The rate is 12.3%.")
    assert not grade(Q("a", "", "number", 12.34), "The rate is 13%.")
    assert grade(Q("a", "", "entity", "v3", candidates=("v1", "v2", "v3", "v4")), "v3 is best")
    assert not grade(Q("a", "", "entity", "v3", candidates=("v1", "v2", "v3", "v4")), "v3 or v4")
    assert grade(Q("a", "", "number", 7, unit="count"), "7 episodes")


def test_questions_build(store):
    qs = questions(store)
    assert len(qs) >= 25 and len({q.qid for q in qs}) == len(qs)


def test_grader_direction_words():
    assert grade(Q("d", "", "number", -4.5), "The crush rate decreased by 4.5 percentage points.")
    assert not grade(Q("d", "", "number", 4.5), "It decreased by 7.1 points.")


def test_kpi_metric_sorted(store):
    rows = T.kpi(store, group_by="version", metric="crushed")
    assert set(rows[0]) == {"version", "episodes", "crushed_rate", "crushed_count"}
    assert rows == sorted(rows, key=lambda r: -r["crushed_rate"])
