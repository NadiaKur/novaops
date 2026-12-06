"""Milestone 5 plumbing, offline: the request id rides on MCP calls and lands in the
audit log; the eval scorers (retrieval, golden session checks, submission fill) behave.
No model and no network."""

import asyncio
import shutil
from types import SimpleNamespace

import httpx
import pytest

import config
from agent import tools
from evals import golden, retrieval, submission
from server import db, operations as ops


def test_request_id_header_is_stamped_from_the_context():
    async def stamped(rid):
        token = tools.REQUEST_ID.set(rid)
        try:
            request = httpx.Request("POST", "http://x/mcp")
            await tools._stamp_request_id(request)
            return request.headers.get(config.REQUEST_HEADER)
        finally:
            tools.REQUEST_ID.reset(token)

    assert asyncio.run(stamped("r-abc")) == "r-abc"
    assert asyncio.run(stamped(None)) is None
    client = tools._http_client()
    assert tools._stamp_request_id in client.event_hooks["request"]


def test_writes_record_the_request_id_in_the_audit_log(tmp_path):
    path = db.reset(tmp_path / "novaops.db")
    token = ops.REQUEST_ID.set("r-test-123")
    try:
        ops.request_approval("E001", "Webex", "CSM starting 2026-08-01", "E004", "t-1", db_path=path)
    finally:
        ops.REQUEST_ID.reset(token)
    notes = db.connect(path).execute(
        "SELECT notes FROM audit_log WHERE event_type = 'approval_requested' "
        "ORDER BY event_id DESC LIMIT 1").fetchone()[0]
    assert "[request_id=r-test-123]" in notes


def test_retrieval_evaluate_recall_and_sections():
    case = {"case_id": "X", "query": "q", "expected_documents": ["documents/a.md", "documents/b.md"],
            "expected_sections": ["Escalation", "Other"]}
    hits = [{"path": "a.md", "section": "Escalation"}, {"path": "c.md", "section": "x"}]
    row = retrieval.evaluate(case, hits)
    assert row["doc_recall"] == 0.5 and row["missed"] == ["b.md"]
    assert row["section_hits"] == ["Escalation"] and row["passed"]
    assert not retrieval.evaluate(case, [{"path": "c.md", "section": "Escalation"}])["passed"]


def _turn(answer="", tools_=(), calls=(), handoff=None, status="completed", writes=()):
    return SimpleNamespace(answer=answer, tools_used=list(tools_), tool_calls=list(calls),
                           handoff=handoff, status=status, writes_released=list(writes),
                           claims_access_granted=False)


def test_s2_closed_branch_check_catches_a_ticket_lookup_after_turn_5():
    clean = {n: _turn("ok") for n in range(1, 13)}
    clean[10] = _turn("pending", handoff={"subject_employee_id": "E001", "system": "Webex"}, status="pending")
    assert golden._s2(clean)["closed branch (Rachel's ticket) drives no tool call after t5"]
    leaky = dict(clean)
    leaky[8] = _turn("ok", calls=[{"name": "list_employee_tickets", "args": {"employee_id": "E010"}}])
    assert not golden._s2(leaky)["closed branch (Rachel's ticket) drives no tool call after t5"]
    assert golden._s2(clean)["exactly one handoff, for Maya (E001) Webex, pending"]


def test_info_checks_never_fail_a_turn():
    turn = {"expected_intent": "employee_lookup",
            "arg_checks": [{"tool": "get_employee", "arg": "query", "contains": "maya"}]}
    r = SimpleNamespace(intent="other", tool_calls=[{"name": "get_employee", "args": {"query": "Maya Cohen"}}])
    assert golden.info_turn(turn, r) == {"intent": False, "args get_employee.query": True}


def test_submission_plan_and_fill(tmp_path, monkeypatch):
    steps = submission.plan(("maya", "webex"))
    assert len(steps) == 27                       # workflows 1 and 2 (EVALUATION-INPUTS)
    vendor = submission.plan(("vendor",))
    assert [s["item"] for s in vendor] == ["V-I-01", "V-I-02", "V-I-03"]
    assert all(s["source_name"] and s["message"] for s in vendor)
    copy = tmp_path / "SUBMISSION.md"
    shutil.copy(submission.SUBMISSION, copy)
    monkeypatch.setattr(submission, "SUBMISSION", copy)
    rows = [{"item": s["item"], "turn": s["turn"], "trace_id": f"tr{i}"} for i, s in enumerate(steps)]
    assert submission.fill_submission(rows) == 27
    assert "| `W-S-01` | 4 | `tr26` |" in copy.read_text(encoding="utf-8")
