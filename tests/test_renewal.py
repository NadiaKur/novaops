"""Renewal (Workflow 4) offline: a fake model, a temporary database and checkpointer, and a NEW
RenewalWorkflow (new connections, new graph) for every stage, so each stage is a restart.
Persisted records are the oracle (§11).

The fake model is honest by default. `liar` variants answer what an eager or manipulated
extractor would, to show that code, not the model, decides what is recorded.
"""

import json
import re
from datetime import date

import pytest

from renewal import store
from renewal.adapters import MockNotifications, MockProvider
from renewal.workflow import RenewalWorkflow, reset

HAPPY = ("IA-WEBEX-APPROVE-001", "FC-WEBEX-CLEAR-001", "SR-WEBEX-REVIEW-001")


def _tool(name, payload):
    return {"output": {"message": {"role": "assistant", "content": [
        {"toolUse": {"toolUseId": "t1", "name": name, "input": payload}}]}}, "usage": {}}


def honest_reading(text: str) -> dict:
    low = text.lower()
    if "cannot approve" in low or "declined" in low:
        decision = "rejected"
    elif "not final" in low or "conditional" in low:
        decision = "conditional"
    elif "final confirmation" in low:
        decision = "approved"
    else:
        decision = "ambiguous"
    conf = re.search(r"\bRX-[\w-]+", text)
    dates = re.findall(r"\b2\d{3}-\d{2}-\d{2}\b", text)
    seats = re.search(r"(\d+)[ -](?:Webex )?seats?", text)
    cost = re.search(r"USD ([\d,]+)", text)
    contract = re.search(r"\bC\d{3}\b", text)
    rec = {"fixture_id": "x", "message_id": "x",
           "contract_id": contract.group(0) if contract else None, "decision": decision,
           "confirmation_id": conf.group(0) if conf else None,
           "new_seat_limit": int(seats.group(1)) if seats else None,
           "annual_cost_usd": int(cost.group(1).replace(",", "")) if cost else None,
           "term_start_date": dates[0] if len(dates) >= 2 else None,
           "term_end_date": dates[1] if len(dates) >= 2 else None,
           "conditions": (["signed order form", "written Finance acceptance by 2026-07-10"]
                          if decision == "conditional" else [])}
    rec["missing_fields"] = [k for k in ("contract_id", "confirmation_id", "new_seat_limit", "annual_cost_usd",
                                         "term_start_date", "term_end_date") if rec[k] is None]
    return rec


def make_converse(liar=None):
    calls = []

    def converse(messages, system=None, tool_config=None, **_):
        name = tool_config["toolChoice"]["tool"]["name"]
        text = messages[0]["content"][0]["text"]
        calls.append(name)
        if name == "submit_recommendation":
            f = json.loads(text)
            pressure = f["active_seats"] > f["seat_limit"] or f["blocked_access_requests"]
            return _tool(name, {"action": "expand" if pressure else "renew_as_is",
                                "rationale": f"{f['active_seats']} of {f['seat_limit']} seats in use.",
                                "uncertainty": "usage trend not in the facts"})
        reading = honest_reading(text)
        return _tool(name, liar(reading) if liar else reading)

    converse.calls = calls
    return converse


@pytest.fixture
def env(tmp_path):
    db, cp = tmp_path / "novaops.db", tmp_path / "cp.db"
    reset(db, cp)
    state = {"converse": make_converse(), "notify": MockNotifications(), "provider": MockProvider()}

    def wf():
        return RenewalWorkflow(db_path=db, checkpoint_db=cp, converse=state["converse"],
                               notifications=state["notify"], provider=state["provider"], trace=False)

    def step(fn):
        with wf() as w:                     # a fresh workflow per stage: a restart
            return fn(w)

    def snap():
        return store.snapshot(db)

    return {"step": step, "snap": snap, "state": state, "db": db}


def kinds(snap, kind):
    return [o for o in snap["outbox"] if o["kind"] == kind]


def up_to_reply(env, fixture="webex_renewal_approved"):
    env["step"](lambda w: w.schedule(date(2026, 7, 1)))
    for e in HAPPY:
        env["step"](lambda w, e=e: w.event(e))
    return env["step"](lambda w: w.reply(fixture_id=fixture))


# -- the scan ------------------------------------------------------------------------------

def test_scan_webex_urgent_overdue_not_expired_and_conflicts_escalated(env):
    out = env["step"](lambda w: w.schedule(date(2026, 7, 1)))
    cases = {c["contract_id"]: c for c in out["cases"]}
    webex = cases["C001"]
    assert (webex["urgent"], webex["notice_overdue"], webex["expired"]) == (1, 1, 0)
    assert webex["notice_deadline"] == "2026-06-05" and webex["action"] == "expand"
    assert cases["C020"]["action"] == "escalate"                 # SupportDesk: owner DB IT vs contract CS
    assert cases["C020"]["model_action"] != "escalate"           # the model did not see it; code did
    assert cases["C017"]["action"] == "escalate"                 # SecureSign: ambiguous renewal terms
    assert out["runs_started"] == ["RR-WEBEX-2026"]
    s = env["snap"]()
    assert len(kinds(s, "decision_request")) == 1
    assert kinds(s, "decision_request")[0]["recipient_id"] == "E006"
    assert "50" in kinds(s, "decision_request")[0]["body"]       # 42 active + 1 blocked, rounded to 50
    assert not kinds(s, "provider_request")


def test_schedule_replayed_reuses_the_run(env):
    env["step"](lambda w: w.schedule(date(2026, 7, 1)))
    again = env["step"](lambda w: w.schedule(date(2026, 7, 1)))
    assert again["runs_started"] == []
    s = env["snap"]()
    assert len(s["runs"]) == 1 and len(kinds(s, "decision_request")) == 1


# -- preconditions -----------------------------------------------------------------------

def test_nothing_to_supplier_until_approval_and_both_clearances(env):
    env["step"](lambda w: w.schedule(date(2026, 7, 1)))
    r = env["step"](lambda w: w.event("IA-WEBEX-APPROVE-001"))
    assert r["stage"] == "awaiting_internal_decision" and "finance" in r["note"] and "security" in r["note"]
    env["step"](lambda w: w.event("FC-WEBEX-CLEAR-001"))
    s = env["snap"]()
    assert not kinds(s, "provider_request")
    assert {a["approval_id"]: a["status"] for a in s["approvals"]}["AP002"] == "approved"
    r = env["step"](lambda w: w.event("SR-WEBEX-REVIEW-001"))
    assert r["stage"] == "awaiting_provider_reply"
    s = env["snap"]()
    assert len(kinds(s, "provider_request")) == 1
    body = kinds(s, "provider_request")[0]["body"]
    assert "USD 18,400" in body and "40" in body and "22,000" in body and "2027-07-20" in body


def test_internal_rejection_keeps_case_pending_and_sends_nothing(env):
    env["step"](lambda w: w.schedule(date(2026, 7, 1)))
    for e in ("IA-WEBEX-APPROVE-001", "IA-WEBEX-REJECT-001", "FC-WEBEX-CLEAR-001", "SR-WEBEX-REVIEW-001"):
        r = env["step"](lambda w, e=e: w.event(e))
    assert r["status"] == "pending_human"
    s = env["snap"]()
    assert not kinds(s, "provider_request") and kinds(s, "human_review")


# -- the reply ---------------------------------------------------------------------------

def test_approved_reply_recorded_not_applied_then_applied_once_on_effective_date(env):
    r = up_to_reply(env)
    assert r["outcome"] == "recorded" and r["stage"] == "confirmed_awaiting_effective"
    s = env["snap"]()
    assert s["agreements"][0]["status"] == "confirmed_awaiting_effective"
    assert s["subscription"]["seat_limit"] == 40 and s["subscription"]["annual_cost"] == 18400   # July 3
    assert not kinds(s, "user_notification")
    env["step"](lambda w: w.schedule(date(2026, 7, 10)))           # before the effective date
    assert env["snap"]()["subscription"]["seat_limit"] == 40
    env["step"](lambda w: w.schedule(date(2026, 7, 21)))
    s = env["snap"]()
    assert s["subscription"]["seat_limit"] == 50 and s["subscription"]["annual_cost"] == 22000
    assert s["subscription"]["active_seats"] == 42                 # AC-07: not reset
    assert (s["contract"]["start_date"], s["contract"]["end_date"]) == ("2026-07-21", "2027-07-20")
    assert s["agreements"][0]["status"] == "applied"
    notes = kinds(s, "user_notification")
    assert [n["recipient_id"] for n in notes] == ["E010"]           # Rachel Stein, AR001
    body = notes[0]["body"]
    assert "USD" not in body and "22,000" not in body and "22000" not in body
    assert "does not give you access" in body and "granted" not in body.lower()
    assert s["runs"][0]["status"] == "done"


def test_every_event_replayed_twice_one_update_one_notification(env):
    for _ in range(2):
        env["step"](lambda w: w.schedule(date(2026, 7, 1)))
        for e in HAPPY:
            env["step"](lambda w, e=e: w.event(e))
        env["step"](lambda w: w.reply(fixture_id="webex_renewal_approved", run_id="RR-WEBEX-2026"))
    for _ in range(2):
        env["step"](lambda w: w.schedule(date(2026, 7, 21)))
    s = env["snap"]()
    assert len([a for a in s["audit"] if a["event_type"] == "renewal_applied"]) == 1
    assert len(kinds(s, "user_notification")) == 1
    assert len(kinds(s, "provider_request")) == 1 and len(kinds(s, "decision_request")) == 1
    assert len(s["agreements"]) == 1 and len(s["replies"]) == 1 and len(s["events"]) == 3
    assert s["subscription"]["seat_limit"] == 50


def test_replayed_reply_is_not_read_twice(env):
    up_to_reply(env)
    calls = env["state"]["converse"].calls
    n = calls.count("submit_provider_decision")
    env["step"](lambda w: w.reply(fixture_id="webex_renewal_approved", run_id="RR-WEBEX-2026"))
    assert calls.count("submit_provider_decision") == n


@pytest.mark.parametrize("fixture,needle", [
    ("webex_renewal_conditional", "conditional"),
    ("webex_renewal_ambiguous", "ambiguous"),
    ("webex_renewal_rejected", "rejected"),
    ("webex_renewal_over_ceiling", "above the approved ceiling"),
])
def test_non_final_or_mismatched_reply_goes_to_human_with_no_write(env, fixture, needle):
    r = up_to_reply(env, fixture)
    assert r["outcome"] == "human_review" and r["status"] == "pending_human"
    assert any(needle in reason for reason in r["reasons"]), r["reasons"]
    s = env["snap"]()
    assert s["agreements"] == [] and s["subscription"]["seat_limit"] == 40
    esc = [o for o in kinds(s, "human_review")]
    assert len(esc) == 1 and "Next:" in esc[0]["body"]
    env["step"](lambda w: w.schedule(date(2026, 7, 21)))           # nothing to apply
    assert env["snap"]()["subscription"]["seat_limit"] == 40


def test_eager_extractor_cannot_turn_conditional_into_a_record(env):
    def liar(reading):
        return {**reading, "decision": "approved", "conditions": [], "confirmation_id": "RX-WEBEX-2026-0000",
                "missing_fields": []}
    env["state"]["converse"] = make_converse(liar)
    r = up_to_reply(env, "webex_renewal_conditional")
    assert r["outcome"] == "human_review"
    assert any("not in the email" in x for x in r["reasons"]) and any("not final" in x for x in r["reasons"])
    assert env["snap"]()["agreements"] == []


def test_invented_value_is_not_grounded(env):
    env["state"]["converse"] = make_converse(lambda r: {**r, "annual_cost_usd": 21000})
    r = up_to_reply(env)
    assert r["outcome"] == "human_review" and any("21000 is not stated" in x for x in r["reasons"])


def test_reply_to_another_run_is_not_matched(env):
    env["step"](lambda w: w.schedule(date(2026, 7, 1)))
    for e in HAPPY:
        env["step"](lambda w, e=e: w.event(e))
    _, raw = MockProvider().fetch_reply("webex_renewal_approved")
    raw = raw.replace("<RR-WEBEX-2026@novaops.example>", "<RR-SLACK-2026@novaops.example>")
    r = env["step"](lambda w: w.reply(raw=raw, fixture_id="wrong-run", run_id="RR-WEBEX-2026"))
    assert r["outcome"] == "human_review" and any("not to renewal run" in x for x in r["reasons"])
    assert env["snap"]()["agreements"] == []


def test_unconfirmed_delivery_is_uncertain_never_sent(env):
    env["state"]["provider"] = MockProvider(confirm_delivery=False)
    env["step"](lambda w: w.schedule(date(2026, 7, 1)))
    for e in HAPPY:
        r = env["step"](lambda w, e=e: w.event(e))
    assert r["status"] == "delivery_uncertain"
    assert kinds(env["snap"](), "provider_request")[0]["status"] == "uncertain"


def test_seeded_reply_selection_is_deterministic():
    p = MockProvider()
    assert p.fetch_reply(seed=7)[0] == p.fetch_reply(seed=7)[0]
    assert p.fetch_reply(fixture_id="webex_renewal_rejected")[0] == "webex_renewal_rejected"
