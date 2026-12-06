"""Workflow 4, Renewal: a scheduled, non-chat run that pauses for people and survives a restart
(§11; Milestone 7).

Decision R1 (README, "Renewal"): the control flow is a LangGraph graph on a SQLite
checkpointer (config.RENEWAL_CHECKPOINT_DB), thread id = the renewal run id. It stops with
interrupt() at three places and is resumed with Command(resume=...) by whichever process
receives the input, so killing the process between stages loses nothing:

    request_decision -> [wait_internal] -> record_event --rejected--> escalate_internal -> [wait_internal]
                                                        --waiting---> [wait_internal]
                                                        --ready-----> send_provider -> [wait_reply]
    [wait_reply] -> assess_reply --human--> escalate_reply -> [wait_reply]
                                 --recorded--> [wait_effective] -> check_effective --not yet--> [wait_effective]
                                                                                   --due-----> apply -> notify -> END

The model is called in two places only: the scan's recommendation (assess.py) and reading the
provider's reply (reply.py). Urgency, preconditions, matching, and every write are code
(§11 "The model recommends; code and people decide"). Every write is idempotent by key
(store.py), so a replayed event, a replayed reply or a second effective-date run writes
nothing twice.

Langfuse: one trace per renewal run. Every entry point (schedule, event, reply) opens its
span inside the run's trace (trace_context with the id stored on the run row), so a run that
pauses for days and resumes in another process stays one trace (§13 "One trace per turn").
"""

import contextlib
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import config
import llm
from renewal import assess, reply, store
from renewal.adapters import MockNotifications, MockProvider

TRACE_NAME = "novaops renewal"


class RunState(TypedDict, total=False):
    run_id: str
    contract_id: str
    at: str                       # timestamp of the input being processed (pinned clock)
    event: dict
    gate: dict
    incoming: dict                # the provider reply: {fixture_id, raw}
    outcome: str
    reasons: list
    as_of: str


def run_id_for(facts: dict) -> str:
    return f"RR-{facts['vendor'].upper().replace(' ', '')}-{facts['contract_end_date'][:4]}"


# -- precondition gate (§7.2 / §11 step 6), from the database only ----------------------

def preconditions(conn, run: dict) -> dict:
    contract = store.row(conn, "SELECT * FROM contracts WHERE contract_id = ?", (run["contract_id"],))
    latest = store.row(conn, "SELECT * FROM renewal_events WHERE run_id = ? AND event_type = 'internal_approval' "
                             "ORDER BY decided_at DESC LIMIT 1", (run["run_id"],))
    scope = store.loads(latest["approved_scope_json"]) if latest else None
    keys = ("action", "seat_limit", "max_annual_cost_usd", "term_start_date", "term_end_date")
    if not latest:
        internal = "missing"
    elif latest["decision"] != "approved":
        internal = "rejected"
    elif not scope or any(scope.get(k) in (None, "") for k in keys):
        internal = "incomplete_scope"
    else:
        internal = "approved"
    open_finance = store.rows(conn, "SELECT approval_id FROM approvals WHERE request_type = 'subscription_expansion' "
                                    "AND status IN ('needed', 'pending') AND request_id IN (SELECT request_id FROM "
                                    "access_requests WHERE system_id = ?)", (contract["system_id"],))
    cleared = store.row(conn, "SELECT event_id FROM renewal_events WHERE run_id = ? AND event_type = "
                              "'finance_clearance' AND decision = 'cleared'", (run["run_id"],))
    increment = (scope["max_annual_cost_usd"] - contract["annual_cost"]) if internal == "approved" else None
    threshold_needs_finance = increment is not None and increment > assess.finance_threshold()
    finance = ("open: " + ", ".join(a["approval_id"] for a in open_finance)) if open_finance else (
        "required by threshold" if threshold_needs_finance and not cleared else "cleared")
    if contract["security_review_required"]:
        done = store.row(conn, "SELECT event_id FROM renewal_events WHERE run_id = ? AND event_type = "
                               "'security_review' AND decision = 'complete'", (run["run_id"],))
        security = "complete" if done else "missing"
    else:
        security = "not required"
    waiting = [n for n, ok in (("internal approval", internal == "approved"), ("finance clearance", finance == "cleared"),
                               ("security review", security in ("complete", "not required"))) if not ok]
    return {"internal": internal, "approved_scope": scope, "incremental_usd": increment,
            "finance_threshold_usd": assess.finance_threshold(), "finance": finance, "security": security,
            "ready": not waiting, "waiting_for": waiting}


def next_party(reasons: list[str], approver: dict) -> str:
    text = " ".join(reasons)
    who = f"{approver['full_name']} ({approver['employee_id']}, {approver['role']})"
    if "not to renewal run" in text:
        return "Procurement: the reply belongs to another renewal run; file it there"
    if "above the approved ceiling" in text:
        return f"{who}: the price is above the approved ceiling; a new internal approval is needed"
    if "rejected" in text:
        return f"{who}: the provider declined; decide whether to request a new quote. The current contract is unchanged"
    if "conditional" in text or "conditions attached" in text or "not final" in text:
        return f"{who} with Finance: the provider's conditions need a NovaOps decision before anything is recorded"
    return f"{who}: ask the provider for a final, complete confirmation"


# -- the graph --------------------------------------------------------------------------

class RenewalWorkflow:
    def __init__(self, db_path: Path | None = None, checkpoint_db: Path | None = None,
                 converse=llm.converse, notifications=None, provider=None, trace: bool = True):
        self.db_path = db_path or config.DB_PATH
        self.checkpoint_db = Path(checkpoint_db or config.RENEWAL_CHECKPOINT_DB)
        self.notifications = notifications or MockNotifications()
        self.provider = provider or MockProvider()
        self.trace = trace
        self._lf = None
        if trace:
            from langfuse import get_client
            self._lf = get_client()
        self.converse = self._traced_converse(converse) if trace else converse
        self.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        self._cp = sqlite3.connect(self.checkpoint_db, check_same_thread=False)
        self.graph = self._build().compile(checkpointer=SqliteSaver(self._cp))

    def close(self) -> None:
        if self._lf:
            self._lf.flush()
        self._cp.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _db(self):
        return store.connect(self.db_path)

    # nodes ---------------------------------------------------------------------------

    def _request_decision(self, state: RunState) -> dict:
        with self._db() as conn:
            run = store.run(conn, state["run_id"])
            approver = store.row(conn, "SELECT * FROM employees WHERE employee_id = ?", (run["approver_id"],))
            rec, scope = store.loads(run["recommendation_json"]), store.loads(run["proposed_scope_json"])
            body = "\n".join([
                f"Renewal run {run['run_id']} for contract {run['contract_id']} ({rec['vendor']}) needs your decision.",
                "",
                f"Recommendation: {rec['action'].replace('_', ' ')} (a recommendation, not an authorization).",
                f"Why: {rec['rationale']}",
                f"Uncertainty: {rec['uncertainty']}",
                f"Contract ends {rec['contract_end_date']}; notice deadline {rec['notice_deadline']}"
                + (" (passed: urgent)" if rec["notice_overdue"] else " (urgent)" if rec["urgent"] else "") + ".",
                "",
                "Scope to approve (proposed):",
                f"  action: {scope['action']}",
                f"  seats: {scope['seat_limit']}  ({scope['basis']})",
                f"  price ceiling: USD {scope['max_annual_cost_usd']:,} per year",
                f"  term: {scope['term_start_date']} to {scope['term_end_date']}",
                "",
                "Before anything goes to the provider the run also needs the Finance clearance of any open "
                "expansion approval and, for this contract, a completed security review.",
                "Reply with approve (stating the scope you approve) or reject."])
            self.notifications.send(conn, dedupe_key=f"{run['run_id']}:decision_request", run_id=run["run_id"],
                                    channel="slack", kind="decision_request", recipient_id=approver["employee_id"],
                                    recipient=f"{approver['full_name']} <{approver['email']}>",
                                    subject=f"Decision needed: {run['contract_id']} {rec['vendor']} renewal",
                                    body=body, at=state["at"])
            store.set_stage(conn, run["run_id"], "awaiting_internal_decision", "waiting", state["at"],
                            "waiting for: internal approval, finance clearance, security review")
        return {}

    def _wait_internal(self, state: RunState) -> dict:
        got = interrupt({"waiting_for": "internal_event", "run_id": state["run_id"]})
        return {"event": got["event"], "at": got["at"]}

    def _record_event(self, state: RunState) -> dict:
        e = state["event"]
        with self._db() as conn:
            conn.execute("INSERT OR IGNORE INTO renewal_events (event_id, run_id, event_type, actor_employee_id, "
                         "decision, approved_scope_json, approval_id, channel, reason, decided_at) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (e["event_id"], state["run_id"], e["event_type"], e.get("actor_employee_id"), e["decision"],
                          store.dumps(e["approved_scope"]) if e.get("approved_scope") else None,
                          e.get("approval_id"), e.get("channel"), e.get("reason"), e["decided_at"]))
            if e["event_type"] == "finance_clearance" and e["decision"] == "cleared" and e.get("approval_id"):
                conn.execute("UPDATE approvals SET status = 'approved', decision_reason = ? WHERE approval_id = ? "
                             "AND status IN ('needed', 'pending')", (e.get("reason"), e["approval_id"]))
            store.audit(conn, f"RNW-{e['event_id']}", "renewal_run", state["run_id"], e["event_type"],
                        e.get("actor_employee_id"), e["decided_at"], f"{e['decision']}: {e.get('reason') or ''}"[:500])
            gate = preconditions(conn, store.run(conn, state["run_id"]))
            if gate["internal"] == "rejected":
                store.set_stage(conn, state["run_id"], "internal_rejected", "pending_human", state["at"],
                                "the internal decision is a rejection; nothing goes to the provider")
            elif not gate["ready"]:
                store.set_stage(conn, state["run_id"], "awaiting_internal_decision", "waiting", state["at"],
                                "waiting for: " + ", ".join(gate["waiting_for"]))
        return {"gate": gate}

    @staticmethod
    def _route_internal(state: RunState) -> str:
        gate = state["gate"]
        return "rejected" if gate["internal"] == "rejected" else "ready" if gate["ready"] else "waiting"

    def _escalate_internal(self, state: RunState) -> dict:
        e = state["event"]
        with self._db() as conn:
            run = store.run(conn, state["run_id"])
            approver = store.row(conn, "SELECT * FROM employees WHERE employee_id = ?", (run["approver_id"],))
            self.notifications.send(
                conn, dedupe_key=f"{run['run_id']}:human:{e['event_id']}", run_id=run["run_id"], channel="email",
                kind="human_review", recipient_id=approver["employee_id"],
                recipient=f"{approver['full_name']} <{approver['email']}>",
                subject=f"{run['run_id']} is pending: internal decision was a rejection",
                body=(f"The internal decision {e['event_id']} rejected the renewal: {e.get('reason')}\n"
                      "Nothing was sent to the provider and the current contract is unchanged. "
                      "The run stays pending until a new internal decision arrives."), at=state["at"])
        return {}

    def _send_provider(self, state: RunState) -> dict:
        with self._db() as conn:
            run = store.run(conn, state["run_id"])
            gate = state["gate"]
            scope = gate["approved_scope"]
            contract = store.row(conn, "SELECT * FROM contracts WHERE contract_id = ?", (run["contract_id"],))
            sub = store.row(conn, "SELECT * FROM software_subscriptions WHERE contract_id = ?", (run["contract_id"],))
            doc = assess.contract_document(contract["document_path"])
            vendor = doc.get("vendor_name", contract["vendor_id"])
            # Every fact below comes from the contract row, the contract document and the
            # approved scope; none from a model (§11 "Every fact in the outbound provider email").
            body = "\n".join([
                f"Hello {vendor} team,",
                "",
                f"NovaOps requests the renewal and expansion of contract {contract['contract_id']} "
                f"({doc.get('contract_type', 'subscription agreement')}).",
                "",
                "Current terms:",
                f"  term: {contract['start_date']} to {contract['end_date']}",
                f"  seats: {sub['seat_limit']} (active: {sub['active_seats']})",
                f"  annual cost: USD {contract['annual_cost']:,}",
                f"  notice period: {contract['renewal_notice_days']} days",
                f"  termination terms: {doc.get('termination_terms', 'as per the agreement')}",
                "",
                "Requested terms:",
                f"  seats: {scope['seat_limit']}",
                f"  annual price: not above USD {scope['max_annual_cost_usd']:,}",
                f"  term: {scope['term_start_date']} to {scope['term_end_date']}",
                "",
                "Please reply to this message with a final confirmation, including your confirmation number, "
                "or with any conditions.",
                "",
                "NovaOps Procurement"])
            sent_new = self.provider.send(conn, dedupe_key=f"{run['run_id']}:provider_request", run_id=run["run_id"],
                                          recipient=f"{vendor} account team",
                                          subject=f"{contract['contract_id']} renewal and expansion request",
                                          body=body, message_id=f"{run['run_id']}@novaops.example", at=state["at"])
            status = store.row(conn, "SELECT status FROM renewal_outbox WHERE dedupe_key = ?",
                               (f"{run['run_id']}:provider_request",))["status"]
            store.set_stage(conn, run["run_id"], "awaiting_provider_reply",
                            "waiting" if status == "sent" else "delivery_uncertain", state["at"],
                            "provider request sent" if status == "sent" else
                            "provider request written to the outbox; delivery NOT confirmed")
        return {}

    def _wait_reply(self, state: RunState) -> dict:
        got = interrupt({"waiting_for": "provider_reply", "run_id": state["run_id"]})
        return {"incoming": got["incoming"], "at": got["at"]}

    def _assess_reply(self, state: RunState) -> dict:
        parsed = reply.parse(state["incoming"]["raw"])
        message_id = parsed["message_id"] or f"no-id-{state['incoming'].get('fixture_id')}"
        at = parsed["received_at"] or state["at"]
        with self._db() as conn:
            seen = store.row(conn, "SELECT outcome, reasons_json FROM renewal_replies WHERE message_id = ?", (message_id,))
            if seen:                                    # a replayed reply: same verdict, no model call, no write
                return {"outcome": seen["outcome"], "reasons": store.loads(seen["reasons_json"]), "at": at}
            run = store.run(conn, state["run_id"])
            gate = preconditions(conn, run)
        try:
            decision = reply.extract(parsed, self.converse)
        except reply.ReplyExtractionError as exc:
            decision, reasons = None, [f"the reply could not be read reliably: {exc}"]
        else:
            reasons = reply.check(parsed, decision, run, gate["approved_scope"])
        outcome = "recorded" if not reasons else "human_review"
        with self._db() as conn:
            conn.execute("INSERT OR IGNORE INTO renewal_replies (message_id, run_id, fixture_id, received_at, raw, "
                         "extracted_json, outcome, reasons_json) VALUES (?,?,?,?,?,?,?,?)",
                         (message_id, run["run_id"], parsed["fixture_id"], at, state["incoming"]["raw"],
                          store.dumps(decision) if decision else None, outcome, store.dumps(reasons)))
            if outcome == "recorded":
                sub = store.row(conn, "SELECT subscription_id FROM software_subscriptions WHERE contract_id = ?",
                                (run["contract_id"],))
                # A confirmation is not an activation: the agreement is a row of its own; the
                # subscription and the contract are NOT touched until the effective date (AC-06).
                conn.execute("INSERT OR IGNORE INTO renewal_agreements (run_id, contract_id, subscription_id, "
                             "message_id, confirmation_id, seat_limit, annual_cost_usd, term_start_date, "
                             "term_end_date, status, recorded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             (run["run_id"], run["contract_id"], sub["subscription_id"], message_id,
                              decision["confirmation_id"], decision["new_seat_limit"], decision["annual_cost_usd"],
                              decision["term_start_date"], decision["term_end_date"],
                              "confirmed_awaiting_effective", at))
                store.audit(conn, f"RNW-{run['run_id']}-agreement-recorded", "renewal_run", run["run_id"],
                            "renewal_agreement_recorded", None, at,
                            f"{decision['confirmation_id']}: {decision['new_seat_limit']} seats, USD "
                            f"{decision['annual_cost_usd']}, {decision['term_start_date']}..{decision['term_end_date']}; "
                            "not effective yet")
                store.set_stage(conn, run["run_id"], "confirmed_awaiting_effective", "waiting", at,
                                f"confirmed, awaiting effective date {decision['term_start_date']}")
            else:
                store.set_stage(conn, run["run_id"], "provider_reply_needs_human", "pending_human", at,
                                "; ".join(reasons)[:500])
        return {"outcome": outcome, "reasons": reasons, "at": at}

    @staticmethod
    def _route_reply(state: RunState) -> str:
        return "recorded" if state["outcome"] == "recorded" else "human"

    def _escalate_reply(self, state: RunState) -> dict:
        parsed = reply.parse(state["incoming"]["raw"])
        with self._db() as conn:
            run = store.run(conn, state["run_id"])
            approver = store.row(conn, "SELECT * FROM employees WHERE employee_id = ?", (run["approver_id"],))
            party = next_party(state["reasons"], approver)
            self.notifications.send(
                conn, dedupe_key=f"{run['run_id']}:human:{parsed['message_id']}", run_id=run["run_id"],
                channel="email", kind="human_review", recipient_id=approver["employee_id"],
                recipient=f"{approver['full_name']} <{approver['email']}>",
                subject=f"{run['run_id']}: provider reply needs a person ({parsed['fixture_id'] or parsed['message_id']})",
                body=("The provider's reply was NOT recorded and nothing was changed.\n\nReasons:\n- "
                      + "\n- ".join(state["reasons"]) + f"\n\nNext: {party}"), at=state["at"])
        return {}

    def _wait_effective(self, state: RunState) -> dict:
        got = interrupt({"waiting_for": "effective_date", "run_id": state["run_id"]})
        return {"as_of": got["as_of"], "at": got["at"]}

    def _check_effective(self, state: RunState) -> str:
        with self._db() as conn:
            agreement = store.row(conn, "SELECT term_start_date FROM renewal_agreements WHERE run_id = ?",
                                  (state["run_id"],))
        return "due" if state["as_of"] >= agreement["term_start_date"] else "not_yet"

    def _apply(self, state: RunState) -> dict:
        with self._db() as conn:
            a = store.row(conn, "SELECT * FROM renewal_agreements WHERE run_id = ?", (state["run_id"],))
            audit_id = f"RNW-{state['run_id']}-applied"
            claimed = conn.execute("UPDATE renewal_agreements SET status = 'applied', applied_at = ?, audit_event_id = ? "
                                   "WHERE run_id = ? AND status = 'confirmed_awaiting_effective'",
                                   (state["at"], audit_id, state["run_id"])).rowcount
            if claimed:                                 # exactly once, in the same transaction as the update
                before = store.row(conn, "SELECT seat_limit, active_seats, annual_cost, renewal_date FROM "
                                         "software_subscriptions WHERE subscription_id = ?", (a["subscription_id"],))
                # active_seats is deliberately not in this statement (AC-07).
                conn.execute("UPDATE software_subscriptions SET seat_limit = ?, annual_cost = ?, renewal_date = ? "
                             "WHERE subscription_id = ?",
                             (a["seat_limit"], a["annual_cost_usd"], a["term_end_date"], a["subscription_id"]))
                conn.execute("UPDATE contracts SET start_date = ?, end_date = ?, annual_cost = ? WHERE contract_id = ?",
                             (a["term_start_date"], a["term_end_date"], a["annual_cost_usd"], a["contract_id"]))
                store.audit(conn, audit_id, "subscription", a["subscription_id"], "renewal_applied", None, state["at"],
                            f"{state['run_id']} {a['confirmation_id']}: seat_limit {before['seat_limit']}->{a['seat_limit']}, "
                            f"annual_cost {before['annual_cost']}->{a['annual_cost_usd']}, term "
                            f"{a['term_start_date']}..{a['term_end_date']}; active_seats {before['active_seats']} unchanged")
            store.set_stage(conn, state["run_id"], "applied", "notifying", state["at"],
                            f"applied on {state['as_of']}: {a['seat_limit']} seats from {a['term_start_date']}")
        return {}

    def _notify(self, state: RunState) -> dict:
        with self._db() as conn:
            run = store.run(conn, state["run_id"])
            a = store.row(conn, "SELECT * FROM renewal_agreements WHERE run_id = ?", (state["run_id"],))
            contract = store.row(conn, "SELECT system_id FROM contracts WHERE contract_id = ?", (run["contract_id"],))
            system = store.row(conn, "SELECT system_name FROM systems WHERE system_id = ?", (contract["system_id"],))
            # Blocked access requests only (FR-11): onboarding tasks are Maya's workflow.
            blocked = store.rows(conn, "SELECT ar.request_id, e.employee_id, e.full_name, e.email FROM access_requests ar "
                                       "JOIN employees e ON e.employee_id = ar.employee_id WHERE ar.system_id = ? "
                                       "AND ar.status = 'blocked' ORDER BY ar.request_id", (contract["system_id"],))
            for b in blocked:
                # No pricing, and no claim that access was granted (AC-10).
                self.notifications.send(
                    conn, dedupe_key=f"{run['run_id']}:capacity:{b['employee_id']}", run_id=run["run_id"],
                    channel="email", kind="user_notification", recipient_id=b["employee_id"],
                    recipient=f"{b['full_name']} <{b['email']}>",
                    subject=f"{system['system_name']}: the seat limit that blocked your request has changed",
                    body=(f"Hello {b['full_name'].split()[0]},\n\nYour {system['system_name']} access request "
                          f"{b['request_id']} was blocked because the subscription had no free seat. From "
                          f"{a['term_start_date']} the subscription has {a['seat_limit']} seats, so that constraint "
                          "has changed.\n\nThis message does not give you access. Your request still goes through "
                          "the normal access approval, and you will hear from IT when it is decided."),
                    at=state["at"])
            store.set_stage(conn, run["run_id"], "completed", "done", state["at"],
                            f"applied; {len(blocked)} blocked requester(s) notified")
        return {}

    def _build(self) -> StateGraph:
        g = StateGraph(RunState)
        for name, fn in [("request_decision", self._request_decision), ("wait_internal", self._wait_internal),
                         ("record_event", self._record_event), ("escalate_internal", self._escalate_internal),
                         ("send_provider", self._send_provider), ("wait_reply", self._wait_reply),
                         ("assess_reply", self._assess_reply), ("escalate_reply", self._escalate_reply),
                         ("wait_effective", self._wait_effective), ("apply", self._apply), ("notify", self._notify)]:
            g.add_node(name, fn)
        g.add_edge(START, "request_decision")
        g.add_edge("request_decision", "wait_internal")
        g.add_edge("wait_internal", "record_event")
        g.add_conditional_edges("record_event", self._route_internal,
                                {"rejected": "escalate_internal", "waiting": "wait_internal", "ready": "send_provider"})
        g.add_edge("escalate_internal", "wait_internal")
        g.add_edge("send_provider", "wait_reply")
        g.add_edge("wait_reply", "assess_reply")
        g.add_conditional_edges("assess_reply", self._route_reply, {"recorded": "wait_effective", "human": "escalate_reply"})
        g.add_edge("escalate_reply", "wait_reply")
        g.add_conditional_edges("wait_effective", self._check_effective, {"due": "apply", "not_yet": "wait_effective"})
        g.add_edge("apply", "notify")
        g.add_edge("notify", END)
        return g

    # entry points --------------------------------------------------------------------

    def _cfg(self, run_id: str) -> dict:
        return {"configurable": {"thread_id": run_id}}

    def waiting_for(self, run_id: str) -> str | None:
        """What the paused run is waiting for, from the checkpointer (None: not paused / done)."""
        state = self.graph.get_state(self._cfg(run_id))
        for task in state.tasks:
            for it in task.interrupts:
                return it.value.get("waiting_for")
        return None

    def schedule(self, as_of: date) -> dict:
        """The scheduled trigger (a plain function; cron is not needed for it to count)."""
        at = f"{as_of.isoformat()}T06:00:00Z"
        with self._db() as conn:
            runs = store.rows(conn, "SELECT * FROM renewal_runs ORDER BY run_id")
        trace_id = next((r["trace_id"] for r in runs if r["trace_id"]), None) or self._new_trace_id()
        with self._span(f"schedule {as_of.isoformat()}", trace_id, {"as_of": as_of.isoformat()}) as span:
            applied = []
            for r in runs:                       # wake runs waiting for their effective date
                if self.waiting_for(r["run_id"]) == "effective_date":
                    self.graph.invoke(Command(resume={"as_of": as_of.isoformat(), "at": at}), self._cfg(r["run_id"]))
                    applied.append(r["run_id"])
            with self._db() as conn:
                cases = assess.scan(conn, as_of, self.converse)
            started = []
            for case in cases:
                facts = case["facts"]
                if not (case["action"] == "expand" and assess.capacity_pressure(facts)):
                    continue
                rid = run_id_for(facts)
                with self._db() as conn:
                    existing = store.row(conn, "SELECT run_id FROM renewal_runs WHERE contract_id = ?",
                                         (case["contract_id"],))
                    if existing:                 # create OR REUSE one run per contract
                        conn.execute("UPDATE renewal_cases SET run_id = ? WHERE contract_id = ? AND as_of = ?",
                                     (existing["run_id"], case["contract_id"], case["as_of"]))
                        continue
                    shown = {k: v for k, v in facts.items() if not k.startswith("_")}
                    rec = {**shown, "action": case["action"], "model_action": case["model_action"],
                           "rationale": case["rationale"], "uncertainty": case["uncertainty"]}
                    conn.execute("INSERT INTO renewal_runs (run_id, contract_id, stage, status, approver_id, "
                                 "proposed_scope_json, recommendation_json, trace_id, created_at, updated_at) "
                                 "VALUES (?,?,?,?,?,?,?,?,?,?)",
                                 (rid, case["contract_id"], "created", "waiting", facts["_approver_id"],
                                  store.dumps(assess.proposed_scope(facts, as_of)), store.dumps(rec), trace_id, at, at))
                    conn.execute("UPDATE renewal_cases SET run_id = ? WHERE contract_id = ? AND as_of = ?",
                                 (rid, case["contract_id"], case["as_of"]))
                self.graph.invoke({"run_id": rid, "contract_id": case["contract_id"], "at": at}, self._cfg(rid))
                started.append(rid)
            result = {"as_of": as_of.isoformat(), "cases": [
                {k: c[k] for k in ("contract_id", "vendor_name", "notice_deadline", "urgent", "notice_overdue",
                                   "expired", "model_action", "action", "owner", "next_action")} for c in cases],
                "runs_started": started, "runs_woken": applied}
            self._annotate(span, result)
        return result

    def event(self, event_id: str | None = None, event: dict | None = None) -> dict:
        """An inbound internal event (approval, Finance clearance, security review)."""
        e = event or self.notifications.event(event_id)
        rid = e["renewal_run_id"]
        with self._db() as conn:
            run = store.run(conn, rid)
            if run is None:
                return {"accepted": False, "event_id": e["event_id"], "reason": f"no renewal run {rid}"}
            duplicate = store.row(conn, "SELECT 1 AS x FROM renewal_events WHERE event_id = ?", (e["event_id"],)) is not None
        with self._span(f"event {e['event_id']}", run["trace_id"], e) as span:
            waiting = self.waiting_for(rid)
            if waiting != "internal_event":
                result = {"accepted": False, "event_id": e["event_id"], "duplicate": duplicate,
                          "reason": f"run {rid} is not waiting for internal events (stage {run['stage']})"}
            else:
                # Resumed even when the event id was seen: the write is idempotent and the gate
                # is recomputed from the database, so a crash between the event's write and
                # the checkpoint cannot leave the run stuck.
                self.graph.invoke(Command(resume={"event": e, "at": e["decided_at"]}), self._cfg(rid))
                result = {"accepted": True, "event_id": e["event_id"], "duplicate": duplicate}
            result.update(self._status_line(rid))
            self._annotate(span, result)
        return result

    def reply(self, fixture_id: str | None = None, seed: int | None = None, run_id: str | None = None,
              raw: str | None = None) -> dict:
        """Fetch one provider reply through the provider port and hand it to the waiting run."""
        if raw is None:
            fixture_id, raw = self.provider.fetch_reply(fixture_id=fixture_id, seed=seed)
        with self._db() as conn:
            if run_id is None:
                candidates = [r["run_id"] for r in store.rows(conn, "SELECT run_id FROM renewal_runs")
                              if self.waiting_for(r["run_id"]) == "provider_reply"]
                if not candidates:
                    return {"accepted": False, "reason": "no renewal run is waiting for a provider reply"}
                run_id = candidates[0]
            run = store.run(conn, run_id)
        with self._span(f"provider reply {fixture_id}", run["trace_id"], {"fixture_id": fixture_id}) as span:
            if self.waiting_for(run_id) != "provider_reply":
                result = {"accepted": False, "fixture_id": fixture_id,
                          "reason": f"run {run_id} is not waiting for a provider reply (stage {run['stage']})"}
            else:
                self.graph.invoke(Command(resume={"incoming": {"fixture_id": fixture_id, "raw": raw},
                                                  "at": run["updated_at"]}), self._cfg(run_id))
                with self._db() as conn:
                    r = store.row(conn, "SELECT outcome, reasons_json, extracted_json FROM renewal_replies "
                                        "WHERE message_id = ?", (reply.parse(raw)["message_id"],))
                result = {"accepted": True, "fixture_id": fixture_id, "outcome": r["outcome"],
                          "reasons": store.loads(r["reasons_json"]), "extracted": store.loads(r["extracted_json"])}
            result.update(self._status_line(run_id))
            self._annotate(span, result)
        return result

    def status(self, run_id: str | None = None) -> dict:
        snap = store.snapshot(self.db_path, run_id)
        for r in snap["runs"]:
            r["waiting_for"] = self.waiting_for(r["run_id"])
        return snap

    def _status_line(self, run_id: str) -> dict:
        with self._db() as conn:
            run = store.run(conn, run_id)
            sub = store.row(conn, "SELECT seat_limit, annual_cost FROM software_subscriptions WHERE contract_id = ?",
                            (run["contract_id"],))
        return {"run_id": run_id, "stage": run["stage"], "status": run["status"], "note": run["note"],
                "seat_limit": sub["seat_limit"], "annual_cost": sub["annual_cost"],
                "waiting_for": self.waiting_for(run_id)}

    # tracing -------------------------------------------------------------------------

    def _new_trace_id(self) -> str | None:
        if not self.trace:
            return None
        from langfuse import Langfuse
        return Langfuse.create_trace_id()

    @contextlib.contextmanager
    def _span(self, name: str, trace_id: str | None, inputs: Any):
        if not self.trace:
            yield None
            return
        from langfuse import propagate_attributes
        with propagate_attributes(trace_name=TRACE_NAME, tags=["novaops", "renewal"],
                                  metadata={"workflow": "renewal"}):
            with self._lf.start_as_current_observation(as_type="span", name=name, input=inputs,
                                                       trace_context={"trace_id": trace_id} if trace_id else None) as span:
                yield span
        self._lf.flush()

    @staticmethod
    def _annotate(span, result: dict) -> None:
        if span is not None:
            span.update(output=result, metadata={k: str(result.get(k)) for k in
                                                 ("stage", "status", "seat_limit", "outcome") if k in result})

    def _traced_converse(self, converse):
        lf = self._lf

        def wrapped(**kwargs):
            name = kwargs.get("tool_config", {}).get("toolChoice", {}).get("tool", {}).get("name", "converse")
            with lf.start_as_current_observation(as_type="generation", name=name, model=config.MODEL_ID,
                                                 input=kwargs["messages"]) as gen:
                response = converse(**kwargs)
                usage = response.get("usage") or {}
                gen.update(output=response["output"]["message"]["content"],
                           usage_details={"input": usage.get("inputTokens", 0), "output": usage.get("outputTokens", 0)})
                return response
        return wrapped


def reset(db_path: Path | None = None, checkpoint_db: Path | None = None) -> None:
    """Reseed the NovaOps database and forget every renewal run (§13: reseed per case)."""
    from server import db
    db.reset(db_path)
    cp = Path(checkpoint_db or config.RENEWAL_CHECKPOINT_DB)
    for suffix in ("", "-wal", "-shm"):
        p = cp.with_name(cp.name + suffix)
        if p.exists():
            p.unlink()
