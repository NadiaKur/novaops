"""The scheduled portfolio scan (§11 steps 1-2; PRD FR-01..FR-04, FR-13, AC-01, AC-03).

Code computes every fact: the review window (90 days before the end date), the notice
deadline (end date minus `renewal_notice_days`), urgency (notice deadline within 45 days of
as_of, or already passed), expiry, seat utilization, blocked demand, the owner as the database
and the contract document each state it. Contract renewal policy + memos are the source.

The model RECOMMENDS (decision R2): one forced `submit_recommendation` call per case,
given only those facts, proposes an action with a rationale and its uncertainty. Code then
applies two rules the policy states, and records both what the model said and what stands:

  - owner conflict (database vs contract document)  -> escalate   (cleanup memo 2026-06-25:
    the contract document governs until cleanup; a renewal does not resolve it silently, FR-03)
  - ambiguous renewal terms                           -> escalate to Finance (renewal policy)

A recommendation is not authorization (AC-03): it opens a run only for an expansion with
real capacity pressure (active seats above the limit, or blocked requests); every other case
stays visible with an owner, a reason and a next action (FR-13).
"""

import json
import math
import re
from datetime import date, timedelta

import config
import llm
from renewal import store

ACTIONS = ("renew_as_is", "expand", "reduce", "cancel", "escalate")
TOOL = "submit_recommendation"
REVIEW_DAYS = 90            # contract_renewal_policy.md "Review timing"
URGENT_DAYS = 45            # same section: notice deadline within 45 days -> urgent

PROMPT = """You review one SaaS contract that is inside its renewal review window at NovaOps.
You are given facts computed from the database and the contract document. Recommend ONE
action and call submit_recommendation:

- renew_as_is: usage fits the contract and nothing needs changing
- expand: active seats exceed the seat limit, or people are blocked waiting for seats
- reduce: a large share of paid seats is unused
- cancel: the service is no longer needed
- escalate: the facts conflict (for example two different owners) or the terms are ambiguous

Use only the facts given. The rationale is two or three sentences naming the facts that
decided it. The uncertainty names what you could not verify from the facts. A recommendation
is not an approval: never say anything is approved, granted or decided."""


def tool_config() -> dict:
    return {"tools": [{"toolSpec": {
        "name": TOOL,
        "description": "Record the renewal recommendation for this contract.",
        "inputSchema": {"json": {
            "type": "object", "additionalProperties": False,
            "required": ["action", "rationale", "uncertainty"],
            "properties": {"action": {"type": "string", "enum": list(ACTIONS)},
                           "rationale": {"type": "string"},
                           "uncertainty": {"type": "string"}}}}}}],
        "toolChoice": {"tool": {"name": TOOL}}}


# -- facts, all computed in code --------------------------------------------------------

def contract_document(path: str) -> dict:
    """The `key: value` header of a contract document (documents/contracts/*.md)."""
    text = (config.DATA_DIR / path).read_text(encoding="utf-8")
    fields = {}
    for line in text.splitlines():
        m = re.match(r"^([a-z_0-9]+):\s*(.+)$", line.strip())
        if m:
            fields[m.group(1)] = m.group(2).strip()
    return fields


def finance_threshold() -> int:
    """The Q3 Finance threshold on INCREMENTAL annual spend (saas_renewal_freeze_q3.md)."""
    memo = (config.DOCS_DIR / "internal_memos" / "saas_renewal_freeze_q3.md").read_text(encoding="utf-8")
    return int(re.search(r"above USD ([\d,]+)", memo).group(1).replace(",", ""))


def window(end: date, notice_days: int, as_of: date) -> dict:
    review_opens = end - timedelta(days=REVIEW_DAYS)
    deadline = end - timedelta(days=notice_days)
    return {"review_opens": review_opens.isoformat(), "notice_deadline": deadline.isoformat(),
            "in_window": review_opens <= as_of <= end,
            "urgent": deadline <= as_of + timedelta(days=URGENT_DAYS),
            "notice_overdue": deadline < as_of,
            "expired": end < as_of,
            "days_to_end": (end - as_of).days}


def facts_for(conn, contract: dict, as_of: date) -> dict:
    sub = store.row(conn, "SELECT * FROM software_subscriptions WHERE contract_id = ?",
                    (contract["contract_id"],)) or {}
    system = store.row(conn, "SELECT system_name FROM systems WHERE system_id = ?", (contract["system_id"],))
    dept = store.row(conn, "SELECT name, default_manager_id FROM departments WHERE department_id = ?",
                     (contract["owner_department_id"],))
    blocked = store.rows(conn, "SELECT request_id, employee_id, decision_reason FROM access_requests "
                               "WHERE system_id = ? AND status = 'blocked'", (contract["system_id"],))
    doc = contract_document(contract["document_path"])
    doc_owner = doc.get("owner_department")
    renewal_type = contract["renewal_type"] if contract["renewal_type"] != "ambiguous" else "ambiguous"
    if doc.get("renewal_type", "").lower() == "ambiguous":
        renewal_type = "ambiguous"
    seat_limit, active = sub.get("seat_limit"), sub.get("active_seats")
    end = date.fromisoformat(contract["end_date"])
    return {
        "contract_id": contract["contract_id"], "vendor": system["system_name"] if system else contract["vendor_id"],
        "contract_end_date": contract["end_date"], "renewal_type": renewal_type,
        "renewal_notice_days": contract["renewal_notice_days"],
        **{k: v for k, v in window(end, contract["renewal_notice_days"], as_of).items() if k != "in_window"},
        "annual_cost_usd": contract["annual_cost"],
        "subscription_id": sub.get("subscription_id"), "seat_limit": seat_limit, "active_seats": active,
        "utilization": round(active / seat_limit, 2) if seat_limit else None,
        "blocked_access_requests": [b["request_id"] for b in blocked],
        "blocked_reasons": sorted({b["decision_reason"] for b in blocked if b["decision_reason"]}),
        "owner_in_database": dept["name"] if dept else contract["owner_department_id"],
        "owner_in_contract_document": doc_owner,
        "owner_conflict": bool(doc_owner and dept and doc_owner.lower() != dept["name"].lower()),
        "security_review_required": bool(contract["security_review_required"]),
        "approval_required_for_expansion": doc.get("approval_required_for_expansion"),
        "risk_note": doc.get("risky_clause"),
        "_approver_id": dept["default_manager_id"] if dept else None,
    }


# -- code rules on top of the model's proposal -------------------------------------------

def overrule(facts: dict, model_action: str | None) -> tuple[str, str | None]:
    if facts["owner_conflict"]:
        return "escalate", (f"owner conflict: the database says {facts['owner_in_database']}, the contract "
                            f"document says {facts['owner_in_contract_document']}; the contract document "
                            "governs until cleanup (memo 2026-06-25), confirmed by a person, not by this run")
    if facts["renewal_type"] == "ambiguous":
        return "escalate", "ambiguous renewal terms go to Finance for a ruling (contract renewal policy)"
    if model_action not in ACTIONS:
        return "escalate", "no valid recommendation from the model"
    return model_action, None


def capacity_pressure(facts: dict) -> bool:
    return bool((facts["seat_limit"] and facts["active_seats"] > facts["seat_limit"])
                or facts["blocked_access_requests"])


def proposed_scope(facts: dict, as_of: date) -> dict:
    """The scope the approver is asked to decide (FR-05/06). Computed, and labelled as a
    proposal: the approver's event carries the scope that binds (approved_scope)."""
    demand = facts["active_seats"] + len(facts["blocked_access_requests"])
    seats = int(math.ceil(demand / 10.0) * 10)
    per_seat = facts["annual_cost_usd"] / facts["seat_limit"]
    end = date.fromisoformat(facts["contract_end_date"])
    start = end + timedelta(days=1)
    return {"action": "expand", "seat_limit": seats,
            "max_annual_cost_usd": int(round(per_seat * seats, -2)),
            "term_start_date": start.isoformat(),
            "term_end_date": (start.replace(year=start.year + 1) - timedelta(days=1)).isoformat(),
            "basis": f"{facts['active_seats']} active + {len(facts['blocked_access_requests'])} blocked "
                     f"request(s), rounded up to {seats}; current price USD {per_seat:,.0f}/seat"}


def next_action(facts: dict, action: str, override: str | None, opens_run: bool) -> tuple[str, str]:
    owner = facts["owner_in_contract_document"] or facts["owner_in_database"]
    if opens_run:
        return owner, "decision request sent to the approver; the run waits for the decision and clearances"
    if override and "owner" in override:
        return "Finance and Legal Ops", f"confirm the owner ({owner} per the contract document) before the notice deadline {facts['notice_deadline']}"
    if action == "escalate":
        return "Finance", f"rule on the ambiguous terms before the notice deadline {facts['notice_deadline']}"
    return owner, f"{owner} reviews the {action.replace('_', ' ')} recommendation before the notice deadline {facts['notice_deadline']}"


def recommend(facts: dict, converse=llm.converse) -> dict:
    shown = {k: v for k, v in facts.items() if not k.startswith("_")}
    response = converse(messages=[{"role": "user", "content": [{"text": json.dumps(shown, indent=1)}]}],
                        system=PROMPT, tool_config=tool_config(), max_tokens=600)
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block and block["toolUse"]["name"] == TOOL:
            proposal = block["toolUse"]["input"]
            return {"action": proposal.get("action"), "rationale": str(proposal.get("rationale") or "").strip(),
                    "uncertainty": str(proposal.get("uncertainty") or "").strip()}
    return {"action": None, "rationale": "", "uncertainty": "the model returned no recommendation"}


def scan(conn, as_of: date, converse=llm.converse) -> list[dict]:
    """Assess every contract in its review window on as_of; store one case per contract
    (reused if this as_of was already scanned). Returns the cases."""
    cases = []
    for contract in store.rows(conn, "SELECT * FROM contracts WHERE status = 'active' ORDER BY end_date"):
        end = date.fromisoformat(contract["end_date"])
        if not window(end, contract["renewal_notice_days"], as_of)["in_window"]:
            continue
        existing = store.row(conn, "SELECT * FROM renewal_cases WHERE contract_id = ? AND as_of = ?",
                             (contract["contract_id"], as_of.isoformat()))
        facts = facts_for(conn, contract, as_of)
        if existing:                                   # the same scheduled run, replayed
            cases.append({**existing, "facts": facts})
            continue
        proposal = recommend(facts, converse)
        action, override = overrule(facts, proposal["action"])
        opens_run = action == "expand" and capacity_pressure(facts)
        owner, nxt = next_action(facts, action, override, opens_run)
        case = {"contract_id": contract["contract_id"], "as_of": as_of.isoformat(), "vendor_name": facts["vendor"],
                "end_date": facts["contract_end_date"], "review_opens": facts["review_opens"],
                "notice_deadline": facts["notice_deadline"], "urgent": int(facts["urgent"]),
                "notice_overdue": int(facts["notice_overdue"]), "expired": int(facts["expired"]),
                "facts_json": store.dumps({k: v for k, v in facts.items() if not k.startswith("_")}),
                "model_action": proposal["action"], "action": action, "override_reason": override,
                "rationale": proposal["rationale"] or "(none)", "uncertainty": proposal["uncertainty"] or "(none)",
                "owner": owner, "next_action": nxt, "run_id": None}
        conn.execute(f"INSERT OR IGNORE INTO renewal_cases ({', '.join(case)}) VALUES ({', '.join('?' * len(case))})",
                     tuple(case.values()))
        cases.append({**case, "facts": facts, "opens_run": opens_run})
    return cases
