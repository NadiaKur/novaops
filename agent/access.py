"""AccessDecision: the Webex return contract (PROJECT-DESCRIPTION §6.5, §9).

Three lists that must not blur into each other:

  observed_facts          what the records and documents say, each with a citation
                          a tool actually returned (uncited facts are dropped, counted);
  actions_taken           what THIS system did, written by CODE from the records it
                          created or reused - never by the model;
  recommended_next_steps  what a person should do next.

The model proposes the facts, the blocker and the next steps. Code decides the rest:
the actions, the status, and that nothing anywhere says access was granted (a proposal
that does is reported as a problem and the sentence is dropped). The answer text is
rendered FROM the validated object, so prose and record cannot disagree.
"""

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

# "access was granted", "granted you access", "you now have access", "has been provisioned"
GRANT_CLAIM = re.compile(
    r"\b(access\s+(?:has\s+been|was|is\s+now|is)\s+granted|granted\s+(?:you\s+|her\s+|him\s+|them\s+)?"
    r"(?:access|a\s+seat|a\s+licen[cs]e)|(?:you|she|he|they)\s+(?:now\s+)?ha(?:ve|s)\s+(?:been\s+given\s+)?"
    r"(?:access|a\s+seat|a\s+licen[cs]e)\s+now|has\s+been\s+provisioned|licen[cs]e\s+(?:has\s+been|was)\s+assigned)",
    re.I)


def claims_access_granted(text: str) -> bool:
    """True if `text` states that access was granted. Negations ('no access has been
    granted', 'not granted') are not claims."""
    for m in GRANT_CLAIM.finditer(text or ""):
        before = text[max(0, m.start() - 25):m.start()].lower()
        if not re.search(r"\b(no|not|never|nothing|hasn't|has not|without)\b", before + m.group(0).lower()):
            return True
    return False


class Fact(BaseModel):
    text: str = Field(description="One observed fact, e.g. 'Webex has 42 active seats against a 40-seat limit.'")
    citations: list[str] = Field(description="Exact `citation` values from tool results supporting it.")


class AccessDecisionProposal(BaseModel):
    """What the model is asked for."""

    employee_id: str = Field(description="Who the access is for, e.g. E010.")
    system: str = Field(description="e.g. Webex.")
    eligible: bool | None = Field(default=None, description="Eligible by role/department per the evidence; null if unknown.")
    observed_facts: list[Fact]
    blocking_reason: str | None = Field(default=None, description="What prevents access right now, from the evidence. Null if nothing does.")
    recommended_next_steps: list[str] = Field(description="Concrete next steps for people, e.g. 'IT Manager (E006) decides AP001'.")


class AccessDecision(BaseModel):
    """What the workflow returns."""

    employee_id: str
    system: str
    eligible: bool | None = None
    observed_facts: list[Fact]
    actions_taken: list[str]
    recommended_next_steps: list[str]
    blocking_reason: str | None = None
    status: Literal["completed", "pending_approval", "blocked", "needs_human"]
    access_granted: Literal[False] = False      # by construction: this workflow cannot grant access
    approval_id: str | None = None
    access_request_id: str | None = None
    dropped_uncited_facts: list[str] = []
    problems: list[str] = []


DECISION_PROMPT = (
    "Summarize an IT access case as an access decision, from the evidence below ONLY.\n"
    "- observed_facts: what the records and documents say (eligibility, seat counts and limit, "
    "existing tickets and access requests and their status, approvals and who decides them, "
    "what the policy or KB says to do). Each fact copies the exact `citation` values that "
    "support it. No citation, no fact.\n"
    "- blocking_reason: what prevents access now (e.g. the seat limit), or null.\n"
    "- recommended_next_steps: who should do what next.\n"
    "- Do NOT describe actions taken; the application records those. Never say access was "
    "granted, provisioned or assigned: this workflow cannot grant access."
)


def actions_from(approval: dict | None, write_results: list[dict], handoff: dict | None) -> list[str]:
    """The actions list, from the records themselves. Reuse is reported as reuse."""
    actions = []
    if handoff:
        actions.append(f"Handoff {handoff['handoff_id']} received for {handoff['system']} access for "
                       f"{handoff['subject_employee_id']}" + (" (already received earlier; not duplicated)"
                                                              if handoff.get("reused") else ""))
    if approval:
        ap, ar = approval.get("approval") or {}, approval.get("access_request")
        if ar:
            actions.append(f"Reused existing access request {ar['request_id']} (status {ar['status']}); "
                           "no new request was created")
        if approval.get("created"):
            actions.append(f"Filed approval request {ap['approval_id']} with approver {ap['approver_id']} "
                           f"(status {ap['status']})")
        else:
            actions.append(f"Reused existing approval {ap['approval_id']} with approver {ap['approver_id']} "
                           f"(status {ap['status']}); no new approval was filed")
    for w in write_results:
        if "access_request" in w and w.get("access_request"):
            ar = w["access_request"]
            verb = "Created" if w.get("created") else "Reused existing"
            actions.append(f"{verb} access request {ar['request_id']} (status {ar['status']})")
        elif "ticket" in w and w.get("ticket"):
            t = w["ticket"]
            verb = "Opened ticket" if w.get("created") else "Reused existing ticket"
            actions.append(f"{verb} {t['ticket_id']} (status {t['status']})")
        elif w.get("refused"):
            actions.append(f"A write was refused: {w['refused']}")
    return actions or ["None. Nothing was filed, created or changed."]


def validate(proposal: AccessDecisionProposal, verified: set[str], approval: dict | None,
             write_results: list[dict], handoff: dict | None) -> AccessDecision:
    kept, dropped, problems = [], [], []
    for fact in proposal.observed_facts:
        if claims_access_granted(fact.text):
            problems.append(f"dropped a fact that claimed access was granted: {fact.text!r}")
            continue
        good = [c for c in fact.citations if c in verified]
        if good:
            kept.append(Fact(text=fact.text, citations=good))
        else:
            dropped.append(fact.text)
    steps = [s for s in proposal.recommended_next_steps if not claims_access_granted(s)]
    if len(steps) < len(proposal.recommended_next_steps):
        problems.append("dropped a next step that claimed access was granted")
    blocking = proposal.blocking_reason
    if blocking and claims_access_granted(blocking):
        problems.append("blocking reason claimed access was granted")
        blocking = None

    ap = (approval or {}).get("approval") or {}
    request_id = ((approval or {}).get("access_request") or {}).get("request_id")
    for w in write_results:
        request_id = (w.get("access_request") or {}).get("request_id", request_id)
    if not kept:
        status = "needs_human"
    elif ap and ap.get("status") in ("needed", "pending"):
        status = "pending_approval"
    elif blocking:
        status = "blocked"
    else:
        status = "completed"
    return AccessDecision(
        employee_id=proposal.employee_id.strip().upper(), system=proposal.system.strip(),
        eligible=proposal.eligible, observed_facts=kept,
        actions_taken=actions_from(approval, write_results, handoff),
        recommended_next_steps=steps, blocking_reason=blocking, status=status,
        approval_id=ap.get("approval_id"), access_request_id=request_id,
        dropped_uncited_facts=dropped, problems=problems)


def render(d: AccessDecision) -> str:
    def cites(cs):
        return "".join(f"[{c}]" for c in cs)

    label = {"pending_approval": "pending approval", "needs_human": "needs a person"}.get(d.status, d.status)
    lines = [f"**Access decision: {d.system} for {d.employee_id}.** Status: **{label}**. "
             "No access has been granted.", ""]
    if d.blocking_reason:
        lines += [f"**Blocked by:** {d.blocking_reason}", ""]
    lines.append("**What the records show**")
    lines += [f"- {f.text} {cites(f.citations)}" for f in d.observed_facts] or ["- (nothing citable)"]
    lines += ["", "**What I did**"] + [f"- {a}" for a in d.actions_taken]
    if d.recommended_next_steps:
        lines += ["", "**Next steps**"] + [f"- {s}" for s in d.recommended_next_steps]
    if d.dropped_uncited_facts:
        lines += ["", f"_Left out {len(d.dropped_uncited_facts)} statement(s) no record supported._"]
    return "\n".join(lines)


def write_results(tool_messages: list) -> list[dict]:
    """Parse this turn's write-tool results (created / reused / refused)."""
    out = []
    for m in tool_messages:
        text = m.content if isinstance(m.content, str) else "".join(
            b.get("text", "") for b in m.content if isinstance(b, dict))
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            data = None
        if isinstance(data, dict):
            out.append(data)
        elif "Refused:" in text:
            out.append({"refused": text.split("Refused:", 1)[1].strip()[:300]})
    return out
