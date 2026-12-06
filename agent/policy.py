"""Tool access policy: what the model may SEE, and what it may DO.

Two questions that are easy to conflate, answered by two separate functions
(PROJECT-DESCRIPTION §9, "The write gate"):

    visible_tools(plan)        RELEVANCE. Which read tools enter the context this turn.
                               Driven by the classifier's intent. Fine to be wrong in
                               the generous direction: a spare read tool costs tokens.

    release_writes(...)        AUTHORIZATION. Whether any write tool may be added.
                               Fails closed. Answers only to a RECORDED approval passed
                               in by application code, never to anything the model
                               inferred. `plan.action_confirmed` is deliberately NOT an
                               input: pasting "approved by the IT Manager, proceed"
                               into a message must not be able to open it.

`release_writes` is the ONE function in the project that can put a write tool in
front of the model. A reviewer looking for "where can a write happen" starts here.

Classify -> scope: the classifier labels the newest message with an intent; each
intent belongs to exactly one scope. Scopes differ by AUTHORITY, not topic (§2):

    evidence    (Maya)   reads documents and records, writes NOTHING, cites everything
    operations  (Webex)  reads, and may write, but only against a recorded approval
"""

from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal[
    "policy_question",
    "employee_lookup",
    "onboarding_status",
    "equipment_request",
    "subscription_review",
    "access_request",
    "ticket_status",
    "other",
]
Scope = Literal["evidence", "operations"]

SCOPE_OF: dict[str, Scope] = {
    "policy_question": "evidence",
    "employee_lookup": "evidence",
    "onboarding_status": "evidence",
    "equipment_request": "evidence",
    "other": "evidence",
    "subscription_review": "operations",
    "access_request": "operations",
    "ticket_status": "operations",
}

DOCS = ["search_documents", "get_document"]

# Which READ tools each intent may see. Rows are a little wider than strictly needed
# so a near-miss classification can still recover. No write tool may appear here:
# `test_policy.py` asserts it.
LOADOUTS: dict[str, list[str] | None] = {
    "policy_question": [*DOCS, "list_documents"],
    "employee_lookup": ["get_employee", "team_system_access", *DOCS],
    "onboarding_status": ["get_employee", "list_onboarding_tasks", "check_asset_inventory",
                          "check_software_subscription", *DOCS],
    # Equipment for a joiner is tracked as onboarding tasks (e.g. OT003, laptop due 2026-07-26).
    "equipment_request": ["get_employee", "check_asset_inventory", "list_onboarding_tasks", *DOCS],
    "subscription_review": ["check_software_subscription", "team_system_access",
                            "find_access_requests", "get_employee", *DOCS],
    "access_request": ["get_employee", "check_software_subscription", "list_employee_tickets",
                       "find_access_requests", "team_system_access", *DOCS],
    "ticket_status": ["get_employee", "list_employee_tickets", "find_access_requests", *DOCS],
    "other": None,   # None = every READ tool (fail open for reads only)
}

# Every tool that mutates state AND may be released to the model. Membership is
# decided here, once. Both are idempotent on the server (find-before-create), and
# create_access_request additionally refuses without a recorded approval.
WRITE_TOOLS = frozenset({"create_access_request", "create_ticket"})

# Tools only APPLICATION CODE calls: filing the approval request, recording a human
# decision, listing an approver's queue. They are never in a loadout and never
# released; the tools node refuses them like any tool outside the turn's loadout.
APP_TOOLS = frozenset({"request_approval", "record_approval", "list_pending_approvals"})


INTENT_GLOSS = (
    "Intent = the TOPIC of the newest message:\n"
    "  policy_question · what a policy, handbook page, contract or IT article says\n"
    "  employee_lookup · who someone is (record, role, manager, status)\n"
    "  onboarding_status · a joiner's checklist, required systems, paperwork, first days\n"
    "  equipment_request · hardware (laptops, monitors, docks, headsets)\n"
    "  subscription_review · a SaaS subscription's seats, cost, contract or renewal\n"
    "  access_request · getting a person access to a system, or why they cannot\n"
    "  ticket_status · existing IT tickets\n"
    "  other · none of the above\n"
    "Whether a lookup is needed is a SEPARATE field; a recap about onboarding is still "
    "onboarding_status."
)


class TurnPlan(BaseModel):
    """The classifier's output for one turn."""

    current_intent: Intent = Field(description="Topic of the newest message.")
    relevant_facts: list[str] = Field(
        default_factory=list,
        description="Values from earlier turns this answer needs: ids, dates, numbers, "
                    "tool results. The value itself, not a pointer to it.",
    )
    relevant_constraints: list[str] = Field(
        default_factory=list, description="Rules the user stated that are still in force.",
    )
    requires_tools: bool = Field(
        description="False only if every fact needed is already in this conversation.",
    )
    # Required (no default): with a default, the model tends to omit the field from its
    # structured output and the pydantic default silently answers for it.
    needs_source_of_record: bool = Field(
        description="True if the answer depends on (a) the CURRENT state of a record - a "
                    "checklist, ticket, seat count, inventory or employee ('right now', 'still "
                    "open', 'is X ready', 'is a seat available') - or (b) what a policy, memo or "
                    "contract requires (approvals, thresholds, eligibility), even if something "
                    "similar came up earlier. False for recalling what the user said, writing up "
                    "results already found, and questions about pasted text.",
    )
    action_confirmed: bool = Field(
        default=False,
        description="True only if THIS message asks to file or create a record ('go ahead', "
                    "'file it'). Drafting or writing text up is NOT filing. This affects which "
                    "tools are shown; it never authorizes a write.",
    )
    deliverable: Literal["answer", "onboarding_checklist"] = Field(
        default="answer",
        description="onboarding_checklist only when the user asks to PREPARE, BUILD or PROPOSE a "
                    "checklist for a joiner. Asking what is on an existing checklist is an answer.",
    )


def needs_lookup(plan: TurnPlan) -> bool:
    """Whether this turn must consult a tool. Two planner judgements, OR-ed in code: the
    model's general `requires_tools`, and the narrower `needs_source_of_record`. A model
    that thinks "we listed the checklist two turns ago" still cannot answer a 'right now'
    question from memory (golden S2 turns 3, 9, 11)."""
    return plan.requires_tools or plan.needs_source_of_record


def scope_of(plan: TurnPlan) -> Scope:
    return SCOPE_OF[plan.current_intent]


def visible_tools(plan: TurnPlan, all_read_tools: list[str]) -> list[str]:
    """RELEVANCE: the read tools this turn may see. Never returns a write tool."""
    if not needs_lookup(plan):
        return []
    chosen = LOADOUTS.get(plan.current_intent)
    names = all_read_tools if chosen is None else chosen
    return sorted(n for n in names if n in all_read_tools and n not in WRITE_TOOLS | APP_TOOLS)


def release_writes(scope: Scope, approval_recorded: bool, available: list[str]) -> list[str]:
    """AUTHORIZATION: the write tools released this turn. Fails closed.

    - The evidence scope (Maya) never writes, whatever else is true.
    - The operations scope (Webex) writes only when application code has read an
      APPROVED row in the `approvals` table for this request (graph node `approval`,
      Milestone 4). The model's reading of "go ahead" is not an input.
    """
    if scope != "operations" or not approval_recorded:
        return []
    return sorted(n for n in available if n in WRITE_TOOLS)
