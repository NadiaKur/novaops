"""OnboardingChecklist: Maya's typed return contract (PROJECT-DESCRIPTION §6.5, §8).

The model PROPOSES a checklist from the evidence the turn gathered. Code then decides
what is returned:

  - every item must carry at least one citation that a tool in this thread actually
    returned; an item with none is dropped and counted, never passed through;
  - a blocked item must say why; one that does not is reported, not invented for;
  - the overall status is computed, not proposed: `blocked` if any item is blocked,
    otherwise `completed`.

The answer text for the turn is rendered FROM the validated object, so the prose and
the typed result cannot disagree.
"""

from typing import Literal

from pydantic import BaseModel, Field

ItemStatus = Literal["done", "in_progress", "planned", "pending", "blocked", "not_started"]


class ChecklistItem(BaseModel):
    name: str = Field(description="Short name, e.g. 'Webex license' or 'MacBook Pro 14'.")
    category: Literal["system", "equipment", "policy_acknowledgement", "task"]
    status: ItemStatus
    citations: list[str] = Field(description="Exact `citation` values from tool results that "
                                             "support this item. At least one.")
    blocked_reason: str | None = Field(default=None,
                                       description="Required when status is blocked: why, from the evidence.")
    owner: str | None = Field(default=None, description="Who acts on it, if the evidence says.")


class ChecklistProposal(BaseModel):
    """What the model is asked for."""

    employee_id: str = Field(description="The joiner's employee id, e.g. E001.")
    employee_name: str
    start_date: str | None = Field(default=None, description="YYYY-MM-DD if known.")
    items: list[ChecklistItem]


class OnboardingChecklist(BaseModel):
    """What the workflow returns."""

    employee_id: str
    employee_name: str
    start_date: str | None
    items: list[ChecklistItem]
    status: Literal["completed", "blocked", "needs_human"]
    blocked: list[str] = []
    dropped_uncited_items: list[str] = []
    problems: list[str] = []


CHECKLIST_PROMPT = (
    "Build an onboarding checklist for the joiner from the evidence below ONLY: required "
    "systems, equipment, and policy acknowledgements, plus open onboarding tasks.\n"
    "- One item per system, piece of equipment, acknowledgement or task.\n"
    "- `citations`: copy the exact `citation` values from the evidence (documents/... or db:...). "
    "Every item needs at least one. Do not invent citations.\n"
    "- status comes from the records (an onboarding task's status, an asset's status). If a "
    "system's seats are at or over the contract limit, the item is blocked and blocked_reason "
    "says so with the numbers.\n"
    "- Never mark anything done unless a record says it is."
)


def validate(proposal: ChecklistProposal, verified_citations: set[str]) -> OnboardingChecklist:
    items, dropped, problems = [], [], []
    for item in proposal.items:
        good = [c for c in item.citations if c in verified_citations]
        bad = [c for c in item.citations if c not in verified_citations]
        if bad:
            problems.append(f"{item.name}: dropped unverified citation(s) {bad}")
        if not good:
            dropped.append(item.name)
            continue
        if item.status == "blocked" and not (item.blocked_reason or "").strip():
            problems.append(f"{item.name}: blocked without a stated reason")
        items.append(item.model_copy(update={"citations": good}))

    blocked = [i.name for i in items if i.status == "blocked"]
    if not items:
        status = "needs_human"
        problems.append("no item could be supported by a verified citation")
    else:
        status = "blocked" if blocked else "completed"
    return OnboardingChecklist(
        employee_id=proposal.employee_id, employee_name=proposal.employee_name,
        start_date=proposal.start_date, items=items, status=status, blocked=blocked,
        dropped_uncited_items=dropped, problems=problems)


def render(checklist: OnboardingChecklist) -> str:
    """The turn's answer, rendered from the validated object."""
    head = f"Onboarding checklist for {checklist.employee_name} ({checklist.employee_id})"
    if checklist.start_date:
        head += f", starting {checklist.start_date}"
    lines = [f"**{head}**. Proposed, nothing has been filed. Status: **{checklist.status}**.", ""]
    for item in checklist.items:
        reason = f": {item.blocked_reason}" if item.status == "blocked" and item.blocked_reason else ""
        owner = f" (owner: {item.owner})" if item.owner else ""
        cites = "".join(f"[{c}]" for c in item.citations)
        lines.append(f"- **{item.name}** ({item.category}): {item.status}{reason}{owner} {cites}")
    if checklist.blocked:
        lines += ["", f"Blocked: {', '.join(checklist.blocked)}."]
    if checklist.dropped_uncited_items:
        lines += ["", "Left out because no source supported them: "
                  + ", ".join(checklist.dropped_uncited_items) + "."]
    return "\n".join(lines)
