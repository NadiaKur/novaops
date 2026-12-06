"""The Maya -> Webex handoff (PROJECT-DESCRIPTION §6.5).

When a caller explicitly asks to ACT ("go ahead and file the Webex access request"),
the agent does not write. It emits a typed handoff that the Webex workflow consumes
(Milestone 4) and reports it as pending. Maya proposes; she never files.

The model proposes who and what. Code decides whether that is good enough:
  - the subject must be the caller, or an employee a tool in this thread actually looked up
    (their `db:employees/<id>` citation was returned), so the model cannot hand off
    a request for someone nobody checked;
  - the handoff id is derived from (thread, subject, system), so asking twice in the
    same conversation yields the SAME handoff, not a second one (idempotency, §6.6).
"""

import hashlib
from typing import Literal

from pydantic import BaseModel, Field


class HandoffProposal(BaseModel):
    subject_employee_id: str = Field(description="Who the access is for, e.g. E001.")
    system: str = Field(description="The system requested, e.g. Webex.")
    justification: str = Field(description="One sentence, from the conversation.")


class AccessRequestHandoff(BaseModel):
    handoff_id: str
    subject_employee_id: str
    system: str
    justification: str
    source_thread_id: str
    requested_by: str | None
    status: Literal["pending_approval"] = "pending_approval"


HANDOFF_PROMPT = (
    "The user has asked to file an access request. From the conversation, extract who it is "
    "for (their employee id as it appeared in a lookup), which system, and a one-sentence "
    "justification from what was said. Do not invent an employee id."
)


def handoff_id(thread_id: str, subject: str, system: str) -> str:
    key = f"{thread_id}|{subject.strip().upper()}|{system.strip().lower()}"
    return "HO-" + hashlib.sha256(key.encode()).hexdigest()[:10]


def validate(proposal: HandoffProposal, thread_id: str, requested_by: str | None,
             verified_citations: set[str]) -> tuple[AccessRequestHandoff | None, str | None]:
    """(handoff, None) or (None, the reason it could not be created)."""
    subject = proposal.subject_employee_id.strip().upper()
    # The caller's own id is application input (authenticated, never inferred), so a request
    # for oneself needs no lookup. Anyone else must have been looked up in this thread.
    is_caller = requested_by is not None and subject == requested_by.strip().upper()
    if not is_caller and f"db:employees/{subject}" not in verified_citations:
        return None, (f"employee {subject!r} was not looked up in this conversation, so the "
                      "request cannot be handed off yet")
    system = proposal.system.strip()
    if not system:
        return None, "no system was named"
    return AccessRequestHandoff(
        handoff_id=handoff_id(thread_id, subject, system), subject_employee_id=subject,
        system=system, justification=proposal.justification.strip(),
        source_thread_id=thread_id, requested_by=requested_by), None
