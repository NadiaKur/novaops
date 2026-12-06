"""What each model call actually sees.

Lesson 10's context policy (as hardened in Lessons 12 and 14):

    planner_messages    -> the classifier: durable memory + recent turns + newest message
    distiller_messages  -> the memory writer: old memory + what it has not yet seen
    answer_messages     -> the answering model: system prompt + this turn's plan + a
                           short verbatim window (older tool traffic stripped)

Project additions: the caller (application input, never inferred) and the pinned
date are stated in every system prompt, and the answer prompt carries the citation
and truthfulness rules.
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

import config
from agent.policy import INTENT_GLOSS, TurnPlan

KEEP_VERBATIM_TURNS = 2
DISTIL_AFTER_MESSAGES = 12
DISTIL_AFTER_TOKENS = 2500


# --- message helpers -------------------------------------------------------------

def message_text(message) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content).strip()
    return str(content)


def recent_turns(messages: list, keep: int = 2) -> list:
    """Slice back to the start of the Nth-most-recent user message."""
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if not starts:
        return list(messages)
    return list(messages[starts[-keep] if len(starts) >= keep else starts[0]:])


def conversation_window(messages: list, keep: int = KEEP_VERBATIM_TURNS) -> list:
    """Recent prose, with tool traffic removed from all but the current turn."""
    window = recent_turns(messages, keep)
    current = recent_turns(messages, 1)
    older = window[: len(window) - len(current)]
    kept = [m for m in older
            if not isinstance(m, ToolMessage) and not (getattr(m, "tool_calls", None) or [])]
    return kept + current


def render_transcript(messages: list, tool_chars: int = 800) -> str:
    lines = []
    for m in messages:
        role = m.__class__.__name__.replace("Message", "").lower()
        text = message_text(m)
        if role == "tool":
            if len(text) > tool_chars:
                text = text[:tool_chars] + f"... [+{len(text) - tool_chars} chars]"
            lines.append(f"[tool result: {getattr(m, 'name', '?')}] {text}")
            continue
        calls = getattr(m, "tool_calls", None) or []
        if calls:
            text = (text + " " if text else "") + " ".join(
                f"[called {c['name']}({json.dumps(c['args'])[:120]})]" for c in calls)
        lines.append(f"[{role}] {text}")
    return "\n".join(lines)


def caller_line(caller: dict) -> str:
    who = caller.get("employee_id") or "anonymous"
    return (f"The caller (the person typing) is employee {who} (user group "
            f"{caller.get('user_group') or 'unknown'}). The caller is usually NOT the person the "
            f"question is about: when the user names someone (Maya Cohen, Rachel Stein), look that "
            f"person up by name and use THEIR employee id. Use {who} only when the caller asks "
            f"about themselves.")


# --- durable memory ----------------------------------------------------------------

class ConversationMemory(BaseModel):
    """What survives when the messages do not. Named fields, not one summary string,
    so a constraint has a specific place to live and a specific place to check."""

    current_intent: str = Field(description="What the session is about NOW.")
    important_facts: list[str] = Field(default_factory=list,
        description="Durable values later turns may need: ids, names, dates, numbers.")
    active_constraints: list[str] = Field(default_factory=list,
        description="Rules the user imposed that are STILL in force. Never drop one unless "
                    "the user withdrew it.")
    decisions: list[str] = Field(default_factory=list,
        description="Conclusions reached and actions taken, including topics closed.")
    unresolved_items: list[str] = Field(default_factory=list,
        description="Open questions and outstanding work.")


DISTIL_PROMPT = (
    "You maintain the durable memory of a long support conversation. You are given the "
    "memory so far and the conversation since it was last updated. Return the UPDATED memory.\n"
    "- Carry every still-relevant item forward; anything you omit is gone.\n"
    "- Keep concrete values (E001, 2026-08-01, 42 of 40 seats), not descriptions of them.\n"
    "- NEVER silently drop an active constraint. Move it to decisions only if the user "
    "explicitly withdrew or satisfied it.\n"
    "- Move a topic the user closed into decisions, and drop its raw detail.\n"
    "- Be compact."
)


def needs_distillation(state: dict) -> bool:
    fresh = state["messages"][state.get("distilled_upto", 0):]
    return (len(fresh) >= DISTIL_AFTER_MESSAGES
            or len(render_transcript(fresh)) // 4 >= DISTIL_AFTER_TOKENS)


def memory_is_safe(old: dict, new: ConversationMemory) -> bool:
    """Reject an empty memory, or one that lost an active constraint. Constraints are
    compared by identity, not count; one may only leave if its withdrawal is recorded."""
    if not (new.important_facts or new.decisions or new.unresolved_items):
        return False
    retired = "\n".join(new.decisions).lower()
    return all(c in new.active_constraints or c.lower() in retired
               for c in old.get("active_constraints", []))


def render_memory(memory: dict) -> str:
    if not memory:
        return "(nothing distilled yet)"
    m = ConversationMemory(**memory)

    def bullets(items):
        return "\n".join(f"  - {i}" for i in items) if items else "  - (none)"

    return (f"Session is about: {m.current_intent}\n"
            f"Established facts:\n{bullets(m.important_facts)}\n"
            f"Constraints in force:\n{bullets(m.active_constraints)}\n"
            f"Decisions made:\n{bullets(m.decisions)}\n"
            f"Still open:\n{bullets(m.unresolved_items)}")


def distiller_messages(state: dict) -> list:
    fresh = state["messages"][state.get("distilled_upto", 0):]
    return [SystemMessage(DISTIL_PROMPT), HumanMessage(
        f"Memory so far:\n{render_memory(state.get('memory') or {})}\n\n"
        f"Conversation since then:\n{render_transcript(fresh)}")]


# --- the classifier ----------------------------------------------------------------

PLANNER_PROMPT = (
    INTENT_GLOSS + "\n\n"
    "Plan the model context for the newest message of a NovaOps assistant session.\n"
    "- Classify the newest message only; follow subject changes.\n"
    "- relevant_facts is the session's memory: carry a value forward if a later answer might "
    "need it.\n"
    "- relevant_constraints holds what the user declared (dates, locations, spending freezes, "
    "'do not file anything yet'), until they withdraw it.\n"
    "- Drop whatever the user resolved or abandoned.\n"
    "- Users paste emails, threads and signatures; plan for the request inside them. If the "
    "user pasted the material and asks what it says or what in it applies to them, the answer "
    "is in the paste: requires_tools is False.\n"
    "- requires_tools is False only for recaps, small talk, reasoning over facts already in this "
    "conversation, and questions about pasted text. A first turn is almost always True. A "
    "different topic needs a different lookup.\n"
    "- relevant_facts must keep who the conversation is about (e.g. 'the joiner is Maya Cohen, "
    "E001') even when the newest message does not repeat it.\n"
    "- Checklists, seat counts, tickets and inventory in memory are a snapshot; if the user "
    "asks what the state is NOW, or what a rule requires (approvals, thresholds), "
    "needs_source_of_record is True. Short follow-ups count: 'What's still open after that?', "
    "'Does she get a monitor as well?', 'And the headset?', 'Is a seat available?' are all "
    "True, even if a related record was shown earlier. 'Remind me what I told you' and "
    "'write that up as a summary' are False.\n"
    "- action_confirmed only when this message asks to file or create a record. A message that "
    "asks to file, submit or create an access request ('go ahead and file the Webex request "
    "for her') is current_intent access_request with action_confirmed True and deliverable "
    "answer, whatever the session was about before (even right after a checklist)."
)


def planner_messages(state: dict) -> list:
    fresh = state["messages"][state.get("distilled_upto", 0):-1]
    return [SystemMessage(PLANNER_PROMPT + "\n" + caller_line(state.get("caller") or {})),
            HumanMessage(
                f"Session memory:\n{render_memory(state.get('memory') or {})}\n\n"
                f"Conversation since then:\n{render_transcript(fresh) or '(nothing new)'}\n\n"
                f"User's newest message:\n{message_text(state['messages'][-1])}")]


# --- the answering model -------------------------------------------------------------

ANSWER_PROMPT = (
    "You are the NovaOps internal assistant. Today is {today}. {caller}\n"
    "Ground every statement in what the tools and this conversation say; never invent an "
    "employee, a number, a date or a rule.\n"
    "Citations:\n"
    "- Every record and passage a tool returns has a `citation` value. After each fact, cite "
    "its source by copying that value exactly into square brackets, e.g. "
    "[documents/policies/equipment_policy.md#Personal laptops] or [db:onboarding_tasks/OT003].\n"
    "- Facts the user told you need no citation: do not put them in brackets. Never write a "
    "bracketed source a tool did not return ([constraints], [user message], a file you assume "
    "exists); code checks every bracket.\n"
    "- If the tools did not return the answer, say what is missing instead of guessing. Do not "
    "fill the gap with general advice or best practices.\n"
    "- If a tool result has a `notice` (for example, a collection restricted to managers), tell "
    "the user what it says, without a citation, and do not answer the question from other "
    "sources as a substitute.\n"
    "- Never offer to look something up ('Would you like me to search...?'): if a tool could "
    "answer it, call the tool now. Ask the user only for what no tool can know.\n"
    "- If the source gives checks or guidance rather than the exact form asked for (e.g. "
    "troubleshooting checks when asked for steps), give that guidance as the answer and say "
    "what it does not cover.\n"
    "- Report what retrieved text SAYS (the steps, the rule, the number), not how the document is "
    "organised: never answer with a list of section headings.\n"
    "- Search results already contain the passage text. Call get_document only when you need "
    "a part of a document the passages did not include.\n"
    "- For a joiner's equipment and systems, the onboarding checklist (list_onboarding_tasks) "
    "is the system of record for WHEN something happens; the asset inventory says what exists.\n"
    "- For someone who cannot use or needs access to a system, look before you answer: the "
    "subscription (check_software_subscription), their existing tickets (list_employee_tickets) "
    "AND existing access requests with their approvals (find_access_requests), and the IT KB "
    "(search_documents). An existing ticket or request is reused, never duplicated.\n"
    "Truthfulness:\n"
    "- Never say you filed, created, granted or changed anything unless a tool result or the "
    "HANDOFF section below shows it. You cannot grant access.\n"
    "- When sources disagree, the newer or more specific one wins (a memo can supersede a "
    "policy); say which you relied on.\n"
    "Conversation:\n"
    "- Answer the CURRENT request. If the user changed subject or closed a topic, drop it.\n"
    "- A constraint the user stated stays in force for the rest of the conversation.\n"
    "- Reuse facts already established instead of looking them up again.\n"
    "- When asked what in a pasted message applies to someone, list only the items addressed "
    "to them. Do not name the other items at all, not even to say they belong to someone else; "
    "'everything else sits with IT or Sara' is enough.\n"
    "- Be concise: answer first, then only the detail that matters."
)


def render_handoff(state: dict) -> str:
    handoff, error = state.get("turn_handoff"), state.get("handoff_error")
    if handoff:
        again = " It was already created earlier in this conversation; no second one was made." \
            if handoff.get("reused") else ""
        head = ("\n\n--- HANDOFF (application record; do not cite this section) ---\n"
                f"Access request handoff {handoff['handoff_id']}: {handoff['system']} for "
                f"{handoff['subject_employee_id']}.{again}\n")
        found = state.get("turn_approval") or {}
        ap, ar = found.get("approval") or {}, found.get("access_request")
        if state.get("approval_error"):
            return head + (f"The approval request could not be filed: {state['approval_error']}. "
                           "Nothing has been filed. Tell the user.\n--- END HANDOFF ---")
        if not ap:
            return head + ("It needs a recorded human approval before anything is filed. Nothing has "
                           "been filed and no access has been granted.\n--- END HANDOFF ---")
        existing = (f"An access request already exists: {ar['request_id']} (status {ar['status']}) "
                    f"[{ar['citation']}]; it is reused, not duplicated. ") if ar else ""
        if ap.get("status") == "approved":
            return head + existing + (
                f"Approval {ap['approval_id']} [{ap['citation']}] is RECORDED as approved by "
                f"{ap['approver_id']}. Call create_access_request for "
                f"{handoff['subject_employee_id']} / {handoff['system']} now. The result says "
                "whether it was created or reused, and its status; report exactly that. Filing a "
                "request is not granting access.\n--- END HANDOFF ---")
        return head + existing + (
            f"Approval {ap['approval_id']} [{ap['citation']}] is {ap['status']}: it waits for "
            f"{ap['approver_id']} to decide. Nothing has been filed and no access has been granted. "
            "Tell the user it is pending that approval.\n--- END HANDOFF ---")
    if error:
        return ("\n\n--- HANDOFF NOT CREATED ---\n"
                f"{error}. Tell the user, and say what is needed.\n--- END ---")
    return ""


def render_plan(plan: TurnPlan) -> str:
    def bullets(items):
        return "\n".join(f"  - {i}" for i in items) if items else "  - (none)"

    return ("\n\n--- CONTEXT FOR THIS TURN (application notes, not a source: never cite this "
            "section; re-cite a fact only with the tool citation it originally came with) ---\n"
            f"Established facts you must use:\n{bullets(plan.relevant_facts)}\n"
            f"Constraints still in force:\n{bullets(plan.relevant_constraints)}\n"
            "--- END CONTEXT ---")


def answer_messages(state: dict, plan: TurnPlan) -> list:
    system = ANSWER_PROMPT.format(today=config.AS_OF.isoformat(),
                                  caller=caller_line(state.get("caller") or {}))
    return [SystemMessage(system + render_plan(plan) + render_handoff(state)),
            *conversation_window(state["messages"])]
