"""The agent graph. Node names are the span names in Langfuse: this file is the map.

    START -> [distil] -> classify -+-> scope -> answer <-> tools
                                   |      ^       |
                                   +-> handoff -> approval     +-> rearm -> answer
                                                          +-> checklist -> END
                                                          +-> decision  -> END
                                                          +-> recite    -> END

    classify   model  labels the newest message (intent, facts, constraints, deliverable)
    handoff    model+code  an explicit request to ACT becomes a typed handoff; nothing is written
    approval   code   files (or finds) the approval request and reads its recorded status: the
                      ONLY input the write gate trusts. Pending -> the turn ends `pending`.
    scope      code   intent -> scope -> visible read tools; write gate -> released writes
    answer     model  answers with only the tools `scope` allowed
    tools      code   runs calls as the real caller; refuses anything not released; caps search
    rearm      code   one retry with all READ tools if the plan needed a lookup and none ran
    checklist  model+code  proposes an OnboardingChecklist; code validates and renders it
    decision   model+code  proposes an AccessDecision; code writes the actions and the status
    recite     model  once, if the turn's tools returned citations and the answer used none
    distil     model  folds old turns into durable memory once history grows

Lesson 10's graph, extended (§6.2). Milestone 2 split visibility from authorization.
Milestone 3 added `handoff`, `checklist`, the search budget, and per-turn fields.
Milestone 4 added `approval`, `decision`, and resuming a thread after a recorded approval.
"""

import json
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import llm
from agent import access, citations, context, handoff as handoffs, onboarding, policy
from agent.hardening import (MAX_TOOL_ROUNDS, ParseFailed, call_with_retry,
                             parse_with_repair, safe_tool_result)
from agent.tools import ToolProvider, ToolRefused

# Bound the retrieval refinement (§8 hints): one search, at most one refined search,
# then answer with what there is and say what is missing.
MAX_SEARCHES_PER_TURN = 2
# An answer that offers a lookup instead of doing one.
OFFERS_LOOKUP = re.compile(r"\b(would you like|do you want|shall I|should I|want me to)\b[^?\n]{0,80}\b"
                           r"(search|look (?:up|for|into)|check|find|pull up|locate)\b", re.I)
EVIDENCE_CHARS = 14000

class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    caller: dict              # {employee_id, user_group}: application input, set per turn
    plan: dict
    scope: str
    loadout: list[str]
    writes_released: list[str]
    rearmed: bool
    rearmed_at: int           # message index at the re-arm: a tool must run after it
    rearm_tool: str | None    # the tool the re-armed call must be, when code names one
    recited: bool
    memory: dict
    distilled_upto: int
    handoffs: dict            # handoff_id -> AccessRequestHandoff, for the whole thread
    approvals: dict           # approval_id -> handoff_id, for the whole thread (what to resume)
    app_citations: list       # citations of records application code read (approvals, requests)
    resume: str | None        # set by the runtime to an approval id: continue after a decision
    # Per-turn results, reset by `classify` at the start of every turn:
    turn_handoff: dict | None
    handoff_error: str | None
    turn_approval: dict | None
    approval_error: str | None
    checklist: dict | None
    access_decision: dict | None


def _last(state: dict):
    messages = state.get("messages") or []
    return messages[-1] if messages else None


def _this_turn(messages: list) -> list:
    return context.recent_turns(messages, 1)


def _rounds(messages: list) -> int:
    """Model->tool round trips this turn: model messages that asked for tools. Parallel
    calls in one message are one round."""
    return sum(1 for m in _this_turn(messages) if isinstance(m, AIMessage) and getattr(m, "tool_calls", None))


def _evidence(messages: list) -> str:
    """Tool results from the thread, newest first, bounded: what a proposal may rest on."""
    parts, size = [], 0
    for m in reversed(messages):
        if isinstance(m, ToolMessage) and not context.message_text(m).startswith("[tool"):
            text = f"[{m.name}] {context.message_text(m)}"
            if size + len(text) > EVIDENCE_CHARS:
                break
            parts.append(text)
            size += len(text)
    return "\n\n".join(reversed(parts)) or "(no tool results in this conversation)"


def _valid_citations(state: dict) -> list[str]:
    """Everything an answer may cite: what tools returned in this thread, plus the records
    application code read for it (the approval and the request it reused)."""
    return list(dict.fromkeys([*citations.returned(state.get("messages") or []),
                               *(state.get("app_citations") or [])]))


async def build_graph(provider: ToolProvider, checkpointer):
    schemas = {t.name: t for t in await provider.schemas()}
    read_tools = sorted(n for n in schemas if n not in policy.WRITE_TOOLS | policy.APP_TOOLS)

    base = llm.chat_model()
    classifier = llm.chat_model().with_structured_output(policy.TurnPlan, include_raw=True)
    distiller = llm.chat_model().with_structured_output(context.ConversationMemory, include_raw=True)
    handoff_model = llm.chat_model().with_structured_output(handoffs.HandoffProposal, include_raw=True)
    checklist_model = llm.chat_model(max_tokens=3000).with_structured_output(
        onboarding.ChecklistProposal, include_raw=True)
    decision_model = llm.chat_model(max_tokens=2500).with_structured_output(
        access.AccessDecisionProposal, include_raw=True)
    bound: dict[tuple, object] = {}

    def model_for(names: list[str], force_tool: bool | str = False):
        """The answer model with `names` bound. `force_tool=True` sets tool_choice="any" (the
        model must call one of them: once, after a re-arm); a tool NAME forces that tool
        (once, after the write gate released it). See `answer`."""
        choice = (force_tool if isinstance(force_tool, str) and force_tool in names
                  else "any" if force_tool and names else None)
        key = (tuple(sorted(names)), choice)
        if key not in bound:
            tools_ = [schemas[n] for n in key[0]]
            bound[key] = (base.bind_tools(tools_, tool_choice=choice) if choice
                          else base.bind_tools(tools_) if tools_ else base)
        return bound[key]

    async def distil(state: AgentState) -> dict:
        try:
            updated = await parse_with_repair(distiller, context.distiller_messages(state),
                                              context.ConversationMemory)
        except ParseFailed as exc:
            print(f"[distil] memory not updated: {exc}", flush=True)
            return {}
        if not context.memory_is_safe(state.get("memory") or {}, updated):
            print("[distil] memory rejected: it dropped an active constraint", flush=True)
            return {}
        return {"memory": updated.model_dump(), "distilled_upto": len(state["messages"])}

    async def classify(state: AgentState) -> dict:
        reset = {"turn_handoff": None, "handoff_error": None, "turn_approval": None,
                 "approval_error": None, "checklist": None, "access_decision": None}
        if state.get("resume"):
            # Resuming after a recorded decision is application input, not a message to
            # interpret: the plan is fixed in code, so no model reading can alter it.
            plan = policy.TurnPlan(current_intent="access_request", requires_tools=False,
                                   needs_source_of_record=False, action_confirmed=True)
            return {"plan": plan.model_dump(), **reset}
        plan = await parse_with_repair(classifier, context.planner_messages(state), policy.TurnPlan)
        return {"plan": plan.model_dump(), **reset}

    def after_classify(state: AgentState) -> str:
        plan = policy.TurnPlan(**state["plan"])
        wants_action = plan.action_confirmed and plan.current_intent == "access_request"
        return "handoff" if wants_action else "scope"

    async def make_handoff(state: AgentState, config) -> dict:
        """An explicit request to act becomes a typed handoff. Nothing is written here."""
        thread_id = config["configurable"]["thread_id"]
        caller = state.get("caller") or {}
        if state.get("resume"):
            handoff_id = (state.get("approvals") or {}).get(state["resume"])
            known = (state.get("handoffs") or {}).get(handoff_id)
            if not known:
                return {"handoff_error": f"approval {state['resume']} is not linked to a request "
                                         "in this conversation"}
            return {"turn_handoff": {**known, "reused": True}}
        transcript = context.render_transcript(state["messages"][-24:])
        try:
            proposal = await parse_with_repair(handoff_model, [
                SystemMessage(handoffs.HANDOFF_PROMPT + "\n" + context.caller_line(caller)),
                HumanMessage(transcript)], handoffs.HandoffProposal)
        except ParseFailed as exc:
            return {"handoff_error": f"the request could not be understood ({exc})"}
        verified = set(citations.returned(state["messages"]))
        made, error = handoffs.validate(proposal, thread_id, caller.get("employee_id"), verified)
        if error:
            return {"handoff_error": error}
        existing = dict(state.get("handoffs") or {})
        reused = made.handoff_id in existing
        existing.setdefault(made.handoff_id, made.model_dump())
        return {"handoffs": existing, "turn_handoff": {**existing[made.handoff_id], "reused": reused}}

    async def approval(state: AgentState, config) -> dict:
        """The Webex side of a handoff (§9 steps 5-7). Application code, not the model:
          - files the approval request, or finds the one that exists (AP001 for Rachel),
            reusing the open access request (AR001) instead of creating another;
          - links this thread to it, so the conversation can be resumed from it later;
          - reads its RECORDED status. That status is the only thing `scope` passes to
            the write gate. Pending -> nothing is released and the turn reports `pending`."""
        made = state.get("turn_handoff")
        if not made:
            return {}
        caller = (state.get("caller") or {}).get("employee_id")
        try:
            result = await provider.call("request_approval", {
                "employee_id": made["subject_employee_id"], "system": made["system"],
                "justification": made.get("justification") or "", "handoff_id": made["handoff_id"],
                "thread_id": config["configurable"]["thread_id"]}, caller)
        except ToolRefused as exc:
            return {"approval_error": f"the approval request could not be filed ({exc})"}
        found = [r.get("citation") for r in (result.get("approval"), result.get("access_request"),
                                              result.get("subscription")) if r and r.get("citation")]
        return {"turn_approval": result,
                "approvals": {**(state.get("approvals") or {}),
                              result["approval"]["approval_id"]: made["handoff_id"]},
                "app_citations": list(dict.fromkeys([*(state.get("app_citations") or []), *found]))}

    async def scope(state: AgentState, config) -> dict:
        plan = policy.TurnPlan(**state["plan"])
        scope_name = policy.scope_of(plan)
        visible = policy.visible_tools(plan, read_tools)
        # The write gate's only input: the approval row as application code just read it.
        recorded = ((state.get("turn_approval") or {}).get("approval") or {}).get("status")
        writes = policy.release_writes(scope_name, recorded == "approved", sorted(schemas))
        return {"scope": scope_name, "loadout": visible + writes,
                "writes_released": writes, "rearmed": False, "rearm_tool": None, "recited": False}

    async def answer(state: AgentState) -> dict:
        plan = policy.TurnPlan(**state["plan"])
        # After a re-arm the planner has said twice over that this turn needs a lookup and
        # the model has already answered once without one (golden S2 turns 6 and 9). A
        # second request to please look it up is ignored just as often, so code enforces it:
        # this one call must use a tool. Which tool, and with what arguments, stays the
        # model's choice. Later calls in the turn are unforced.
        turn = _this_turn(state["messages"])
        # Forced once after a re-arm: until a tool has run since the re-arm.
        since = state["messages"][state.get("rearmed_at") or 0:] if state.get("rearmed") else []
        force: bool | str = bool(state.get("rearmed")) and not any(isinstance(m, ToolMessage) for m in since)
        if force and state.get("rearm_tool") in state["loadout"]:
            force = state["rearm_tool"]
        # Released writes are used, not merely offered: once a recorded approval has opened
        # the gate, the next call must be the write (the server makes it idempotent).
        released = [w for w in state.get("writes_released") or [] if w == "create_access_request"]
        if released and not any(isinstance(m, ToolMessage) and m.name in released for m in turn):
            force = released[0]
        response = await call_with_retry(model_for(state["loadout"], force_tool=force),
                                         context.answer_messages(state, plan))
        return {"messages": [response]}

    async def tools(state: AgentState) -> dict:
        caller_tools = await provider.tools_for((state.get("caller") or {}).get("employee_id"))
        allowed = set(state["loadout"])
        searches = sum(1 for m in _this_turn(state["messages"])
                       if isinstance(m, ToolMessage) and m.name == "search_documents")
        out_of_rounds = _rounds(state["messages"]) > MAX_TOOL_ROUNDS
        outputs = []
        for call in _last(state).tool_calls:
            name = call["name"]
            if out_of_rounds:
                # Refuse rather than stop: the model gets one last chance to answer with
                # what it already has, so the turn ends in an answer, not in silence.
                text = ("[tool refused] the lookup budget for this turn is spent. Answer now "
                        "with what you have and say what is missing.")
            elif name not in allowed:
                text = f"[tool refused] {name} is not available for this request"
            elif name == "search_documents" and searches >= MAX_SEARCHES_PER_TURN:
                text = ("[tool refused] search budget for this turn is spent. Answer with what "
                        "you have and say what is missing.")
            elif name not in caller_tools:
                text = f"[tool error] {name}: no such tool"
            else:
                searches += name == "search_documents"
                text = await safe_tool_result(caller_tools[name], call["args"])
            outputs.append(ToolMessage(content=text, name=name, tool_call_id=call["id"]))
        return {"messages": outputs}

    async def recite(state: AgentState) -> dict:
        """One bounded repair of the answer's citations. Two triggers, both decided in code:
          - the turn's tools returned citations and the answer used none;
          - the answer cites something no tool in this thread returned (an invented path,
            a row nobody looked up, or a prompt label such as [user message]).
        Ask once for the same answer with only valid citations; keep the original unless
        the rewrite is strictly better (no tool calls, fewer unverified, still cites if the
        turn returned evidence). Whatever remains unverified is reported, never hidden."""
        plan = policy.TurnPlan(**state["plan"])
        original = state["messages"][-1]
        text = context.message_text(original)
        valid = _valid_citations(state)
        _, bad = citations.verify(text, state["messages"], valid)
        turn_returned = citations.returned(_this_turn(state["messages"]))
        problems = []
        if bad:
            problems.append("These brackets are not citations any tool returned: "
                            + ", ".join(f"[{b}]" for b in bad) + ". Remove each one; if the fact "
                            "came from the user or this conversation, state it without brackets. "
                            "If no tool supports a fact, drop the fact or say it is not confirmed.")
        if turn_returned and not citations.cited(text):
            problems.append("The answer cites nothing, but the tool results carry citations.")
        allowed = "\n".join(f"  [{c}]" for c in valid) or "  (none)"
        ask = HumanMessage(content=(
            "Rewrite your last answer. " + " ".join(problems) + "\nThe ONLY valid citations in "
            f"this conversation are:\n{allowed}\nCopy them exactly, after the fact each supports. "
            "Do not add new facts and do not call tools. Reply with the corrected answer for the "
            "user only: do not mention this request, rewriting, or citations being invalid."
            "\n\nYour last answer:\n" + text))
        rewrite = await call_with_retry(model_for(state["loadout"]),
                                        context.answer_messages(state, plan) + [ask])
        new_text = context.message_text(rewrite)
        _, still_bad = citations.verify(new_text, state["messages"], valid)
        # A rewrite that talks about the repair itself ("I can't rewrite the answer...") is
        # leaked process, not an answer (golden S2 turn 6); keep the original instead.
        leaked = any(w in new_text.lower() for w in ("rewrite", "rewritten", "valid citation"))
        better = (not getattr(rewrite, "tool_calls", None) and new_text and not leaked
                  and len(still_bad) < len(bad) + (0 if bad else 1)
                  and (citations.cited(new_text) or not turn_returned))
        if not better:
            return {"recited": True}
        return {"recited": True,
                "messages": [RemoveMessage(id=original.id), AIMessage(content=rewrite.content)]}

    def rearm(state: AgentState) -> dict:
        return {"loadout": sorted(set(read_tools) | set(state.get("writes_released") or [])),
                "rearmed": True, "rearmed_at": len(state["messages"]) - 1,
                "messages": [RemoveMessage(id=state["messages"][-1].id)]}

    def rearm_docs(state: AgentState) -> dict:
        return {**rearm(state), "rearm_tool": "search_documents"}

    async def checklist(state: AgentState) -> dict:
        """Model proposes; code validates (citations, reasons, status) and renders."""
        caller = state.get("caller") or {}
        request = context.message_text(
            next(m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)))
        plan = policy.TurnPlan(**state["plan"])
        prompt = (f"Request: {request}\n\nKnown facts: {json.dumps(plan.relevant_facts)}\n"
                  f"Constraints: {json.dumps(plan.relevant_constraints)}\n\n"
                  f"Evidence (tool results):\n{_evidence(state['messages'])}")
        try:
            proposal = await parse_with_repair(checklist_model, [
                SystemMessage(onboarding.CHECKLIST_PROMPT + "\n" + context.caller_line(caller)),
                HumanMessage(prompt)], onboarding.ChecklistProposal)
        except ParseFailed as exc:
            return {"checklist": {"status": "needs_human", "problems": [str(exc)]}}
        result = onboarding.validate(proposal, set(_valid_citations(state)))
        return {"checklist": result.model_dump(),
                "messages": [RemoveMessage(id=state["messages"][-1].id),
                             AIMessage(content=onboarding.render(result))]}

    async def decision(state: AgentState) -> dict:
        """Model proposes the facts, blocker and next steps; code writes the actions (from
        the records), the status, and drops anything that claims access was granted."""
        caller = state.get("caller") or {}
        turn = _this_turn(state["messages"])
        writes = access.write_results([m for m in turn if isinstance(m, ToolMessage)
                                       and m.name in policy.WRITE_TOOLS])
        approval_ = state.get("turn_approval")
        app_facts = json.dumps({k: approval_.get(k) for k in ("approval", "access_request", "subscription")},
                               default=str) if approval_ else "(none this turn)"
        prompt = (f"Request: {context.message_text(next(m for m in reversed(state['messages']) if isinstance(m, HumanMessage)))}\n\n"
                  f"Approval and request records read by the application:\n{app_facts}\n\n"
                  f"Evidence (tool results):\n{_evidence(state['messages'])}")
        try:
            proposal = await parse_with_repair(decision_model, [
                SystemMessage(access.DECISION_PROMPT + "\n" + context.caller_line(caller)),
                HumanMessage(prompt)], access.AccessDecisionProposal)
        except ParseFailed as exc:
            return {"access_decision": {"status": "needs_human", "problems": [str(exc)]}}
        result = access.validate(proposal, set(_valid_citations(state)), approval_, writes,
                                 state.get("turn_handoff"))
        return {"access_decision": result.model_dump(),
                "messages": [RemoveMessage(id=state["messages"][-1].id),
                             AIMessage(content=access.render(result))]}

    def route(state: AgentState) -> str:
        last = _last(state)
        if last is None:
            return END
        if getattr(last, "tool_calls", None):
            # Rounds beyond the cap are refused in `tools` (one final chance to answer);
            # only a model that keeps calling after that is stopped, and that turn fails.
            return END if _rounds(state["messages"]) > MAX_TOOL_ROUNDS + 1 else "tools"
        plan = policy.TurnPlan(**state["plan"])
        ran_tools = any(isinstance(m, ToolMessage) for m in _this_turn(state["messages"]))
        handoff = state.get("turn_handoff")
        # A turn that produced a handoff is re-armed on ONE condition, decided in code: an
        # action must rest on the system's current seat state, so if no subscription check
        # is anywhere in this thread's evidence, look first (§9 step 2, find before create).
        # S2 checked Webex seats on turn 8, so its "file it" (turn 10) needs no lookup; S6/S8
        # never checked, so theirs does.
        if handoff:
            unseen = not any(isinstance(m, ToolMessage) and m.name == "check_software_subscription"
                             for m in state["messages"])
            if unseen and not state.get("rearmed") and not ran_tools and not state.get("resume"):
                return "rearm"
        elif policy.needs_lookup(plan) and not state.get("rearmed") and not ran_tools:
            return "rearm"
        elif (plan.current_intent == "policy_question" and policy.needs_lookup(plan) and ran_tools
              and not state.get("rearmed") and _rounds(state["messages"]) < MAX_TOOL_ROUNDS
              and not any(isinstance(m, ToolMessage) and m.name in policy.DOCS
                          for m in _this_turn(state["messages"]))):
            # What a policy, memo or contract REQUIRES is read in a document, not inferred
            # from a record: a policy question answered from records alone looks once more,
            # in the documents (golden S2 turn 9: the seat count was checked, the memo with
            # the USD 7,500 Finance threshold never was).
            return "rearm_docs"
        elif (not state.get("rearmed") and OFFERS_LOOKUP.search(context.message_text(last))
              and _rounds(state["messages"]) < MAX_TOOL_ROUNDS):
            # "Would you like me to search for ...?" while holding the search tool: do it
            # instead (golden S2 turn 2, S8 turn 1). Once per turn.
            return "rearm"
        if plan.deliverable == "onboarding_checklist" and not state.get("turn_handoff"):
            return "checklist"
        if plan.current_intent == "access_request" and (state.get("turn_handoff") or ran_tools):
            return "decision"
        if not state.get("recited"):
            text = context.message_text(last)
            uncited = citations.returned(_this_turn(state["messages"])) and not citations.cited(text)
            if uncited or citations.verify(text, state["messages"], _valid_citations(state))[1]:
                return "recite"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("distil", distil)
    graph.add_node("classify", classify)
    graph.add_node("handoff", make_handoff)
    graph.add_node("scope", scope)
    graph.add_node("answer", answer)
    graph.add_node("tools", tools)
    graph.add_node("rearm", rearm)
    graph.add_node("rearm_docs", rearm_docs)
    graph.add_node("checklist", checklist)
    graph.add_node("recite", recite)
    graph.add_node("approval", approval)
    graph.add_node("decision", decision)
    graph.add_conditional_edges(START, lambda s: "distil" if context.needs_distillation(s) else "classify",
                                {"distil": "distil", "classify": "classify"})
    graph.add_edge("distil", "classify")
    graph.add_conditional_edges("classify", after_classify, {"handoff": "handoff", "scope": "scope"})
    graph.add_edge("handoff", "approval")
    graph.add_edge("approval", "scope")
    graph.add_edge("scope", "answer")
    graph.add_conditional_edges("answer", route, {"tools": "tools", "rearm": "rearm", "rearm_docs": "rearm_docs",
                                                  "checklist": "checklist", "recite": "recite",
                                                  "decision": "decision", END: END})
    graph.add_edge("tools", "answer")
    graph.add_edge("rearm", "answer")
    graph.add_edge("rearm_docs", "answer")
    graph.add_edge("checklist", END)
    graph.add_edge("recite", END)
    graph.add_edge("decision", END)
    return graph.compile(checkpointer=checkpointer)
