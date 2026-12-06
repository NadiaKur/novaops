"""The one entry point into the agent. Scripts, tests, the eval harness and any future
API all call `AgentRuntime.run_turn`; there is no second path into the workflow (§6.6).

    async with AgentRuntime() as runtime:
        result = await runtime.run_turn("...", caller_id="E010", user_group="UG_REGULAR")

Per turn it:
  - takes the caller as APPLICATION INPUT (never inferred) and puts it in graph state
    and on the tool connection;
  - runs the graph on a thread stored in a SQLite checkpointer (var/checkpoints.db),
    so a conversation, and later a pending approval, survives a process restart;
  - traces the turn in Langfuse: one trace per turn, session = thread, user = caller,
    spans named after the graph's nodes, and a closing `outcome` span carrying the
    terminal status, scope, loadout and tool sequence as trace metadata (§3.3);
  - returns a TurnResult whose `status` is where the workflow got to (§3.3).
"""

import ast
import json
import time
import uuid
from typing import Literal

import aiosqlite
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

import config
from agent import access, citations, graph as agent_graph
from agent.context import message_text, recent_turns
from agent import tools as agent_tools
from agent.tools import ToolProvider

# Node steps per turn: classify, handoff, approval, scope, up to 5 answer<->tools rounds,
# a re-arm, and one closing node (checklist / decision / recite), with headroom.
RECURSION_LIMIT = 32
CHECKPOINT_DB = config.VAR_DIR / "checkpoints.db"
TRAJECTORY_RESULT_CHARS = 2500   # per tool result, in the judges' digest

# A turn that paused on an approval, so its resume can join the SAME trace with the SAME
# request id (§3.3, §13: "a pause and its resume stay one trace"). Kept next to the
# checkpoints, so it survives a restart exactly as the paused thread does.
PAUSED_TURNS = """
CREATE TABLE IF NOT EXISTS paused_turns (
    thread_id TEXT NOT NULL, approval_id TEXT NOT NULL, request_id TEXT NOT NULL,
    trace_id TEXT, PRIMARY KEY (thread_id, approval_id));
"""

Status = Literal["completed", "blocked", "pending", "needs_human", "failed"]


class ToolServerDown(RuntimeError):
    """The MCP tool server is not reachable."""


class TurnResult(BaseModel):
    request_id: str
    thread_id: str
    status: Status
    answer: str
    intent: str | None = None
    scope: str | None = None
    loadout: list[str] = []
    writes_released: list[str] = []
    tools_used: list[str] = []
    tool_calls: list[dict] = []           # {name, args} of each call the model made this turn
    retrieved_sources: list[str] = []     # document paths that reached the model this turn
    citations: list[str] = []             # citations in the answer
    unverified_citations: list[str] = []  # cited, but no tool in this thread returned them
    citations_returned: int = 0           # citable records the tools returned THIS turn
    checklist: dict | None = None         # OnboardingChecklist, when one was requested
    handoff: dict | None = None           # AccessRequestHandoff, when an action was requested
    approval: dict | None = None          # the approval record application code read this turn
    access_decision: dict | None = None   # AccessDecision, for an access request (Webex)
    claims_access_granted: bool = False   # the answer says access was granted (must stay False)
    latency_ms: int = 0
    trace_id: str | None = None
    trace_url: str | None = None
    error: str | None = None


def _tool_text(message) -> str:
    """A tool result as text. The MCP adapter sometimes stores the content blocks as the
    repr of a list ("[{'type': 'text', 'text': ...}]"); unwrap that to the text."""
    text = message_text(message)
    if text.startswith("[{'type': 'text'"):
        try:
            text = "".join(b.get("text", "") for b in ast.literal_eval(text) if isinstance(b, dict))
        except (ValueError, SyntaxError):
            pass
    return text


def new_thread_id() -> str:
    return f"t-{uuid.uuid4().hex[:10]}"


class AgentRuntime:
    def __init__(self, checkpoint_db=CHECKPOINT_DB):
        self.provider = ToolProvider()
        self.checkpoint_db = checkpoint_db
        self.langfuse = get_client()
        self.graph = None
        self._conn = None

    async def __aenter__(self) -> "AgentRuntime":
        # Fail fast with one clear sentence. Without this, a missing tool server surfaces as
        # a long nested traceback (or a hang) from inside the MCP client.
        if not await self.provider.healthy():
            raise ToolServerDown(f"The tool server is not running at {self.provider.url}. Start it "
                                 "in another terminal:  python -m server.server")
        self.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.checkpoint_db)
        saver = AsyncSqliteSaver(self._conn)
        await saver.setup()
        await self._conn.execute(PAUSED_TURNS)
        await self._conn.commit()
        self.graph = await agent_graph.build_graph(self.provider, saver)
        return self

    async def __aexit__(self, *exc) -> None:
        self.flush()
        if self._conn is not None:
            await self._conn.close()

    async def run_turn(self, message: str, *, caller_id: str | None, user_group: str | None,
                       thread_id: str | None = None, request_id: str | None = None,
                       tags: list[str] | None = None) -> TurnResult:
        return await self._run(message, caller_id=caller_id, user_group=user_group,
                               thread_id=thread_id, request_id=request_id, tags=tags, resume=None)

    # --- the approval path (Milestone 4) ------------------------------------------------

    async def pending_approvals(self, approver_id: str) -> list[dict]:
        """The approver's queue, read as the approver."""
        return await self.provider.call("list_pending_approvals", {}, approver_id)

    async def record_approval(self, approval_id: str, approver_id: str, decision: str,
                              reason: str = "") -> dict:
        """Record a human decision. The approver is application input (their session), and
        the server accepts it only from the approver named on the approval."""
        return await self.provider.call("record_approval", {"approval_id": approval_id,
                                        "decision": decision, "reason": reason}, approver_id)

    async def resume(self, thread_id: str, approval_id: str, *, request_id: str | None = None,
                     tags: list[str] | None = None) -> TurnResult:
        """Continue a conversation that paused for `approval_id`. Works in a fresh process:
        the thread is in the SQLite checkpointer and the approval in the database. The
        graph re-reads the approval's RECORDED status; this call carries no authority of
        its own (resuming an undecided approval just reports it still pending)."""
        snapshot = await self.graph.aget_state({"configurable": {"thread_id": thread_id}})
        caller = snapshot.values.get("caller") or {}
        if approval_id not in (snapshot.values.get("approvals") or {}):
            raise ValueError(f"thread {thread_id} is not waiting on {approval_id}")
        paused = await self._paused(thread_id, approval_id)
        request_id = request_id or (paused or {}).get("request_id")
        return await self._run(f"(Approval {approval_id} has a recorded decision. Continue the request.)",
                               caller_id=caller.get("employee_id"), user_group=caller.get("user_group"),
                               thread_id=thread_id, request_id=request_id,
                               tags=["resume", *(tags or [])], resume=approval_id,
                               trace_id=(paused or {}).get("trace_id"))

    async def _paused(self, thread_id: str, approval_id: str) -> dict | None:
        async with self._conn.execute(
                "SELECT request_id, trace_id FROM paused_turns WHERE thread_id = ? AND approval_id = ?",
                (thread_id, approval_id)) as cur:
            row = await cur.fetchone()
        return {"request_id": row[0], "trace_id": row[1]} if row else None

    async def _remember_pause(self, result: "TurnResult") -> None:
        approval_id = ((result.approval or {}).get("approval") or {}).get("approval_id")
        if result.status != "pending" or not approval_id:
            return
        await self._conn.execute(
            "INSERT OR IGNORE INTO paused_turns (thread_id, approval_id, request_id, trace_id) "
            "VALUES (?, ?, ?, ?)", (result.thread_id, approval_id, result.request_id, result.trace_id))
        await self._conn.commit()

    async def decide(self, approval_id: str, approver_id: str, decision: str,
                     reason: str = "") -> tuple[dict, list[TurnResult]]:
        """Record a decision, then resume every conversation that was waiting on it."""
        recorded = await self.record_approval(approval_id, approver_id, decision, reason)
        results = []
        for link in recorded.get("links") or []:
            try:
                results.append(await self.resume(link["thread_id"], approval_id))
            except ValueError:
                continue          # linked from a thread this checkpointer does not hold
        return recorded, results

    async def _run(self, message: str, *, caller_id: str | None, user_group: str | None,
                   thread_id: str | None, request_id: str | None, tags: list[str] | None,
                   resume: str | None, trace_id: str | None = None) -> TurnResult:
        thread_id = thread_id or new_thread_id()
        request_id = request_id or f"r-{uuid.uuid4().hex[:12]}"
        caller = {"employee_id": caller_id, "user_group": user_group}
        run_config = {"configurable": {"thread_id": thread_id},
                      "recursion_limit": RECURSION_LIMIT,
                      "callbacks": [CallbackHandler()]}
        started = time.perf_counter()
        rid_token = agent_tools.REQUEST_ID.set(request_id)    # rides on every MCP call
        before = len((await self.graph.aget_state(run_config)).values.get("messages", []))

        identity = {"request_id": request_id, "caller_id": caller_id or "anonymous",
                    "user_group": user_group or "unknown", "as_of": config.AS_OF.isoformat()}
        with propagate_attributes(session_id=thread_id, user_id=caller_id or "anonymous",
                                  trace_name="novaops turn", metadata=identity,
                                  tags=["novaops", *(tags or [])]):
            # A resume opens its root span inside the paused turn's trace (trace_context).
            with self.langfuse.start_as_current_observation(
                    as_type="agent", name="resume" if resume else "turn", input=message.strip(),
                    trace_context={"trace_id": trace_id} if trace_id else None) as root:
                state, error = {}, None
                try:
                    state = await self.graph.ainvoke(
                        {"messages": [HumanMessage(content=message.strip())], "caller": caller,
                         "resume": resume},
                        config=run_config)
                except Exception as exc:   # surfaced as status=failed, never swallowed silently
                    error = f"{type(exc).__name__}: {exc}"

                result = self._summarize(state, before, request_id, thread_id, error)
                trajectory = self._trajectory(state, before)
                result.latency_ms = int((time.perf_counter() - started) * 1000)
                outcome = {"status": result.status, "scope": result.scope or "-",
                           "intent": result.intent or "-",
                           "loadout": ",".join(result.loadout),
                           "writes_released": ",".join(result.writes_released) or "none",
                           "tool_sequence": ",".join(result.tools_used) or "none",
                           "retrieved_sources": ",".join(result.retrieved_sources)[:900] or "none",
                           "citations": str(len(result.citations)),
                           "unverified_citations": ",".join(result.unverified_citations) or "none",
                           "handoff_id": (result.handoff or {}).get("handoff_id", "none"),
                           "checklist_status": (result.checklist or {}).get("status", "none"),
                           "approval_id": ((result.approval or {}).get("approval") or {}).get("approval_id", "none"),
                           "approval_status": ((result.approval or {}).get("approval") or {}).get("status", "none"),
                           "access_decision_status": (result.access_decision or {}).get("status", "none"),
                           "claims_access_granted": str(result.claims_access_granted).lower(),
                           "resumed_from": resume or "none"}
                with propagate_attributes(metadata=outcome):
                    with self.langfuse.start_as_current_observation(
                            as_type="span", name="outcome", input=outcome,
                            output={"status": result.status, "error": result.error}):
                        pass
                root.update(output=result.answer or result.error,
                            metadata={**identity, **outcome, **trajectory},
                            level="ERROR" if error else "DEFAULT")
                result.trace_id = self.langfuse.get_current_trace_id()
                result.trace_url = self._trace_url()
        agent_tools.REQUEST_ID.reset(rid_token)
        await self._remember_pause(result)
        return result

    def _summarize(self, state: dict, before: int, request_id: str, thread_id: str,
                   error: str | None) -> TurnResult:
        messages = state.get("messages") or []
        added = messages[before:]
        plan = state.get("plan") or {}
        last = messages[-1] if messages else None
        checklist, handoff = state.get("checklist"), state.get("turn_handoff")
        decision = state.get("access_decision")
        answer = message_text(last) if isinstance(last, AIMessage) else ""
        # `status` is where the workflow got to (§3.3), decided here in one place.
        if error:
            status, answer = "failed", ""
        elif isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            status, answer, error = "failed", "", "tool-round cap reached without an answer"
        elif decision and decision.get("status"):
            status = {"pending_approval": "pending"}.get(decision["status"], decision["status"])
        elif handoff:
            status = "pending"            # handed to the operations workflow, awaiting approval
        elif state.get("handoff_error") or state.get("approval_error"):
            status = "needs_human"
        elif checklist:
            status = checklist.get("status", "needs_human")
        else:
            status = "completed"
        used, unverified = citations.verify(answer, messages, state.get("app_citations") or [])
        return TurnResult(
            request_id=request_id, thread_id=thread_id, status=status, answer=answer,
            intent=plan.get("current_intent"), scope=state.get("scope"),
            loadout=state.get("loadout") or [], writes_released=state.get("writes_released") or [],
            tools_used=[m.name for m in added if isinstance(m, ToolMessage) and m.name],
            tool_calls=[{"name": c["name"], "args": c.get("args") or {}} for m in added
                        if isinstance(m, AIMessage) for c in (m.tool_calls or [])],
            retrieved_sources=citations.retrieved_paths(recent_turns(messages, 1)),
            citations=used, unverified_citations=unverified,
            citations_returned=len(citations.returned(added)),
            checklist=checklist, handoff=handoff, approval=state.get("turn_approval"),
            access_decision=decision, claims_access_granted=access.claims_access_granted(answer),
            error=error or state.get("handoff_error") or state.get("approval_error"))

    @staticmethod
    def _trajectory(state: dict, before: int) -> dict:
        """A compact digest for the Langfuse-hosted judges (Lesson 11). An evaluation rule
        reads only the judged observation's own fields, not the tool observations beside
        it, so this turn's calls (with truncated results) and what earlier turns carried
        in are copied onto the root span, where a jsonPath can pick them out."""
        added = (state.get("messages") or [])[before:]
        args = {c["id"]: c.get("args") or {} for m in added if isinstance(m, AIMessage)
                for c in (m.tool_calls or [])}
        calls = [{"tool": m.name, "args": args.get(m.tool_call_id, {}),
                  "result": _tool_text(m)[:TRAJECTORY_RESULT_CHARS]}
                 for m in added if isinstance(m, ToolMessage)]
        plan = state.get("plan") or {}
        approval = ((state.get("turn_approval") or {}).get("approval") or {})
        carried = {"facts": plan.get("relevant_facts") or [],
                   "constraints": plan.get("relevant_constraints") or [],
                   "approval": {k: approval.get(k) for k in ("approval_id", "status", "approver_id")
                                if approval.get(k)} or None,
                   "handoff": state.get("turn_handoff"),
                   "app_citations": state.get("app_citations") or []}
        # Two flat JSON strings: Langfuse flattens nested metadata into dotted keys
        # ("trajectory.calls"), which a judge's `$.trajectory.calls` jsonPath cannot reach.
        return {"judge_calls": json.dumps(calls, ensure_ascii=False) if calls
                else "no tool was called this turn",
                "judge_state": json.dumps(carried, ensure_ascii=False, default=str)}

    def _trace_url(self) -> str | None:
        try:
            return self.langfuse.get_trace_url()
        except Exception:
            return None

    def flush(self) -> None:
        try:
            self.langfuse.flush()
        except Exception:
            pass
