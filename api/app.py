"""The agent API: thin, validated entry points (§16; Milestone 9).

    python -m api.app            -> http://0.0.0.0:8000 in the container, 127.0.0.1:8000 locally

Every request body is parsed into a Pydantic model BEFORE any workflow runs: blank,
oversized, malformed or unknown input is rejected with 413 / 422 and nothing is called.
Responses carry a truthful `state` from one set: completed, blocked, pending, needs_human,
failed. The core functions (AgentRuntime, vendor.extract, renewal) stay directly callable;
this file only validates, calls and reports.

  GET  /health                liveness: the process answers. No dependency, no model call.
  GET  /ready                 readiness: tool server healthy, gateway alive (its liveliness
                              route, not a model call), database readable.
  POST /v1/turn               one agent turn (Maya / Webex)
  GET  /v1/approvals          the approver's queue
  POST /v1/approvals/{id}     a human decision; resumes the paused turns
  POST /v1/vendor/extract     one vendor source -> a validated record
  POST /v1/renewal/inbox      enqueue a schedule tick, an internal event or a provider reply
                              for the renewal WORKER (a separate process: the request plane
                              does not run the event plane)
  GET  /v1/renewal/status     the renewal run, read back from the database
"""

import asyncio
import contextlib
import re
import sqlite3
from datetime import date
from typing import Literal

import httpx
import uvicorn
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

import config
from agent.runtime import AgentRuntime
from agent.tools import ToolProvider, ToolRefused
from server import db

MAX_BODY = 256 * 1024
State = Literal["completed", "blocked", "pending", "needs_human", "failed"]
GROUPS = ("UG_REGULAR", "UG_HR", "UG_IT")


# -- request models: the validation is the entry point ------------------------------------

class _Strict(BaseModel):
    model_config = {"extra": "forbid", "str_strip_whitespace": True}


class TurnRequest(_Strict):
    message: str = Field(min_length=1, max_length=4000)
    caller_id: str = Field(pattern=r"^E\d{3}$")
    user_group: Literal["UG_REGULAR", "UG_HR", "UG_IT"]
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


class DecisionRequest(_Strict):
    approver_id: str = Field(pattern=r"^E\d{3}$")
    decision: Literal["approved", "rejected"]
    reason: str = Field(default="", max_length=500)


class VendorRequest(_Strict):
    document: str = Field(min_length=20, max_length=60_000)
    source_type: Literal["formal_document", "email_chain", "call_transcript"]
    source_id: str = Field(default="API", max_length=120)


class RenewalInbound(_Strict):
    kind: Literal["schedule", "event", "reply"]
    as_of: date | None = None
    event_id: str | None = Field(default=None, pattern=r"^[A-Z]{2}-[A-Z]+-[A-Z]+-\d{3}$")
    fixture_id: str | None = Field(default=None, pattern=r"^[a-z0-9_]{1,64}$")

    @model_validator(mode="after")
    def _one_payload(self):
        need = {"schedule": "as_of", "event": "event_id", "reply": "fixture_id"}[self.kind]
        if getattr(self, need) is None:
            raise ValueError(f"kind={self.kind} needs {need}")
        return self


class TurnResponse(BaseModel):
    state: State
    answer: str
    request_id: str
    thread_id: str
    citations: list[str] = []
    approval_id: str | None = None
    trace_id: str | None = None


# -- helpers --------------------------------------------------------------------------------

def _bad(errors, status=422) -> JSONResponse:
    return JSONResponse({"state": "failed", "error": "invalid request", "details": errors}, status_code=status)


async def _body(request: Request, model: type[BaseModel]):
    """Parse and validate, or a response that says why not. Nothing runs before this."""
    length = int(request.headers.get("content-length") or 0)
    if length > MAX_BODY:
        return None, _bad([f"body is {length} bytes; the limit is {MAX_BODY}"], 413)
    raw = await request.body()
    if len(raw) > MAX_BODY:
        return None, _bad([f"body is larger than {MAX_BODY} bytes"], 413)
    try:
        return model.model_validate_json(raw or b"{}"), None
    except ValidationError as exc:
        return None, _bad([f"{'.'.join(map(str, e['loc'])) or 'body'}: {e['msg']}" for e in exc.errors()])


def _known_caller(caller_id: str, group: str | None = None) -> bool:
    """The caller must exist, and (for a turn) in the group the request claims."""
    caller = db.resolve_caller(caller_id)
    return caller.employee_id == caller_id and (group is None or caller.user_group == group)


runtime: AgentRuntime | None = None


@contextlib.asynccontextmanager
async def lifespan(_app):
    global runtime
    async with AgentRuntime() as rt:
        runtime = rt
        yield
    runtime = None


# -- routes -----------------------------------------------------------------------------------

async def health(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


async def ready(_: Request) -> JSONResponse:
    checks = {"tool_server": await ToolProvider().healthy(timeout=2.0)}
    if config.MODEL_BACKEND == "gateway":
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{config.LITELLM_BASE_URL.rstrip('/')}/health/liveliness")
            checks["gateway"] = r.status_code == 200
        except httpx.HTTPError:
            checks["gateway"] = False
    try:
        with contextlib.closing(sqlite3.connect(config.DB_PATH, timeout=2)) as conn:
            conn.execute("SELECT 1 FROM employees LIMIT 1").fetchone()
        checks["database"] = True
    except sqlite3.Error:
        checks["database"] = False
    ok = all(checks.values())
    return JSONResponse({"status": "ready" if ok else "not_ready", "checks": checks}, status_code=200 if ok else 503)


async def turn(request: Request) -> JSONResponse:
    req, err = await _body(request, TurnRequest)
    if err:
        return err
    if not await asyncio.to_thread(_known_caller, req.caller_id, req.user_group):
        return _bad([f"caller {req.caller_id} is not a known employee in {req.user_group}"], 403)
    r = await runtime.run_turn(req.message, caller_id=req.caller_id, user_group=req.user_group,
                               thread_id=req.thread_id, tags=["api"])
    return JSONResponse(TurnResponse(
        state=r.status, answer=r.answer, request_id=r.request_id, thread_id=r.thread_id, citations=r.citations,
        approval_id=(r.approval or {}).get("approval_id"), trace_id=r.trace_id).model_dump())


async def approvals(request: Request) -> JSONResponse:
    approver = request.query_params.get("approver_id", "")
    if not re.fullmatch(r"E\d{3}", approver):
        return _bad(["approver_id: must look like E006"])
    return JSONResponse({"state": "completed", "approvals": await runtime.pending_approvals(approver)})


async def decide(request: Request) -> JSONResponse:
    req, err = await _body(request, DecisionRequest)
    if err:
        return err
    approval_id = request.path_params["approval_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", approval_id):
        return _bad(["approval_id: malformed"])
    try:
        recorded, resumed = await runtime.decide(approval_id, req.approver_id, req.decision, req.reason)
    except ToolRefused as exc:
        return JSONResponse({"state": "blocked", "error": str(exc)}, status_code=403)
    return JSONResponse({"state": "completed", "recorded": recorded,
                         "resumed": [{"thread_id": t.thread_id, "state": t.status, "answer": t.answer} for t in resumed]})


async def vendor_extract(request: Request) -> JSONResponse:
    req, err = await _body(request, VendorRequest)
    if err:
        return err
    from vendor.extractor import VendorExtractionError
    from vendor.traced import extract_traced
    try:
        result, trace_id = await asyncio.to_thread(extract_traced, req.document, req.source_id, req.source_type, ["api"])
    except VendorExtractionError as exc:
        return JSONResponse({"state": "failed", "error": f"extraction failed validation: {exc}"}, status_code=422)
    state = "needs_human" if result["missing_required_fields"] else "completed"
    return JSONResponse({"state": state, "result": result, "trace_id": trace_id})


async def renewal_inbox(request: Request) -> JSONResponse:
    req, err = await _body(request, RenewalInbound)
    if err:
        return err
    from renewal import inbox
    payload = {k: (v.isoformat() if isinstance(v, date) else v)
               for k, v in req.model_dump(exclude={"kind"}).items() if v is not None}
    inbox_id = await asyncio.to_thread(inbox.enqueue, req.kind, payload)
    return JSONResponse({"state": "pending", "inbox_id": inbox_id,
                         "note": "queued for the renewal worker; read the outcome from /v1/renewal/status"},
                        status_code=202)


async def renewal_status(_: Request) -> JSONResponse:
    from renewal import inbox, store
    snap = await asyncio.to_thread(store.snapshot)
    snap["inbox"] = await asyncio.to_thread(inbox.recent)
    return JSONResponse({"state": "completed", **snap})


app = Starlette(routes=[
    Route("/health", health),
    Route("/ready", ready),
    Route("/v1/turn", turn, methods=["POST"]),
    Route("/v1/approvals", approvals),
    Route("/v1/approvals/{approval_id}", decide, methods=["POST"]),
    Route("/v1/vendor/extract", vendor_extract, methods=["POST"]),
    Route("/v1/renewal/inbox", renewal_inbox, methods=["POST"]),
    Route("/v1/renewal/status", renewal_status),
], lifespan=lifespan)


if __name__ == "__main__":
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT, log_level="info")
