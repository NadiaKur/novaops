"""A small browser UI for the agent. Optional and ungraded (§6.6), like scripts/chat.py.

It is one more caller of `AgentRuntime.run_turn`, the same entry point the tests,
the smoke scripts and the eval harness use; it adds no behaviour of its own. The page
shows what a turn returned: the answer, its citations (verified or not), the status,
intent -> scope, the tools that ran, a checklist or handoff when there is one, and a
link to the Langfuse trace.

A second view, "Vendor intake", runs Workflow 3 (vendor/): paste or pick a source, the
extractor returns a validated record, a person fills any missing required field, approves,
and the record is saved to `vendor_records`; saved records can be deleted. The extractor
does not use the agent; it is reached from this page only because the page is convenient.

Choosing a persona stands in for logging in. The caller id and group are application
input passed to `run_turn`, exactly as an authenticated session would pass them; the
model never sees a way to change them.

    python -m ui.app          # starts the tool server too if it is not running,
                              # then opens http://127.0.0.1:8090
"""

import asyncio
import base64
import binascii
import contextlib
import uuid
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

import config
from agent.runtime import AgentRuntime, new_thread_id
from agent.tools import ToolProvider, ToolRefused
from vendor import documents as vendor_documents
from vendor import store as vendor_store
from vendor.extractor import SOURCE_TYPES, VendorExtractionError, complete, record_fields
from vendor.traced import SUPPLIED, extract_many_traced, extract_traced
from datetime import date

from renewal import workflow as renewal_workflow
from renewal.adapters import MockNotifications, MockProvider

STATIC = Path(__file__).resolve().parent / "static"

# Demo sign-in. Groups and manager status match the seed data (db.resolve_caller).
PERSONAS = [
    {"id": "E004", "group": "UG_HR", "name": "Sara Ben-David", "role": "People Operations Lead",
     "note": "HR, manages people"},
    {"id": "E001", "group": "UG_REGULAR", "name": "Maya Cohen", "role": "Customer Success Manager",
     "note": "joiner, not a manager"},
    {"id": "E010", "group": "UG_REGULAR", "name": "Rachel Stein", "role": "Customer Success Specialist",
     "note": "has an open Webex ticket"},
    {"id": "E018", "group": "UG_REGULAR", "name": "Yael Romano", "role": "Customer Success Director",
     "note": "manages people (UG_REGULAR)"},
    {"id": "E006", "group": "UG_IT", "name": "Amir Haddad", "role": "IT Manager",
     "note": "IT, manages people"},
]
ALLOWED = {(p["id"], p["group"]) for p in PERSONAS}

runtime: AgentRuntime | None = None


@contextlib.asynccontextmanager
async def lifespan(_app):
    global runtime
    async with AgentRuntime() as rt:
        runtime = rt
        yield
    runtime = None


async def index(_: Request) -> FileResponse:
    return FileResponse(STATIC / "index.html")


async def personas(_: Request) -> JSONResponse:
    return JSONResponse({"personas": PERSONAS, "as_of": config.AS_OF.isoformat()})


async def new_thread(_: Request) -> JSONResponse:
    return JSONResponse({"thread_id": new_thread_id()})


async def turn(request: Request) -> JSONResponse:
    body = await request.json()
    message = (body.get("message") or "").strip()
    caller = (body.get("caller_id"), body.get("user_group"))
    if not message:
        return JSONResponse({"error": "empty message"}, status_code=400)
    if caller not in ALLOWED:
        return JSONResponse({"error": "unknown persona"}, status_code=400)
    result = await runtime.run_turn(message, caller_id=caller[0], user_group=caller[1],
                                    thread_id=body.get("thread_id") or None, tags=["ui"])
    return JSONResponse(result.model_dump())


def _persona(caller_id: str | None) -> tuple[str, str] | None:
    return next(((p["id"], p["group"]) for p in PERSONAS if p["id"] == caller_id), None)


async def approvals(request: Request) -> JSONResponse:
    """The signed-in persona's approval queue (empty for anyone who approves nothing)."""
    who = _persona(request.query_params.get("caller_id"))
    if not who:
        return JSONResponse({"error": "unknown persona"}, status_code=400)
    return JSONResponse({"approvals": await runtime.pending_approvals(who[0])})


async def decide(request: Request) -> JSONResponse:
    """Record the signed-in approver's decision, then resume the waiting conversations.
    The server refuses anyone but the approver named on the approval."""
    body = await request.json()
    who = _persona(body.get("caller_id"))
    if not who or body.get("decision") not in ("approved", "rejected"):
        return JSONResponse({"error": "bad request"}, status_code=400)
    try:
        recorded, resumed = await runtime.decide(request.path_params["approval_id"], who[0],
                                                 body["decision"], body.get("reason") or "")
    except ToolRefused as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    return JSONResponse({"recorded": recorded, "resumed": [r.model_dump() for r in resumed]})


# --- Vendor intake (Workflow 3) --------------------------------------------------------
# The extraction stays on the server as a draft; the browser can only add values for the
# fields the draft reports missing, so what gets approved is the extractor's output plus
# what a person typed, nothing else. Drafts live in memory: an unapproved draft is gone
# after a restart, an approved record is in the database.

drafts: dict[str, dict] = {}


def _draft_view(draft_id: str) -> dict:
    d = drafts[draft_id]
    fields = record_fields()
    return {"draft_id": draft_id, "result": d["result"], "human_filled": d["filled"],
            "trace_url": d["trace_url"],
            "required": [n for n, p in fields.items() if p.get("x-crm-required")],
            "enums": {n: [v for v in p["enum"] if v] for n, p in fields.items() if "enum" in p}}


async def vendor_samples(_: Request) -> JSONResponse:
    return JSONResponse({"samples": [
        {"source_id": sid, "source_type": stype, "name": stem.replace("_", " "),
         "document": (config.VENDOR_DIR / "sources" / f"{stem}.md").read_text(encoding="utf-8")}
        for stem, (sid, stype) in SUPPLIED.items()]})


async def vendor_attach(request: Request) -> JSONResponse:
    """Attached files (base64 in JSON) -> one combined source text, shown to the person
    before extraction. Several files are treated as one source for the same vendor."""
    body = await request.json()
    try:
        files = [(str(f["name"]), base64.b64decode(f["data"], validate=True)) for f in body.get("files") or []]
        text, info = await asyncio.to_thread(vendor_documents.combine, files)
    except (KeyError, TypeError, binascii.Error):
        return JSONResponse({"error": "bad upload"}, status_code=400)
    except vendor_documents.DocumentRejected as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    names = " + ".join(i["name"] for i in info)
    return JSONResponse({"text": text, "files": [{k: i[k] for k in ("name", "chars", "source_type")} for i in info],
                         "documents": [{"name": i["name"], "text": i["text"], "source_type": i["source_type"]}
                                       for i in info],
                         "source_id": ("files: " + names)[:120]})


async def vendor_extract(request: Request) -> JSONResponse:
    body = await request.json()
    document = (body.get("document") or "").strip()
    source_type = body.get("source_type")
    docs = body.get("documents") or []
    if (not document and not docs) or source_type not in SOURCE_TYPES:
        return JSONResponse({"error": "a document and a source type are required"}, status_code=400)
    source_id = (body.get("source_id") or "").strip() or f"UI-{uuid.uuid4().hex[:6]}"
    try:
        if docs:
            # Attached files, unedited: one model call per file, merged in code
            # (vendor.extractor.merge decides agreements and conflicts).
            files = [(str(d["name"]), str(d["text"]),
                      d.get("source_type") if d.get("source_type") in SOURCE_TYPES else source_type)
                     for d in docs]
            result, trace_id = await asyncio.to_thread(extract_many_traced, files, source_id, ["ui"])
        else:
            result, trace_id = await asyncio.to_thread(extract_traced, document, source_id, source_type, ["ui"])
    except VendorExtractionError as exc:
        return JSONResponse({"error": f"extraction failed validation: {exc}"}, status_code=422)
    draft_id = uuid.uuid4().hex[:12]
    try:
        trace_url = runtime.langfuse.get_trace_url(trace_id=trace_id)
    except Exception:
        trace_url = None
    drafts[draft_id] = {"result": result, "filled": [], "trace_url": trace_url}
    return JSONResponse(_draft_view(draft_id))


async def vendor_complete(request: Request) -> JSONResponse:
    body = await request.json()
    draft_id = body.get("draft_id")
    if draft_id not in drafts:
        return JSONResponse({"error": "unknown or expired draft; extract again"}, status_code=404)
    try:
        new, filled = complete(drafts[draft_id]["result"], body.get("values") or {})
    except (ValueError, VendorExtractionError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    drafts[draft_id]["result"] = new
    drafts[draft_id]["filled"] += [f for f in filled if f not in drafts[draft_id]["filled"]]
    return JSONResponse(_draft_view(draft_id))


async def vendor_approve(request: Request) -> JSONResponse:
    body = await request.json()
    who = _persona(body.get("caller_id"))
    draft_id = body.get("draft_id")
    if not who:
        return JSONResponse({"error": "unknown persona"}, status_code=400)
    if draft_id not in drafts:
        return JSONResponse({"error": "unknown or expired draft; extract again"}, status_code=404)
    try:
        saved = vendor_store.save(drafts[draft_id]["result"], who[0], drafts[draft_id]["filled"])
    except vendor_store.StoreRefused as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    drafts.pop(draft_id, None)
    return JSONResponse({"saved": saved})


async def vendor_records(_: Request) -> JSONResponse:
    return JSONResponse({"records": vendor_store.records()})


async def vendor_delete(request: Request) -> JSONResponse:
    who = _persona(request.query_params.get("caller_id"))
    if not who:
        return JSONResponse({"error": "unknown persona"}, status_code=400)
    try:
        return JSONResponse(vendor_store.delete(request.path_params["record_id"], who[0]))
    except vendor_store.StoreRefused as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)


# ---------------- Renewal (Workflow 4) ----------------
# Each action opens a RenewalWorkflow for that one call and closes it, exactly as the CLI's
# separate processes do: the run lives in the checkpointer and the database, not in the UI.
# One lock: two clicks must not advance the same paused graph concurrently.
_renewal_lock = threading.Lock()


def _renewal(fn):
    with _renewal_lock, renewal_workflow.RenewalWorkflow() as wf:
        return fn(wf)


def _renewal_state() -> dict:
    snap = _renewal(lambda wf: wf.status())
    snap["inbound_events"] = MockNotifications.events()
    snap["fixtures"] = [e["fixture_id"] for e in MockProvider.manifest()]
    return snap


async def renewal_state(_: Request) -> JSONResponse:
    return JSONResponse(await asyncio.to_thread(_renewal_state))


async def renewal_action(request: Request) -> JSONResponse:
    action = request.path_params["action"]
    body = await request.json()
    try:
        if action == "schedule":
            as_of = date.fromisoformat(str(body.get("as_of")))
            out = await asyncio.to_thread(_renewal, lambda wf: wf.schedule(as_of))
        elif action == "event":
            out = await asyncio.to_thread(_renewal, lambda wf: wf.event(str(body.get("event_id"))))
        elif action == "reply":
            seed = body.get("seed")
            out = await asyncio.to_thread(_renewal, lambda wf: wf.reply(
                fixture_id=body.get("fixture_id") or None, seed=int(seed) if seed not in (None, "") else None))
        elif action == "reset":
            def do_reset():
                with _renewal_lock:
                    renewal_workflow.reset()
                return {"reset": True}
            out = await asyncio.to_thread(do_reset)
        else:
            return JSONResponse({"error": f"unknown action {action}"}, status_code=404)
    except (KeyError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse({"result": out, "state": await asyncio.to_thread(_renewal_state)})


app = Starlette(routes=[
    Route("/", index),
    Route("/api/personas", personas),
    Route("/api/thread", new_thread, methods=["POST"]),
    Route("/api/turn", turn, methods=["POST"]),
    Route("/api/approvals", approvals),
    Route("/api/approvals/{approval_id}", decide, methods=["POST"]),
    Route("/api/vendor/samples", vendor_samples),
    Route("/api/vendor/attach", vendor_attach, methods=["POST"]),
    Route("/api/vendor/extract", vendor_extract, methods=["POST"]),
    Route("/api/vendor/complete", vendor_complete, methods=["POST"]),
    Route("/api/vendor/approve", vendor_approve, methods=["POST"]),
    Route("/api/vendor/records", vendor_records),
    Route("/api/vendor/records/{record_id}", vendor_delete, methods=["DELETE"]),
    Route("/api/renewal/state", renewal_state),
    Route("/api/renewal/{action}", renewal_action, methods=["POST"]),
], lifespan=lifespan)


def _ensure_tool_server() -> subprocess.Popen | None:
    """One command for the whole system: if the tool server is not already up, start it
    as a child process (same as `python -m server.server`) and wait until it is healthy.
    Returns the child to stop on exit, or None if a server was already running.
    The boundary is unchanged: the UI still reaches the tools only over MCP."""
    if asyncio.run(ToolProvider().healthy()):
        print(f"Using the tool server already running at {config.MCP_URL}")
        return None
    print("Starting the tool server (the first start embeds the corpus, about a minute)...")
    child = subprocess.Popen([sys.executable, "-m", "server.server"], cwd=config.ROOT,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(180):
        if child.poll() is not None:
            raise SystemExit("The tool server exited during startup. Run `python -m server.server` "
                             "on its own to see why.")
        if asyncio.run(ToolProvider().healthy(timeout=1.0)):
            print(f"Tool server up at {config.MCP_URL}")
            return child
        time.sleep(1)
    child.terminate()
    raise SystemExit("The tool server did not become healthy within 3 minutes.")


if __name__ == "__main__":
    server = _ensure_tool_server()
    url = f"http://{config.UI_HOST}:{config.UI_PORT}"
    print(f"\nNovaOps is ready -> open {url}   (Ctrl-C to stop)\n")
    threading.Timer(1.5, webbrowser.open, args=[url]).start()
    try:
        uvicorn.run(app, host=config.UI_HOST, port=config.UI_PORT, log_level="warning")
    finally:
        if server is not None:
            server.terminate()
            print("Tool server stopped.")
