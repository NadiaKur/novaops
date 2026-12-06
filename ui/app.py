"""A small browser UI for the agent. Optional and ungraded (§6.6), like scripts/chat.py.

It is one more caller of `AgentRuntime.run_turn`, the same entry point the tests,
the smoke scripts and the eval harness use; it adds no behaviour of its own. The page
shows what a turn returned: the answer, its citations (verified or not), the status,
intent -> scope, the tools that ran, a checklist or handoff when there is one, and a
link to the Langfuse trace.

Choosing a persona stands in for logging in. The caller id and group are application
input passed to `run_turn`, exactly as an authenticated session would pass them; the
model never sees a way to change them.

    python -m ui.app          # starts the tool server too if it is not running,
                              # then opens http://127.0.0.1:8090
"""

import asyncio
import contextlib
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


app = Starlette(routes=[
    Route("/", index),
    Route("/api/personas", personas),
    Route("/api/thread", new_thread, methods=["POST"]),
    Route("/api/turn", turn, methods=["POST"]),
    Route("/api/approvals", approvals),
    Route("/api/approvals/{approval_id}", decide, methods=["POST"]),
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
