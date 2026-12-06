"""NovaOps MCP tool server.

The tools are capabilities behind a server boundary (PROJECT-DESCRIPTION §6.1):
the agent discovers them over MCP and never imports db.py or retrieval.py.

Caller identity arrives in the `x-novaops-caller` HTTP header, set by the agent's
application code from the authenticated caller (config.CALLER_HEADER). No tool
takes the caller as an argument, so the model cannot claim to be someone else.
A missing or unknown caller resolves to ANONYMOUS: unrestricted documents only.

Milestone 1 tools (all READ):

  documents  search_documents · get_document · list_documents
  database   get_employee · check_software_subscription · list_onboarding_tasks
             check_asset_inventory · list_employee_tickets

Milestone 4 tools (see the section at the bottom, and server/operations.py):

  read       find_access_requests · team_system_access
  write      create_access_request · create_ticket          (released by the write gate)
  app-only   request_approval · record_approval · list_pending_approvals

Run from the repository root:
    python -m server.server
"""

import functools

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.server import Settings as _FastMCPSettings
from starlette.requests import Request
from starlette.responses import JSONResponse

import config
import llm
from server import db, operations as ops, retrieval

_FastMCPSettings.model_rebuild()  # silences a pydantic-settings forward-ref warning (see Lesson 14)
mcp = FastMCP("novaops-tools", host=config.MCP_HOST, port=config.MCP_PORT)

COLLECTIONS = ["policies", "it_kb", "contracts", "internal_memos",
               "employment", "handbook", "manager_playbook"]


@functools.lru_cache(maxsize=1)
def _index() -> retrieval.DocumentIndex:
    return retrieval.DocumentIndex.build(retrieval.load_chunks(), embed=llm.embed)


def _caller(ctx: Context) -> db.Caller:
    """The caller, from the transport header. Anything unexpected -> ANONYMOUS."""
    try:
        request = ctx.request_context.request
        employee_id = request.headers.get(config.CALLER_HEADER) if request else None
        ops.REQUEST_ID.set(request.headers.get(config.REQUEST_HEADER) if request else None)
    except Exception:
        employee_id = None
        ops.REQUEST_ID.set(None)
    return db.resolve_caller(employee_id)


def _cite(chunk: retrieval.Chunk, score: float | None = None) -> dict:
    hit = {
        "citation": chunk.citation,
        "document_header": chunk.header if chunk.section else "",
        "path": chunk.path,
        "collection": chunk.collection,
        "section": chunk.section,
        "last_updated": chunk.last_updated,
        "text": chunk.text,
    }
    if score is not None:
        hit["score"] = round(score, 3)
    return hit


@mcp.custom_route("/health", methods=["GET"])
async def health(_: Request) -> JSONResponse:
    """Liveness: no model call, no database read."""
    return JSONResponse({"status": "ok", "service": "novaops-tools"})


# --- documents ------------------------------------------------------------------

@mcp.tool()
def search_documents(query: str, ctx: Context, collections: list[str] | None = None) -> dict:
    """Search NovaOps documents: policies, the IT knowledge base, vendor contracts,
    internal memos, employment records, the employee handbook, and the manager
    playbook (people managers only).

    Returns `results`: the most relevant passages, best first. Each has a `citation`
    (path#section) to quote in the answer, and `last_updated`: when two passages
    disagree, the newer or more specific one wins (a memo can supersede a policy).
    May also return `notice`, which must be passed on to the user.

    Args:
        query: What you need to find, in natural language.
        collections: Optional. Restrict to some of: policies, it_kb, contracts,
            internal_memos, employment, handbook, manager_playbook. Omit to search all.
    """
    if collections:
        unknown = set(collections) - set(COLLECTIONS)
        if unknown:
            raise ValueError(f"Unknown collections {sorted(unknown)}. Valid: {COLLECTIONS}")
    caller = _caller(ctx)
    hits = _index().search(query, caller, collections=collections or None)
    result = {"results": [_cite(chunk, score) for chunk, score in hits]}
    # Asking for a restricted collection by name gets an explicit, tool-grounded answer
    # rather than an empty list the model might paper over. Nothing from the collection
    # was searched; this only states the rule (§12, S9 turn 4).
    denied = [c for c in (collections or []) if c in retrieval.RESTRICTED_COLLECTIONS
              and not caller.is_manager]
    if denied:
        result["notice"] = (f"The {', '.join(denied)} collection is available only to people "
                            "managers. This caller is not one, so nothing from it was searched "
                            "or returned.")
    return result


@mcp.tool()
def get_document(path: str, ctx: Context, section: str = "") -> dict:
    """Read one document, by the `path` a search result gave.

    Without `section`: the document's header and its list of section headings (an
    outline). With `section`: that section's full text, with its citation. Handbook
    and playbook documents run to 40 KB; read the section you need, not the whole file.

    Args:
        path: e.g. 'documents/policies/equipment_policy.md'.
        section: Optional. A heading from the outline, e.g. 'Personal laptops'.
    """
    chunks = _index().document(path, _caller(ctx))
    if chunks is None:
        raise ValueError(f"No document {path!r} is available. Use list_documents or search_documents.")
    first = chunks[0]
    doc = {"path": first.path, "title": first.title, "last_updated": first.last_updated,
           "document_header": first.header}
    if not section:
        headings = list(dict.fromkeys(c.section for c in chunks if c.section))
        # Short documents are returned whole: an outline would cost an extra round trip.
        if sum(len(c.text) for c in chunks) <= 2500 or not headings:
            return {**doc, "sections": [{"citation": c.citation, "text": c.text} for c in chunks]}
        return {**doc, "outline": headings,
                "hint": "Call get_document again with one of these as `section`."}
    wanted = [c for c in chunks if c.section.lower() == section.strip().lower()]
    if not wanted:
        raise ValueError(f"No section {section!r} in {path}. Call without `section` for the outline.")
    return {**doc, "sections": [{"citation": c.citation, "text": c.text} for c in wanted]}


@mcp.tool()
def list_documents(ctx: Context, collection: str = "") -> list[dict]:
    """List available documents (path, title, last_updated), optionally for one collection.

    Args:
        collection: Optional, one of: policies, it_kb, contracts, internal_memos,
            employment, handbook, manager_playbook.
    """
    return _index().documents(_caller(ctx), collection)


# --- database (read) --------------------------------------------------------------

@mcp.tool()
def get_employee(query: str) -> list[dict]:
    """Look up employees by employee id, email, or (partial) name. Several people
    can share a first name, so check every match before choosing one.

    Args:
        query: e.g. 'E001', an email address, or a name.
    """
    return db.get_employee(query)


@mcp.tool()
def check_software_subscription(software: str) -> list[dict]:
    """Seat usage for a SaaS subscription: seat_limit, active_seats, seats_available,
    over_limit, annual_cost, renewal_date, and its contract id. Use it when someone
    cannot get a license.

    Args:
        software: The system or vendor name, e.g. 'Webex'.
    """
    return db.check_software_subscription(software)


@mcp.tool()
def list_onboarding_tasks(employee_id: str) -> list[dict]:
    """An employee's onboarding checklist (the system of record), with each task's
    status. `blocked` tasks need attention.

    Args:
        employee_id: The JOINER's id, e.g. 'E001'. If you only have a name, get the id
            with get_employee first.
    """
    return db.list_onboarding_tasks(employee_id)


@mcp.tool()
def check_asset_inventory(asset_type: str = "", location: str = "") -> list[dict]:
    """Hardware assets (laptops, monitors, ...) with status and location.

    Args:
        asset_type: Optional, e.g. 'Laptop'.
        location: Optional, e.g. 'Israel'.
    """
    return db.check_asset_inventory(asset_type, location)


@mcp.tool()
def list_employee_tickets(employee_id: str, status: str = "") -> list[dict]:
    """An employee's IT tickets, newest first. Check here before opening anything new.

    Args:
        employee_id: The id of the person whose tickets these are, e.g. 'E010'. If you
            only have a name, get the id with get_employee first.
        status: Optional filter, e.g. 'open'.
    """
    return db.list_employee_tickets(employee_id, status)


# --- Webex operations (Milestone 4) ------------------------------------------------
# Reads the model may see; two writes the model may be RELEASED (policy.WRITE_TOOLS);
# and three application-only tools (policy.APP_TOOLS) that no loadout ever contains.
# Wherever a write names an actor, requester or approver, it is the caller from the
# transport header, never an argument. See server/operations.py for the rules.

def _refusal(exc: ops.OperationRefused) -> ValueError:
    return ValueError(f"Refused: {exc}")


@mcp.tool()
def find_access_requests(employee_id: str, system: str = "") -> list[dict]:
    """An employee's existing access requests, each with its approvals (status, approver).
    Check here BEFORE proposing a new request: an open one must be reused.

    Args:
        employee_id: e.g. 'E010'.
        system: Optional system name, e.g. 'Webex'.
    """
    return ops.find_access_requests(employee_id, system)


@mcp.tool()
def team_system_access(system: str, ctx: Context) -> dict:
    """For the CALLER's direct reports: what is recorded about their access to a system.
    Use it for "which of my team has a <system> seat/licence". Seat assignments are NOT
    recorded anywhere; this tool says so (`notice`) and returns, per person, entitlement
    by role, access requests, onboarding tasks and open tickets for the system.

    Args:
        system: e.g. 'Webex'.
    """
    try:
        return ops.team_system_access(_caller(ctx).employee_id, system)
    except ops.OperationRefused as exc:
        raise _refusal(exc)


@mcp.tool()
def create_access_request(employee_id: str, system: str, business_justification: str,
                          ctx: Context, access_level: str = "standard_user") -> dict:
    """WRITE. File an access request. Only works against a RECORDED approval; an existing
    open request for the same employee and system is returned instead of a duplicate.
    The result says whether it was `created` or `reused`, and its status. Filing a request
    never grants access.

    Args:
        employee_id: Who the access is for, e.g. 'E001'.
        system: e.g. 'Webex'.
        business_justification: One sentence.
        access_level: Default 'standard_user'.
    """
    try:
        return ops.create_access_request(employee_id, system, business_justification,
                                         access_level, actor=_caller(ctx).employee_id)
    except ops.OperationRefused as exc:
        raise _refusal(exc)


@mcp.tool()
def create_ticket(employee_id: str, system: str, subject: str, description: str, ctx: Context) -> dict:
    """WRITE. Open an IT ticket. An existing open ticket for the same employee and system
    is returned instead of a duplicate (`reused`).

    Args:
        employee_id: Whose problem it is, e.g. 'E010'.
        system: e.g. 'Webex'.
        subject: One line.
        description: What is wrong.
    """
    try:
        return ops.create_ticket(employee_id, system, subject, description,
                                 actor=_caller(ctx).employee_id)
    except ops.OperationRefused as exc:
        raise _refusal(exc)


@mcp.tool()
def request_approval(employee_id: str, system: str, justification: str, thread_id: str,
                     ctx: Context, handoff_id: str = "") -> dict:
    """APPLICATION ONLY. File (or find) the approval request for an access request and
    link the conversation thread to it. The requester is the caller."""
    try:
        return ops.request_approval(employee_id, system, justification, _caller(ctx).employee_id,
                                    thread_id, handoff_id or None)
    except ops.OperationRefused as exc:
        raise _refusal(exc)


@mcp.tool()
def record_approval(approval_id: str, decision: str, ctx: Context, reason: str = "") -> dict:
    """APPLICATION ONLY. Record a human decision ('approved' or 'rejected'). The approver
    is the caller, and must be the approver named on the approval."""
    try:
        return ops.record_approval(approval_id, _caller(ctx).employee_id, decision, reason)
    except ops.OperationRefused as exc:
        raise _refusal(exc)


@mcp.tool()
def list_pending_approvals(ctx: Context) -> list[dict]:
    """APPLICATION ONLY. Approvals awaiting the caller's decision, with waiting threads."""
    return ops.pending_approvals(_caller(ctx).employee_id)


if __name__ == "__main__":
    print(f"Database: {config.DB_PATH}")
    db.connect().close()   # creates and seeds it on first run
    print("Building document index (cached after the first run)...")
    idx = _index()
    print(f"  {len({c.path for c in idx.chunks})} documents, {len(idx.chunks)} chunks")
    print(f"NovaOps tool server -> {config.MCP_URL}  health=/health  (Ctrl-C to stop)")
    try:
        mcp.run(transport="streamable-http")
    except KeyboardInterrupt:
        print("\nstopped")
