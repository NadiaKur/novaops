"""Webex operations: the writes, the approval record, and the seat-assignment gap
(server side, PROJECT-DESCRIPTION §9, Milestone 4).

Three rules hold for every function here:

  1. FIND BEFORE CREATE. Each write first looks for the record it would create and
     returns the existing one (`reused: true`). Rachel Stein already has T001, AR001 and
     AP001; asking again, or replaying the case, adds no row (§6.6 idempotency). The
     find and the insert run in one IMMEDIATE transaction, so two concurrent replays
     cannot both insert.
  2. A WRITE NEEDS A RECORDED APPROVAL. `create_access_request` refuses unless the
     `approvals` table holds an APPROVED row for that employee and system. The agent's
     write gate (`policy.release_writes`) already keeps the tool away from the model
     without one; this is the second lock, so a bypassed gate still writes nothing.
  3. APPROVALS ARE RECORDED BY THEIR APPROVER ONLY. `record_approval` takes the
     approver from the caller identity (the transport header), never from an argument,
     and refuses anyone but the approver named on the row.

Every write appends to `audit_log`. Timestamps use the pinned clock (config.AS_OF).

The approval request is the durable PAUSE: a row in `approvals` plus a link row in
`approval_links` naming the conversation thread it came from. Both live in the SQLite
file, so a pending approval survives the process dying and is resumed by thread id.
"""

import contextvars
import json
import re
import sqlite3
from pathlib import Path

import config
from server.db import cite, connect

# Statuses that mean "this record is still live": a new one would be a duplicate.
OPEN_REQUEST = ("pending", "pending_approval", "blocked", "planned", "approved", "waiting_on_manager")
OPEN_TICKET = ("open", "pending_approval", "planned", "waiting_on_manager", "in_progress")
OPEN_APPROVAL = ("needed", "pending", "approved")

APP_TABLES = """
CREATE TABLE IF NOT EXISTS approval_links (
    approval_id TEXT NOT NULL, thread_id TEXT NOT NULL, handoff_id TEXT,
    employee_id TEXT NOT NULL, system_id TEXT NOT NULL, requested_by TEXT,
    created_at TEXT NOT NULL, PRIMARY KEY (approval_id, thread_id));
"""


# The request id of the MCP call being served (set by server._caller from the header).
REQUEST_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)


class OperationRefused(Exception):
    """A write the rules do not allow. The message says why, for the caller."""


def _now() -> str:
    return f"{config.AS_OF.isoformat()}T12:00:00Z"


def _conn(db_path: Path | None = None) -> sqlite3.Connection:
    conn = connect(db_path)
    conn.executescript(APP_TABLES)
    return conn


def _next_id(conn, table: str, column: str, prefix: str) -> str:
    numbers = [int(m.group(1)) for (v,) in conn.execute(f"SELECT {column} FROM {table}")
               if (m := re.fullmatch(rf"{prefix}(\d+)", v or ""))]
    return f"{prefix}{(max(numbers) if numbers else 0) + 1:03d}"


def _audit(conn, entity_type: str, entity_id: str, event: str, actor: str | None, notes: str) -> None:
    if rid := REQUEST_ID.get():
        notes = f"{notes} [request_id={rid}]"
    conn.execute("INSERT INTO audit_log (event_id, entity_type, entity_id, event_type, "
                 "actor_employee_id, created_at, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
                 (_next_id(conn, "audit_log", "event_id", "EV"), entity_type, entity_id, event,
                  actor, _now(), notes))


def _one(conn, sql: str, params: tuple = ()) -> dict | None:
    row = conn.execute(sql, params).fetchone()
    return dict(row) if row else None


def _system(conn, name: str) -> dict:
    row = _one(conn, "SELECT * FROM systems WHERE lower(system_name) = lower(?) OR system_id = ?",
               (name.strip(), name.strip()))
    if not row:
        raise OperationRefused(f"Unknown system {name!r}.")
    return row


def _employee(conn, employee_id: str) -> dict:
    row = _one(conn, "SELECT employee_id, full_name, department_id, status, systems_allowed_by_role "
                     "FROM employees WHERE employee_id = ?", (employee_id.strip().upper(),))
    if not row:
        raise OperationRefused(f"Unknown employee {employee_id!r}.")
    return row


def _approver_for(conn, system: dict) -> str:
    """The approver of record: the default manager of the system's owning department
    (Webex is owned by IT, whose default manager is E006, the IT Manager)."""
    row = _one(conn, "SELECT default_manager_id FROM departments WHERE name = ? OR department_id = ?",
               (system["default_owner_department"], system["default_owner_department"]))
    if not row or not row["default_manager_id"]:
        raise OperationRefused(f"No approver is defined for {system['system_name']}.")
    return row["default_manager_id"]


def _seats(conn, system_id: str) -> dict | None:
    sub = _one(conn, "SELECT subscription_id, contract_id, seat_limit, active_seats, renewal_date "
                     "FROM software_subscriptions WHERE system_id = ?", (system_id,))
    if sub:
        sub["over_limit"] = sub["active_seats"] > sub["seat_limit"]
        sub["at_or_over_limit"] = sub["active_seats"] >= sub["seat_limit"]
        sub["citation"] = f"db:software_subscriptions/{sub['subscription_id']}"
    return sub


def _open_request(conn, employee_id: str, system_id: str) -> dict | None:
    marks = ",".join("?" * len(OPEN_REQUEST))
    return _one(conn, f"SELECT * FROM access_requests WHERE employee_id = ? AND system_id = ? "
                      f"AND status IN ({marks}) ORDER BY created_at LIMIT 1",
                (employee_id, system_id, *OPEN_REQUEST))


def _intent_key(employee_id: str, system_id: str) -> str:
    """What an approval refers to before any access request exists."""
    return f"intent:{employee_id}:{system_id}"


def _approval_for(conn, employee_id: str, system_id: str, statuses=OPEN_APPROVAL) -> dict | None:
    """The live approval for this employee and system: on their open access request, or
    on the intent to create one."""
    request = _open_request(conn, employee_id, system_id)
    keys = [k for k in (request and request["request_id"], _intent_key(employee_id, system_id)) if k]
    marks, smarks = ",".join("?" * len(keys)), ",".join("?" * len(statuses))
    return _one(conn, f"SELECT * FROM approvals WHERE request_type = 'access_request' "
                      f"AND request_id IN ({marks}) AND status IN ({smarks}) "
                      "ORDER BY CASE status WHEN 'approved' THEN 0 ELSE 1 END, created_at LIMIT 1",
                (*keys, *statuses))


def _cited(row: dict | None, table: str, key: str) -> dict | None:
    return cite([row], table, key)[0] if row else None


# --- reads ----------------------------------------------------------------------

def find_access_requests(employee_id: str, system: str = "", db_path: Path | None = None) -> list[dict]:
    """An employee's access requests (optionally for one system), each with its approvals."""
    conn = _conn(db_path)
    try:
        sql, params = ("SELECT ar.*, s.system_name FROM access_requests ar "
                       "JOIN systems s ON s.system_id = ar.system_id WHERE ar.employee_id = ?",
                       [employee_id.strip().upper()])
        if system:
            sql += " AND (lower(s.system_name) = lower(?) OR s.system_id = ?)"
            params += [system.strip(), system.strip()]
        requests = [dict(r) for r in conn.execute(sql + " ORDER BY ar.created_at", params)]
        for r in requests:
            approvals = [dict(a) for a in conn.execute(
                "SELECT * FROM approvals WHERE request_id IN (?, ?) ORDER BY created_at",
                (r["request_id"], _intent_key(r["employee_id"], r["system_id"])))]
            r["approvals"] = cite(approvals, "approvals", "approval_id")
        return cite(requests, "access_requests", "request_id")
    finally:
        conn.close()


def team_system_access(manager_id: str | None, system: str, db_path: Path | None = None) -> dict:
    """W-I-02. Seat ASSIGNMENTS are not recorded anywhere: the subscription stores counts
    only, and `systems_allowed_by_role` is entitlement, not a seat. So this reports the
    gap explicitly, then what IS recorded for each direct report: entitlement by role,
    access requests, onboarding tasks and open tickets for the system."""
    if not manager_id:
        raise OperationRefused("A team is defined by the caller; no caller was given.")
    conn = _conn(db_path)
    try:
        sys_row = _system(conn, system)
        reports = [dict(r) for r in conn.execute(
            "SELECT employee_id, full_name, role, status, systems_allowed_by_role FROM employees "
            "WHERE manager_id = ? ORDER BY employee_id", (manager_id,))]
        team = []
        for e in reports:
            allowed = json.loads(e.pop("systems_allowed_by_role") or "[]")
            sid = sys_row["system_id"]
            team.append({
                "citation": f"db:employees/{e['employee_id']}", **e,
                "entitled_by_role": sys_row["system_name"] in allowed,
                "access_requests": cite([dict(r) for r in conn.execute(
                    "SELECT request_id, status, decision_reason FROM access_requests "
                    "WHERE employee_id = ? AND system_id = ?", (e["employee_id"], sid))],
                    "access_requests", "request_id"),
                "onboarding_tasks": cite([dict(r) for r in conn.execute(
                    "SELECT task_id, description, status, due_date FROM onboarding_tasks "
                    "WHERE employee_id = ? AND related_system_id = ?", (e["employee_id"], sid))],
                    "onboarding_tasks", "task_id"),
                "open_tickets": cite([dict(r) for r in conn.execute(
                    "SELECT ticket_id, subject, status FROM tickets WHERE employee_id = ? "
                    f"AND related_system_id = ? AND status IN ({','.join('?' * len(OPEN_TICKET))})",
                    (e["employee_id"], sid, *OPEN_TICKET))], "tickets", "ticket_id"),
            })
        return {
            "seat_assignments_recorded": False,
            "notice": (f"NovaOps does not record which employee holds a {sys_row['system_name']} seat: "
                       "the subscription stores only seat counts, and `entitled_by_role` means the "
                       "role MAY use the system, not that a seat is assigned. Do not report anyone "
                       "as holding a seat; report the recorded requests, tasks and tickets instead."),
            "system": sys_row["system_name"],
            "subscription": _seats(conn, sys_row["system_id"]),
            "team": team,
        }
    finally:
        conn.close()


def pending_approvals(approver_id: str | None, db_path: Path | None = None) -> list[dict]:
    """Approvals awaiting this approver, with the threads that are waiting on them."""
    conn = _conn(db_path)
    try:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM approvals WHERE approver_id = ? AND status IN ('needed', 'pending') "
            "ORDER BY created_at", (approver_id,))]
        for r in rows:
            r["links"] = [dict(l) for l in conn.execute(
                "SELECT thread_id, handoff_id, employee_id, system_id, requested_by "
                "FROM approval_links WHERE approval_id = ?", (r["approval_id"],))]
        return cite(rows, "approvals", "approval_id")
    finally:
        conn.close()


def row_counts(db_path: Path | None = None) -> dict[str, int]:
    """For idempotency checks: replaying a case must leave these unchanged."""
    conn = _conn(db_path)
    try:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("access_requests", "approvals", "tickets", "audit_log", "approval_links")}
    finally:
        conn.close()


# --- application-only writes: the approval -------------------------------------------

def request_approval(employee_id: str, system: str, justification: str, requested_by: str | None,
                     thread_id: str, handoff_id: str | None = None,
                     db_path: Path | None = None) -> dict:
    """File the approval request and stop (§9). Find-before-create: an open approval for
    this employee and system (on their access request, or on the intent) is reused. The
    thread is linked to it either way, so the conversation can be resumed from it."""
    conn = _conn(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        emp, sys_row = _employee(conn, employee_id), _system(conn, system)
        sid = sys_row["system_id"]
        request = _open_request(conn, emp["employee_id"], sid)
        approval, created = _approval_for(conn, emp["employee_id"], sid), False
        if approval is None:
            approval_id = _next_id(conn, "approvals", "approval_id", "AP")
            conn.execute("INSERT INTO approvals (approval_id, request_type, request_id, approver_id, "
                         "status, decision_reason, created_at) VALUES (?, 'access_request', ?, ?, "
                         "'pending', ?, ?)",
                         (approval_id, request["request_id"] if request else
                          _intent_key(emp["employee_id"], sid), _approver_for(conn, sys_row),
                          f"Requested: {justification.strip()[:300]}", _now()))
            _audit(conn, "approval", approval_id, "approval_requested", requested_by,
                   f"{sys_row['system_name']} access for {emp['employee_id']}")
            approval, created = _one(conn, "SELECT * FROM approvals WHERE approval_id = ?",
                                     (approval_id,)), True
        conn.execute("INSERT OR IGNORE INTO approval_links (approval_id, thread_id, handoff_id, "
                     "employee_id, system_id, requested_by, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (approval["approval_id"], thread_id, handoff_id, emp["employee_id"], sid,
                      requested_by, _now()))
        conn.commit()
        return {"approval": _cited(approval, "approvals", "approval_id"), "created": created,
                "access_request": _cited(request, "access_requests", "request_id"),
                "employee_id": emp["employee_id"], "system": sys_row["system_name"],
                "subscription": _seats(conn, sid)}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def record_approval(approval_id: str, approver_id: str | None, decision: str, reason: str = "",
                    db_path: Path | None = None) -> dict:
    """Record a human decision. Only the approver named on the row may record it, and a
    decided approval is returned unchanged (recording twice is not two decisions)."""
    if decision not in ("approved", "rejected"):
        raise OperationRefused("decision must be 'approved' or 'rejected'.")
    conn = _conn(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = _one(conn, "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,))
        if not row:
            raise OperationRefused(f"No approval {approval_id!r}.")
        if not approver_id or row["approver_id"] != approver_id:
            raise OperationRefused(f"{approval_id} can be decided only by its approver, "
                                   f"{row['approver_id']}.")
        changed = row["status"] not in ("approved", "rejected")
        if changed:
            conn.execute("UPDATE approvals SET status = ?, decision_reason = ? WHERE approval_id = ?",
                         (decision, reason.strip() or f"{decision} by {approver_id}", approval_id))
            _audit(conn, "approval", approval_id, f"approval_{decision}", approver_id, reason[:300])
        conn.commit()
        row = _one(conn, "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,))
        links = [dict(l) for l in conn.execute(
            "SELECT thread_id, handoff_id, employee_id, system_id, requested_by "
            "FROM approval_links WHERE approval_id = ?", (approval_id,))]
        return {"approval": _cited(row, "approvals", "approval_id"), "changed": changed, "links": links}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# --- model-releasable writes ---------------------------------------------------------

def create_access_request(employee_id: str, system: str, business_justification: str,
                          access_level: str = "standard_user", actor: str | None = None,
                          db_path: Path | None = None) -> dict:
    """Idempotent, and only against a recorded APPROVED approval. An existing open request
    is returned, not duplicated. A new request is `blocked` while the subscription is at
    or over its seat limit: an approval authorizes the request, it does not create a seat."""
    conn = _conn(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        emp, sys_row = _employee(conn, employee_id), _system(conn, system)
        sid = sys_row["system_id"]
        approval = _approval_for(conn, emp["employee_id"], sid, statuses=("approved",))
        if approval is None:
            raise OperationRefused(f"No recorded approval for {sys_row['system_name']} access for "
                                   f"{emp['employee_id']}. Nothing was created.")
        seats = _seats(conn, sid)
        existing = _open_request(conn, emp["employee_id"], sid)
        if existing:
            conn.commit()
            return {"reused": True, "created": False, "access_request": _cited(existing, "access_requests", "request_id"),
                    "approval": _cited(approval, "approvals", "approval_id"), "subscription": seats}
        request_id = _next_id(conn, "access_requests", "request_id", "AR")
        blocked = bool(seats and seats["at_or_over_limit"])
        status = "blocked" if blocked else "pending"
        reason = (f"Approved ({approval['approval_id']}), but {sys_row['system_name']} seats are at the "
                  f"contract limit ({seats['active_seats']} of {seats['seat_limit']})." if blocked
                  else f"Approved ({approval['approval_id']}); awaiting provisioning by IT.")
        conn.execute("INSERT INTO access_requests (request_id, employee_id, system_id, access_level, "
                     "business_justification, status, approver_id, created_at, decision_reason) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (request_id, emp["employee_id"], sid, access_level, business_justification.strip(),
                      status, approval["approver_id"], _now(), reason))
        # The approval was on the intent; point it at the request it authorized.
        conn.execute("UPDATE approvals SET request_id = ? WHERE approval_id = ?",
                     (request_id, approval["approval_id"]))
        _audit(conn, "access_request", request_id, "access_request_created", actor,
               f"{sys_row['system_name']} for {emp['employee_id']}, status {status}")
        conn.commit()
        created = _one(conn, "SELECT * FROM access_requests WHERE request_id = ?", (request_id,))
        return {"reused": False, "created": True, "access_request": _cited(created, "access_requests", "request_id"),
                "approval": _cited(approval, "approvals", "approval_id"), "subscription": seats}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def create_ticket(employee_id: str, system: str, subject: str, description: str,
                  actor: str | None = None, db_path: Path | None = None) -> dict:
    """Idempotent: an open ticket for this employee and system is returned, not duplicated
    (Rachel's Webex problem is T001)."""
    conn = _conn(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        emp, sys_row = _employee(conn, employee_id), _system(conn, system)
        marks = ",".join("?" * len(OPEN_TICKET))
        existing = _one(conn, f"SELECT * FROM tickets WHERE employee_id = ? AND related_system_id = ? "
                              f"AND status IN ({marks}) ORDER BY created_at LIMIT 1",
                        (emp["employee_id"], sys_row["system_id"], *OPEN_TICKET))
        if existing:
            conn.commit()
            return {"reused": True, "created": False, "ticket": _cited(existing, "tickets", "ticket_id")}
        ticket_id = _next_id(conn, "tickets", "ticket_id", "T")
        conn.execute("INSERT INTO tickets (ticket_id, employee_id, category, subcategory, priority, "
                     "status, subject, description, created_at, assigned_team, related_system_id) "
                     "VALUES (?, ?, 'Access', ?, 'medium', 'open', ?, ?, ?, 'IT', ?)",
                     (ticket_id, emp["employee_id"], sys_row["system_name"], subject.strip()[:200],
                      description.strip()[:2000], _now(), sys_row["system_id"]))
        _audit(conn, "ticket", ticket_id, "ticket_created", actor, subject[:200])
        conn.commit()
        created = _one(conn, "SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,))
        return {"reused": False, "created": True, "ticket": _cited(created, "tickets", "ticket_id")}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
