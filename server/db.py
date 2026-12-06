"""The operational database (server side).

SQLite, built from the dataset's schema.sql + seed.sql. Adapted from Lesson 14's
server/db.py with two changes:

  1. File-backed (config.DB_PATH), not in-memory. Approvals and writes must
     survive a process restart (Milestone 4), so the store has to outlive the
     process. `reset()` reseeds it; the evaluation harness calls that before
     every independent case (PROJECT-DESCRIPTION §13).
  2. Caller resolution. `resolve_caller()` turns an employee id, supplied by
     application code, into the caller's group and manager status. Manager status
     is DERIVED from the data, not from user_group: a caller is a manager when
     some employee's manager_id is their id (§12; Yael Romano, E018, manages
     people but is UG_REGULAR).

The agent never touches SQL: these functions are reached only through MCP tools.
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import config

# Only non-sensitive profile columns. `systems_allowed_by_role` and `notes` are
# deliberately excluded: entitlement by role is not the same as holding a seat,
# and reading it as one is the W-I-02 trap (§13).
EMPLOYEE_FIELDS = (
    "employee_id, full_name, email, role, department_id, "
    "manager_id, location, employment_type, status, start_date"
)


def reset(db_path: Path | None = None) -> Path:
    """(Re)build the database file from schema.sql + seed.sql. Returns its path."""
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    try:
        conn.executescript((config.DB_SOURCE_DIR / "schema.sql").read_text(encoding="utf-8"))
        conn.executescript((config.DB_SOURCE_DIR / "seed.sql").read_text(encoding="utf-8"))
        conn.commit()
    finally:
        conn.close()
    return path


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    """A fresh connection per call: FastMCP runs sync tools on worker threads."""
    path = Path(db_path or config.DB_PATH)
    if not path.exists():
        reset(path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _rows(sql: str, params: tuple = (), db_path: Path | None = None) -> list[dict]:
    conn = connect(db_path)
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def cite(rows: list[dict], table: str, key: str) -> list[dict]:
    """Give every record a `citation` (db:<table>/<id>) the answer can quote, the same way
    document passages carry `documents/<path>#<section>`. The agent checks every citation
    in an answer against the citations its tools actually returned."""
    return [{"citation": f"db:{table}/{row[key]}", **row} for row in rows]


# --- caller identity ----------------------------------------------------------

@dataclass(frozen=True)
class Caller:
    """Who is asking. Built by application code, never by the model."""

    employee_id: str | None
    user_group: str | None
    is_manager: bool

    @property
    def known(self) -> bool:
        return self.employee_id is not None


ANONYMOUS = Caller(employee_id=None, user_group=None, is_manager=False)


def resolve_caller(employee_id: str | None, db_path: Path | None = None) -> Caller:
    """Resolve an employee id to a Caller. Unknown or missing -> ANONYMOUS,
    which can read unrestricted documents only (fail closed)."""
    if not employee_id:
        return ANONYMOUS
    rows = _rows(
        "SELECT e.employee_id, e.user_group_id, "
        "  EXISTS (SELECT 1 FROM employees r WHERE r.manager_id = e.employee_id) AS is_manager "
        "FROM employees e WHERE e.employee_id = ?",
        (employee_id,),
        db_path,
    )
    if not rows:
        return ANONYMOUS
    row = rows[0]
    return Caller(row["employee_id"], row["user_group_id"], bool(row["is_manager"]))


# --- read tools' engines (unchanged in behavior from Lesson 14) --------------

def get_employee(query: str) -> list[dict]:
    """Employees matching an id, an email, or part of a name. Returns every match:
    the seed has duplicate first names (two Mayas, two Saras)."""
    return cite(_rows(
        f"SELECT {EMPLOYEE_FIELDS} FROM employees "
        "WHERE employee_id = ? OR lower(email) = lower(?) OR lower(full_name) LIKE lower(?) "
        "ORDER BY full_name",
        (query, query, f"%{query}%"),
    ), "employees", "employee_id")


def check_software_subscription(software: str) -> list[dict]:
    """Seat usage for a SaaS subscription, with computed seats_available/over_limit."""
    rows = _rows(
        "SELECT sub.subscription_id, sub.contract_id, sys.system_name, v.vendor_name, "
        "       sub.seat_limit, sub.active_seats, sub.status, sub.renewal_date, sub.annual_cost "
        "FROM software_subscriptions sub "
        "JOIN systems sys ON sub.system_id = sys.system_id "
        "JOIN vendors  v  ON sub.vendor_id = v.vendor_id "
        "WHERE lower(sys.system_name) LIKE lower(?) OR lower(v.vendor_name) LIKE lower(?) "
        "ORDER BY sys.system_name",
        (f"%{software}%", f"%{software}%"),
    )
    for sub in rows:
        sub["seats_available"] = sub["seat_limit"] - sub["active_seats"]
        sub["over_limit"] = sub["active_seats"] > sub["seat_limit"]
        sub["at_or_over_limit"] = sub["active_seats"] >= sub["seat_limit"]
    return cite(rows, "software_subscriptions", "subscription_id")


def list_onboarding_tasks(employee_id: str) -> list[dict]:
    """One employee's onboarding checklist, earliest due date first."""
    return cite(_rows(
        "SELECT task_id, task_type, description, owner_group, status, due_date, related_system_id "
        "FROM onboarding_tasks WHERE employee_id = ? ORDER BY due_date, task_id",
        (employee_id,),
    ), "onboarding_tasks", "task_id")


def check_asset_inventory(asset_type: str = "", location: str = "") -> list[dict]:
    """Hardware assets, optionally filtered by type and/or location (substring)."""
    return cite(_rows(
        "SELECT asset_id, asset_type, model, status, location, employee_id, notes "
        "FROM assets WHERE lower(asset_type) LIKE lower(?) AND lower(location) LIKE lower(?) "
        "ORDER BY asset_type, asset_id",
        (f"%{asset_type}%", f"%{location}%"),
    ), "assets", "asset_id")


def list_employee_tickets(employee_id: str, status: str = "") -> list[dict]:
    """One employee's IT tickets, newest first; optional status filter."""
    return cite(_rows(
        "SELECT ticket_id, category, subcategory, priority, status, subject, description, "
        "       created_at, assigned_team, related_system_id "
        "FROM tickets WHERE employee_id = ? AND lower(status) LIKE lower(?) "
        "ORDER BY created_at DESC",
        (employee_id, f"%{status}%"),
    ), "tickets", "ticket_id")
