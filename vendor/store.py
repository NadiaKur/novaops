"""Approved vendor records, saved to the database (an extension beyond §10, which stops at
returning a validated record; added for the UI's review-and-approve step).

Decisions (README, "Vendor"):
  - a NEW table, `vendor_records`, with every CRM field. The seeded `vendors` table has five
    columns and the agent reads it, so it is left untouched: Maya and Webex answer exactly
    as before;
  - a record is saved only when NO required field is missing: a human fills the gaps in the
    UI (extractor.complete), never the model. Enforced here, not only by the button;
  - saving and deleting each write an `audit_log` row (who, when). Delete is a real delete,
    after a confirmation in the UI, and the audit row keeps the trace of it.
  - find before create: the same vendor and term cannot be saved twice.

Standalone like the extractor: plain sqlite3 on config.DB_PATH, nothing from server/.
Reseeding the database (`python -m scripts.reset_db`, or the evals, which reseed per §13)
starts it empty again.
"""

import contextlib
import json
import re
import sqlite3
from pathlib import Path

import config
from vendor.extractor import record_fields

TABLE = """
CREATE TABLE IF NOT EXISTS vendor_records (
    record_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL, source_type TEXT NOT NULL,
    record_json TEXT NOT NULL,
    vendor_name TEXT NOT NULL, contract_start_date TEXT NOT NULL,
    human_filled TEXT NOT NULL,          -- JSON list of fields a person entered
    conflicts TEXT NOT NULL,             -- JSON list, as extracted
    approved_by TEXT NOT NULL, approved_at TEXT NOT NULL,
    UNIQUE (vendor_name, contract_start_date));
"""


class StoreRefused(Exception):
    """The save or delete is not allowed; the message says why."""


def _now() -> str:
    return f"{config.AS_OF.isoformat()}T12:00:00Z"          # the pinned clock


@contextlib.contextmanager
def _conn(db_path: Path | None = None):
    """One connection per call: commit on success, roll back on error, always closed."""
    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(TABLE)
        with conn:
            yield conn
    finally:
        conn.close()


def _next_id(conn, table: str, column: str, prefix: str) -> str:
    numbers = [int(m.group(1)) for (v,) in conn.execute(f"SELECT {column} FROM {table}")
               if (m := re.fullmatch(rf"{prefix}(\d+)", v or ""))]
    return f"{prefix}{(max(numbers) if numbers else 0) + 1:03d}"


def _audit(conn, record_id: str, event: str, actor: str, notes: str) -> None:
    conn.execute("INSERT INTO audit_log (event_id, entity_type, entity_id, event_type, "
                 "actor_employee_id, created_at, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
                 (_next_id(conn, "audit_log", "event_id", "EV"), "vendor_record", record_id,
                  event, actor, _now(), notes[:300]))


def _row(r: sqlite3.Row) -> dict:
    return {"record_id": r["record_id"], "source_id": r["source_id"], "source_type": r["source_type"],
            "record": json.loads(r["record_json"]), "human_filled": json.loads(r["human_filled"]),
            "conflicts": json.loads(r["conflicts"]), "approved_by": r["approved_by"],
            "approved_at": r["approved_at"]}


def save(result: dict, approved_by: str, human_filled: list[str], db_path: Path | None = None) -> dict:
    """Save an approved, complete record. Refuses a record with missing required fields
    and a vendor + term that is already saved."""
    if not approved_by:
        raise StoreRefused("an approver is required")
    if result["missing_required_fields"]:
        raise StoreRefused("required fields are still missing: "
                           + ", ".join(result["missing_required_fields"]))
    record = result["record"]
    if set(record) != set(record_fields()):
        raise StoreRefused("the record does not have the CRM schema's fields")
    with _conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT record_id FROM vendor_records WHERE lower(vendor_name) = lower(?) "
            "AND contract_start_date = ?", (record["vendor_name"], record["contract_start_date"])).fetchone()
        if existing:
            raise StoreRefused(f"{record['vendor_name']} for a term starting {record['contract_start_date']} "
                               f"is already saved as {existing['record_id']}; delete it first to replace it")
        record_id = _next_id(conn, "vendor_records", "record_id", "VR")
        conn.execute("INSERT INTO vendor_records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (record_id, result["source_id"], result["source_type"], json.dumps(record),
                      record["vendor_name"], record["contract_start_date"], json.dumps(human_filled),
                      json.dumps(result["conflicts"]), approved_by, _now()))
        _audit(conn, record_id, "vendor_record_approved", approved_by,
               f"{record['vendor_name']} from {result['source_id']}"
               + (f"; filled by a person: {', '.join(human_filled)}" if human_filled else ""))
        return _row(conn.execute("SELECT * FROM vendor_records WHERE record_id = ?", (record_id,)).fetchone())


def records(db_path: Path | None = None) -> list[dict]:
    with _conn(db_path) as conn:
        return [_row(r) for r in conn.execute("SELECT * FROM vendor_records ORDER BY record_id")]


def delete(record_id: str, actor: str, db_path: Path | None = None) -> dict:
    """Delete a saved record; the audit row records who removed what."""
    if not actor:
        raise StoreRefused("an actor is required")
    with _conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM vendor_records WHERE record_id = ?", (record_id,)).fetchone()
        if not row:
            raise StoreRefused(f"no vendor record {record_id}")
        conn.execute("DELETE FROM vendor_records WHERE record_id = ?", (record_id,))
        _audit(conn, record_id, "vendor_record_deleted", actor, f"{row['vendor_name']} deleted")
        return {"deleted": record_id, "vendor_name": row["vendor_name"]}
