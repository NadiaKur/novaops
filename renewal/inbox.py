"""The renewal inbox: how the request plane hands work to the event plane (§16).

The API only ENQUEUES (a schedule tick, an internal event id, a provider reply fixture id);
the renewal worker, a separate process and container, drains the inbox in order and runs the
workflow. An item is claimed before it runs (pending -> processing -> done / failed). If the
worker dies mid-item, the next worker start puts `processing` items back to `pending`: safe
because every renewal write is idempotent (store.py), so running an item twice writes
nothing twice.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from renewal import store

TABLE = """
CREATE TABLE IF NOT EXISTS renewal_inbox (
    inbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,                      -- schedule / event / reply
    payload_json TEXT NOT NULL,
    state TEXT NOT NULL,                     -- pending / processing / done / failed
    result_json TEXT,
    queued_at_wall TEXT NOT NULL,            -- operational time, not the business clock
    finished_at_wall TEXT);
"""


def _wall() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def enqueue(kind: str, payload: dict, db_path: Path | None = None) -> int:
    with store.connect(db_path) as conn:
        conn.executescript(TABLE)
        cur = conn.execute("INSERT INTO renewal_inbox (kind, payload_json, state, queued_at_wall) VALUES (?,?,?,?)",
                           (kind, json.dumps(payload), "pending", _wall()))
        return cur.lastrowid


def recover(db_path: Path | None = None) -> int:
    """Items a dead worker left mid-run go back to pending."""
    with store.connect(db_path) as conn:
        conn.executescript(TABLE)
        return conn.execute("UPDATE renewal_inbox SET state = 'pending' WHERE state = 'processing'").rowcount


def claim(db_path: Path | None = None) -> dict | None:
    with store.connect(db_path) as conn:
        conn.executescript(TABLE)
        row = store.row(conn, "SELECT * FROM renewal_inbox WHERE state = 'pending' ORDER BY inbox_id LIMIT 1")
        if row is None:
            return None
        if conn.execute("UPDATE renewal_inbox SET state = 'processing' WHERE inbox_id = ? AND state = 'pending'",
                        (row["inbox_id"],)).rowcount != 1:
            return None
        return {**row, "payload": json.loads(row["payload_json"])}


def finish(inbox_id: int, ok: bool, result, db_path: Path | None = None) -> None:
    with store.connect(db_path) as conn:
        conn.execute("UPDATE renewal_inbox SET state = ?, result_json = ?, finished_at_wall = ? WHERE inbox_id = ?",
                     ("done" if ok else "failed", json.dumps(result, default=str)[:20000], _wall(), inbox_id))


def recent(limit: int = 20, db_path: Path | None = None) -> list[dict]:
    with store.connect(db_path) as conn:
        conn.executescript(TABLE)
        return store.rows(conn, "SELECT inbox_id, kind, payload_json, state, queued_at_wall, finished_at_wall "
                                "FROM renewal_inbox ORDER BY inbox_id DESC LIMIT ?", (limit,))
