"""Renewal's application tables: the persistence contract of §11, and the test oracle.

Design (README, "Renewal", decision R1): the run's CONTROL FLOW is a LangGraph graph whose
state lives in a SQLite checkpointer (var/renewal_checkpoints.db) and pauses with
interrupt(); every BUSINESS FACT is a row here, in the NovaOps database itself. Persisted
records, not graph messages, are what the tests and the evals read (§11 "Persisted records,
not in-memory messages, are the test oracle").

Every write is idempotent by a natural key, so a node that re-runs after the process died
between its write and its checkpoint writes nothing twice:

  renewal_cases       (contract_id, as_of)       one assessment per contract per scheduled run
  renewal_runs        run_id                     RR-WEBEX-2026: contract, stage, status, trace
  renewal_events      event_id                   processed inbound events (= idempotency keys)
  renewal_outbox      dedupe_key                 every outbound message and its delivery status
  renewal_replies     message_id                 the provider reply, extraction and verdict
  renewal_agreements  run_id                     the recorded agreement, SEPARATE from the terms
                                                 in effect, with its effective date
  audit_log           deterministic event_id     the applied update's audit identity

Standalone like Vendor: plain sqlite3 on the NovaOps database, nothing from server/.
"""

import contextlib
import json
import sqlite3
from pathlib import Path

import config

TABLES = """
CREATE TABLE IF NOT EXISTS renewal_cases (
    contract_id TEXT NOT NULL, as_of TEXT NOT NULL,
    vendor_name TEXT NOT NULL, end_date TEXT NOT NULL,
    review_opens TEXT NOT NULL, notice_deadline TEXT NOT NULL,
    urgent INTEGER NOT NULL, notice_overdue INTEGER NOT NULL, expired INTEGER NOT NULL,
    facts_json TEXT NOT NULL,                    -- what the model was shown, computed in code
    model_action TEXT, action TEXT NOT NULL,     -- proposed by the model / final after code rules
    override_reason TEXT,
    rationale TEXT NOT NULL, uncertainty TEXT NOT NULL,
    owner TEXT NOT NULL, next_action TEXT NOT NULL,
    run_id TEXT,
    PRIMARY KEY (contract_id, as_of));
CREATE TABLE IF NOT EXISTS renewal_runs (
    run_id TEXT PRIMARY KEY, contract_id TEXT NOT NULL UNIQUE,
    stage TEXT NOT NULL, status TEXT NOT NULL,
    approver_id TEXT NOT NULL,
    proposed_scope_json TEXT NOT NULL,
    recommendation_json TEXT NOT NULL,
    trace_id TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    note TEXT);
CREATE TABLE IF NOT EXISTS renewal_events (
    event_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_type TEXT NOT NULL,
    actor_employee_id TEXT, decision TEXT NOT NULL,
    approved_scope_json TEXT, approval_id TEXT,
    channel TEXT, reason TEXT, decided_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS renewal_outbox (
    outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedupe_key TEXT NOT NULL UNIQUE,
    run_id TEXT, port TEXT NOT NULL, channel TEXT NOT NULL, kind TEXT NOT NULL,
    recipient_id TEXT, recipient TEXT NOT NULL,
    subject TEXT NOT NULL, body TEXT NOT NULL,
    status TEXT NOT NULL,                        -- sent / uncertain (never "sent" unconfirmed)
    message_id TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS renewal_replies (
    message_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, fixture_id TEXT,
    received_at TEXT NOT NULL, raw TEXT NOT NULL,
    extracted_json TEXT, outcome TEXT NOT NULL,  -- recorded / human_review / invalid
    reasons_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS renewal_agreements (
    run_id TEXT PRIMARY KEY, contract_id TEXT NOT NULL, subscription_id TEXT NOT NULL,
    message_id TEXT NOT NULL, confirmation_id TEXT NOT NULL,
    seat_limit INTEGER NOT NULL, annual_cost_usd INTEGER NOT NULL,
    term_start_date TEXT NOT NULL, term_end_date TEXT NOT NULL,
    status TEXT NOT NULL,                        -- confirmed_awaiting_effective / applied
    recorded_at TEXT NOT NULL, applied_at TEXT, audit_event_id TEXT);
"""

RENEWAL_TABLES = ("renewal_cases", "renewal_runs", "renewal_events", "renewal_outbox",
                  "renewal_replies", "renewal_agreements")


@contextlib.contextmanager
def connect(db_path: Path | None = None):
    """One connection per unit of work: commit on success, roll back on error, always closed."""
    conn = sqlite3.connect(db_path or config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(TABLES)
        with conn:
            yield conn
    finally:
        conn.close()


def rows(conn, sql: str, params: tuple = ()) -> list[dict]:
    return [dict(r) for r in conn.execute(sql, params)]


def row(conn, sql: str, params: tuple = ()) -> dict | None:
    r = conn.execute(sql, params).fetchone()
    return dict(r) if r else None


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def loads(text: str | None):
    return json.loads(text) if text else None


# -- runs --------------------------------------------------------------------------------

def set_stage(conn, run_id: str, stage: str, status: str, at: str, note: str | None = None) -> None:
    conn.execute("UPDATE renewal_runs SET stage = ?, status = ?, updated_at = ?, note = ? WHERE run_id = ?",
                 (stage, status, at, note, run_id))


def run(conn, run_id: str) -> dict | None:
    return row(conn, "SELECT * FROM renewal_runs WHERE run_id = ?", (run_id,))


# -- the outbox: written for every outbound message, deduplicated by key ------------------

def outbox_add(conn, *, dedupe_key: str, run_id: str | None, port: str, channel: str, kind: str,
               recipient_id: str | None, recipient: str, subject: str, body: str, status: str,
               message_id: str | None, at: str) -> bool:
    """True if the message is new; False if this key was already written (a replay)."""
    cur = conn.execute(
        "INSERT OR IGNORE INTO renewal_outbox (dedupe_key, run_id, port, channel, kind, recipient_id, "
        "recipient, subject, body, status, message_id, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (dedupe_key, run_id, port, channel, kind, recipient_id, recipient, subject, body, status,
         message_id, at))
    return cur.rowcount == 1


def outbox_has(conn, dedupe_key: str) -> bool:
    return row(conn, "SELECT 1 AS x FROM renewal_outbox WHERE dedupe_key = ?", (dedupe_key,)) is not None


def audit(conn, event_id: str, entity_type: str, entity_id: str, event_type: str,
          actor: str | None, at: str, notes: str) -> None:
    """audit_log row with a deterministic id: a replay finds it and writes nothing."""
    conn.execute("INSERT OR IGNORE INTO audit_log (event_id, entity_type, entity_id, event_type, "
                 "actor_employee_id, created_at, notes) VALUES (?,?,?,?,?,?,?)",
                 (event_id, entity_type, entity_id, event_type, actor, at, notes))


def snapshot(db_path: Path | None = None, run_id: str | None = None) -> dict:
    """Everything a reader needs to see what happened, from persisted records only."""
    with connect(db_path) as conn:
        runs = rows(conn, "SELECT * FROM renewal_runs ORDER BY run_id")
        rid = run_id or (runs[0]["run_id"] if runs else None)
        return {
            "cases": rows(conn, "SELECT contract_id, as_of, vendor_name, end_date, notice_deadline, urgent, "
                                "notice_overdue, expired, model_action, action, override_reason, rationale, "
                                "uncertainty, owner, next_action, run_id FROM renewal_cases "
                                "ORDER BY as_of, end_date"),
            "runs": runs,
            "events": rows(conn, "SELECT * FROM renewal_events WHERE run_id = ? ORDER BY decided_at", (rid,)),
            "outbox": rows(conn, "SELECT * FROM renewal_outbox ORDER BY outbox_id"),
            "replies": rows(conn, "SELECT message_id, run_id, fixture_id, received_at, extracted_json, outcome, "
                                  "reasons_json FROM renewal_replies ORDER BY received_at"),
            "agreements": rows(conn, "SELECT * FROM renewal_agreements"),
            "subscription": row(conn, "SELECT subscription_id, seat_limit, active_seats, annual_cost, "
                                      "renewal_date, status FROM software_subscriptions WHERE contract_id = "
                                      "(SELECT contract_id FROM renewal_runs WHERE run_id = ?)", (rid,)),
            "contract": row(conn, "SELECT contract_id, start_date, end_date, annual_cost, status FROM contracts "
                                  "WHERE contract_id = (SELECT contract_id FROM renewal_runs WHERE run_id = ?)",
                            (rid,)),
            "approvals": rows(conn, "SELECT approval_id, request_type, status, decision_reason FROM approvals "
                                    "WHERE approval_id IN ('AP001','AP002')"),
            "audit": rows(conn, "SELECT * FROM audit_log WHERE event_id LIKE 'RNW-%' ORDER BY created_at, event_id"),
        }
