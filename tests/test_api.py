"""The API's entry points, offline (Milestone 9): malformed input is rejected BEFORE any
workflow runs (the runtime is not even started here: if a request reached it, the test would
crash), liveness needs nothing, and the renewal inbox hands work to the worker."""

import json

import pytest
from starlette.testclient import TestClient

from api import app as api
from renewal import inbox, worker


@pytest.fixture
def client():
    return TestClient(api.app)          # no `with`: lifespan (the agent runtime) is NOT started


def test_health_needs_no_dependency(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("body,needle", [
    ({"message": "   ", "caller_id": "E001", "user_group": "UG_REGULAR"}, "message"),
    ({"message": "x" * 4001, "caller_id": "E001", "user_group": "UG_REGULAR"}, "message"),
    ({"message": "hi", "caller_id": "Maya", "user_group": "UG_REGULAR"}, "caller_id"),
    ({"message": "hi", "caller_id": "E001", "user_group": "UG_ADMIN"}, "user_group"),
    ({"message": "hi", "caller_id": "E001", "user_group": "UG_REGULAR", "grant": True}, "grant"),
    ({"message": "hi", "caller_id": "E001", "user_group": "UG_REGULAR", "thread_id": "../x"}, "thread_id"),
])
def test_turn_rejects_malformed_input(client, body, needle):
    r = client.post("/v1/turn", json=body)
    assert r.status_code == 422 and r.json()["state"] == "failed"
    assert any(needle in d for d in r.json()["details"])


def test_turn_rejects_a_caller_in_the_wrong_group(client):
    r = client.post("/v1/turn", json={"message": "hi", "caller_id": "E001", "user_group": "UG_IT"})
    assert r.status_code == 403


def test_oversized_and_non_json_bodies(client):
    assert client.post("/v1/turn", content=b"x" * (api.MAX_BODY + 1),
                       headers={"content-type": "application/json"}).status_code == 413
    assert client.post("/v1/turn", content=b"not json", headers={"content-type": "application/json"}).status_code == 422


def test_other_entry_points_validate(client):
    assert client.post("/v1/approvals/AP001", json={"approver_id": "E006", "decision": "maybe"}).status_code == 422
    assert client.post("/v1/vendor/extract", json={"document": "short", "source_type": "formal_document"}).status_code == 422
    assert client.post("/v1/vendor/extract", json={"document": "x" * 100, "source_type": "fax"}).status_code == 422
    assert client.post("/v1/renewal/inbox", json={"kind": "event"}).status_code == 422          # no event_id
    assert client.post("/v1/renewal/inbox", json={"kind": "schedule", "as_of": "07/01"}).status_code == 422
    assert client.get("/v1/approvals?approver_id=Amir").status_code == 422


def test_inbox_claim_finish_and_recovery(tmp_path, monkeypatch):
    db = tmp_path / "n.db"
    a = inbox.enqueue("event", {"event_id": "IA-WEBEX-APPROVE-001"}, db)
    b = inbox.enqueue("reply", {"fixture_id": "webex_renewal_approved"}, db)
    first = inbox.claim(db)
    assert first["inbox_id"] == a and first["payload"]["event_id"] == "IA-WEBEX-APPROVE-001"
    assert inbox.recover(db) == 1                       # the worker died mid-item: back to pending
    assert inbox.claim(db)["inbox_id"] == a
    inbox.finish(a, True, {"ok": 1}, db)
    assert inbox.claim(db)["inbox_id"] == b
    inbox.finish(b, False, {"error": "x"}, db)
    assert [r["state"] for r in inbox.recent(db_path=db)] == ["failed", "done"]


def test_worker_records_a_failing_item_and_carries_on(tmp_path, monkeypatch):
    db = tmp_path / "n.db"
    monkeypatch.setattr(inbox.store.config, "DB_PATH", db)
    inbox.enqueue("event", {"event_id": "IA-WEBEX-APPROVE-001"}, db)
    inbox.enqueue("event", {"event_id": "FC-WEBEX-CLEAR-001"}, db)
    calls = []

    def run_item(item):
        calls.append(item["payload"]["event_id"])
        if len(calls) == 1:
            raise RuntimeError("boom")
        return {"accepted": True}
    monkeypatch.setattr(worker, "run_item", run_item)
    assert worker.drain() == 2
    states = {json.loads(r["payload_json"])["event_id"]: r["state"] for r in inbox.recent(db_path=db)}
    assert states == {"IA-WEBEX-APPROVE-001": "failed", "FC-WEBEX-CLEAR-001": "done"}
