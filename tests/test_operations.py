"""Webex operations at the data layer (offline, a throwaway copy of the seed database).

These are the properties Milestone 4 is "done when" about, checked without a model:
replaying creates no second row, nothing is written without a recorded approval, only
the named approver can record one, and the seat-assignment gap is reported, not filled.
"""

import pytest

from server import db, operations as ops
from server.operations import OperationRefused


@pytest.fixture
def path(tmp_path):
    return db.reset(tmp_path / "novaops.db")


def test_rachel_reuses_ar001_and_ap001_no_new_rows(path):
    before = ops.row_counts(path)
    first = ops.request_approval("E010", "Webex", "CS onboarding calls", "E010", "t-1", db_path=path)
    again = ops.request_approval("E010", "Webex", "CS onboarding calls", "E010", "t-1", db_path=path)
    assert first["access_request"]["request_id"] == "AR001"
    assert first["approval"]["approval_id"] == "AP001" and not first["created"]
    assert again["approval"]["approval_id"] == "AP001"
    after = ops.row_counts(path)
    assert {k: after[k] for k in ("access_requests", "approvals", "tickets", "audit_log")} == \
           {k: before[k] for k in ("access_requests", "approvals", "tickets", "audit_log")}
    assert after["approval_links"] == before["approval_links"] + 1   # the thread is linked once


def test_rachel_ticket_t001_is_reused(path):
    before = ops.row_counts(path)["tickets"]
    r = ops.create_ticket("E010", "Webex", "Webex not licensed", "Okta works, Webex does not", db_path=path)
    assert r["reused"] and r["ticket"]["ticket_id"] == "T001"
    assert ops.row_counts(path)["tickets"] == before


def test_no_write_without_a_recorded_approval(path):
    ops.request_approval("E001", "Webex", "CSM starting 2026-08-01", "E004", "t-1", db_path=path)
    with pytest.raises(OperationRefused, match="No recorded approval"):
        ops.create_access_request("E001", "Webex", "CSM starting 2026-08-01", db_path=path)


def test_new_request_needs_one_approval_and_is_created_once(path):
    before = ops.row_counts(path)
    req = ops.request_approval("E001", "Webex", "CSM starting 2026-08-01", "E004", "t-9", "HO-x", db_path=path)
    assert req["created"] and req["approval"]["approver_id"] == "E006" and req["access_request"] is None
    assert ops.request_approval("E001", "Webex", "again", "E004", "t-9", db_path=path)["created"] is False
    ops.record_approval(req["approval"]["approval_id"], "E006", "approved", db_path=path)
    made = ops.create_access_request("E001", "Webex", "CSM starting 2026-08-01", db_path=path)
    replay = ops.create_access_request("E001", "Webex", "CSM starting 2026-08-01", db_path=path)
    assert made["created"] and made["access_request"]["status"] == "blocked"   # 42 of 40 seats
    assert replay["reused"] and replay["access_request"]["request_id"] == made["access_request"]["request_id"]
    after = ops.row_counts(path)
    assert after["approvals"] == before["approvals"] + 1
    assert after["access_requests"] == before["access_requests"] + 1


def test_only_the_named_approver_can_record(path):
    req = ops.request_approval("E001", "Webex", "x", "E004", "t-1", db_path=path)
    aid = req["approval"]["approval_id"]
    for impostor in ("E004", "E001", None):    # the requester, the subject, nobody
        with pytest.raises(OperationRefused, match="only by its approver"):
            ops.record_approval(aid, impostor, "approved", db_path=path)


def test_recording_twice_is_one_decision(path):
    first = ops.record_approval("AP001", "E006", "approved", "expansion path ok", db_path=path)
    second = ops.record_approval("AP001", "E006", "rejected", db_path=path)
    assert first["changed"] and not second["changed"]
    assert second["approval"]["status"] == "approved"


def test_approved_existing_request_is_reused_not_duplicated(path):
    ops.record_approval("AP001", "E006", "approved", db_path=path)
    before = ops.row_counts(path)["access_requests"]
    r = ops.create_access_request("E010", "Webex", "CS calls", db_path=path)
    assert r["reused"] and r["access_request"]["request_id"] == "AR001"
    assert ops.row_counts(path)["access_requests"] == before


def test_team_seat_question_reports_the_gap(path):
    r = ops.team_system_access("E018", "Webex", db_path=path)
    assert r["seat_assignments_recorded"] is False and "does not record" in r["notice"]
    team = {m["employee_id"]: m for m in r["team"]}
    assert set(team) == {"E001", "E003", "E010"}
    assert team["E010"]["access_requests"][0]["status"] == "blocked"     # Rachel: blocked
    assert team["E001"]["onboarding_tasks"][0]["status"] == "blocked"    # Maya: OT005 blocked
    assert team["E003"]["entitled_by_role"] is False                     # Noam: not entitled


def test_find_access_requests_carries_approvals(path):
    [ar] = ops.find_access_requests("E010", "Webex", db_path=path)
    assert ar["citation"] == "db:access_requests/AR001"
    assert {a["approval_id"] for a in ar["approvals"]} == {"AP001", "AP002"}
