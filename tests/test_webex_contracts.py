"""AccessDecision (Webex's return contract), offline: no model, no server.

The model proposes facts and next steps; code decides the actions, the status, and
that nothing claims access was granted (§6.5)."""

import pytest

from agent import access

VERIFIED = {"db:software_subscriptions/SUB001", "db:access_requests/AR001", "db:tickets/T001",
            "db:approvals/AP001", "documents/it_kb/webex_license_assignment.md#Seat limit"}
APPROVAL_PENDING = {"approval": {"approval_id": "AP001", "approver_id": "E006", "status": "needed",
                                 "citation": "db:approvals/AP001"},
                    "access_request": {"request_id": "AR001", "status": "blocked",
                                       "citation": "db:access_requests/AR001"},
                    "created": False}


def proposal(**kw):
    base = dict(employee_id="E010", system="Webex", eligible=True,
                observed_facts=[access.Fact(text="Webex has 42 active seats against a 40-seat limit.",
                                            citations=["db:software_subscriptions/SUB001"])],
                blocking_reason="Seat limit reached (42 of 40).",
                recommended_next_steps=["IT Manager (E006) decides AP001."])
    return access.AccessDecisionProposal(**{**base, **kw})


@pytest.mark.parametrize("text", [
    "Access has been granted.", "I granted you access to Webex.", "Your license was assigned.",
    "Rachel's Webex account has been provisioned."])
def test_grant_claims_are_detected(text):
    assert access.claims_access_granted(text)


@pytest.mark.parametrize("text", [
    "No access has been granted.", "Access has not been granted yet.", "Nothing has been provisioned.",
    "Webex has 42 active seats against a 40-seat limit."])
def test_negations_and_facts_are_not_claims(text):
    assert not access.claims_access_granted(text)


def test_pending_approval_and_reuse_are_reported_by_code():
    d = access.validate(proposal(), VERIFIED, APPROVAL_PENDING, [], None)
    assert d.status == "pending_approval" and d.approval_id == "AP001" and d.access_request_id == "AR001"
    assert any("Reused existing access request AR001" in a for a in d.actions_taken)
    assert any("Reused existing approval AP001" in a for a in d.actions_taken)
    assert d.access_granted is False


def test_a_fact_claiming_access_was_granted_is_dropped():
    bad = access.Fact(text="Access has been granted to Rachel.", citations=["db:access_requests/AR001"])
    d = access.validate(proposal(observed_facts=[*proposal().observed_facts, bad]), VERIFIED,
                        APPROVAL_PENDING, [], None)
    assert all("granted to Rachel" not in f.text for f in d.observed_facts)
    assert d.problems and not access.claims_access_granted(access.render(d))


def test_uncited_facts_are_dropped_and_counted():
    loose = access.Fact(text="Webex renews on 2026-07-20.", citations=["db:contracts/C999"])
    d = access.validate(proposal(observed_facts=[*proposal().observed_facts, loose]), VERIFIED,
                        None, [], None)
    assert d.dropped_uncited_facts == ["Webex renews on 2026-07-20."]


def test_nothing_done_is_said_plainly():
    d = access.validate(proposal(), VERIFIED, None, [], None)
    assert d.actions_taken == ["None. Nothing was filed, created or changed."]
    assert d.status == "blocked"


def test_a_created_request_is_reported_from_the_tool_result():
    created = {"created": True, "reused": False,
               "access_request": {"request_id": "AR005", "status": "blocked"}}
    d = access.validate(proposal(employee_id="E001"), VERIFIED, None, [created], None)
    assert "Created access request AR005 (status blocked)" in d.actions_taken
    assert d.access_request_id == "AR005"


def test_rendered_answer_always_says_no_access_was_granted():
    text = access.render(access.validate(proposal(), VERIFIED, APPROVAL_PENDING, [], None))
    assert "No access has been granted" in text and "[db:software_subscriptions/SUB001]" in text
