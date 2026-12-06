"""Maya's contracts, checked without a model: citations, checklist, handoff."""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import citations, handoff, onboarding

SEARCH = ToolMessage(name="search_documents", tool_call_id="1", content=json.dumps({"results": [
    {"citation": "documents/employment/maya_cohen_offer_letter.md", "path": "documents/employment/maya_cohen_offer_letter.md"},
    {"citation": "documents/policies/equipment_policy.md#Monitors", "path": "documents/policies/equipment_policy.md"},
]}))
TASKS = ToolMessage(name="list_onboarding_tasks", tool_call_id="2", content=json.dumps([
    {"citation": "db:onboarding_tasks/OT002", "task_id": "OT002", "status": "blocked"},
]))
EMPLOYEE = ToolMessage(name="get_employee", tool_call_id="3",
                       content=json.dumps([{"citation": "db:employees/E001", "employee_id": "E001"}]))
THREAD = [HumanMessage("hi"), AIMessage("", tool_calls=[]), SEARCH, TASKS, EMPLOYEE]


# --- citations -------------------------------------------------------------------

def test_returned_collects_document_and_database_citations():
    assert set(citations.returned(THREAD)) == {
        "documents/employment/maya_cohen_offer_letter.md",
        "documents/policies/equipment_policy.md#Monitors",
        "db:onboarding_tasks/OT002", "db:employees/E001"}


def test_verify_flags_a_citation_no_tool_returned():
    answer = ("Webex is blocked [db:onboarding_tasks/OT002]. Promotion needs six months "
              "[documents/manager_playbook/promotion.md#The Packet].")
    used, unverified = citations.verify(answer, THREAD)
    assert used == ["db:onboarding_tasks/OT002", "documents/manager_playbook/promotion.md#The Packet"]
    assert unverified == ["documents/manager_playbook/promotion.md#The Packet"]


def test_tool_call_ids_used_as_citations_are_unverified():
    _, unverified = citations.verify("Restricted [lc_e065f514-f113-48c7-9a33-0201acddf0f9].", THREAD)
    assert unverified == ["lc_e065f514-f113-48c7-9a33-0201acddf0f9"]


def test_invented_bracketed_sources_are_unverified():
    # Golden S2 turn 9 and S9 turn 2: the model cited the conversation and an invented file.
    answer = ("Finance must approve [constraints] per [general_principles/finance_approval.md#SaaS] "
              "as you said [user message].")
    _, unverified = citations.verify(answer, THREAD)
    assert unverified == ["constraints", "general_principles/finance_approval.md#SaaS", "user message"]


def test_links_and_checkboxes_are_not_citations():
    assert citations.cited("- [ ] sign the form\n- [x] done\nsee [the wiki](https://x)") == []


def test_retrieved_paths_are_document_paths_only():
    assert citations.retrieved_paths(THREAD) == [
        "documents/employment/maya_cohen_offer_letter.md", "documents/policies/equipment_policy.md"]


# --- checklist -------------------------------------------------------------------

def item(name, status, cites, reason=None):
    return onboarding.ChecklistItem(name=name, category="system", status=status,
                                    citations=cites, blocked_reason=reason)


VERIFIED = set(citations.returned(THREAD))


def test_checklist_with_a_blocked_item_is_blocked_and_keeps_the_reason():
    proposal = onboarding.ChecklistProposal(employee_id="E001", employee_name="Maya Cohen", items=[
        item("Webex", "blocked", ["db:onboarding_tasks/OT002"], "42 active seats of 40"),
        item("Monitor", "planned", ["documents/policies/equipment_policy.md#Monitors"])])
    result = onboarding.validate(proposal, VERIFIED)
    assert result.status == "blocked" and result.blocked == ["Webex"]
    assert "42 active seats of 40" in onboarding.render(result)


def test_item_without_a_verified_citation_is_dropped_not_passed_through():
    proposal = onboarding.ChecklistProposal(employee_id="E001", employee_name="Maya Cohen", items=[
        item("Monitor", "planned", ["documents/policies/equipment_policy.md#Monitors"]),
        item("Free lunch", "done", ["documents/handbook/perks.md#Lunch"])])
    result = onboarding.validate(proposal, VERIFIED)
    assert [i.name for i in result.items] == ["Monitor"]
    assert result.dropped_uncited_items == ["Free lunch"] and result.status == "completed"


def test_blocked_without_reason_is_reported():
    proposal = onboarding.ChecklistProposal(employee_id="E001", employee_name="Maya Cohen",
                                            items=[item("Webex", "blocked", ["db:onboarding_tasks/OT002"])])
    assert any("without a stated reason" in p for p in onboarding.validate(proposal, VERIFIED).problems)


def test_nothing_supported_means_needs_human():
    proposal = onboarding.ChecklistProposal(employee_id="E001", employee_name="Maya Cohen",
                                            items=[item("X", "done", ["db:nowhere/1"])])
    assert onboarding.validate(proposal, VERIFIED).status == "needs_human"


# --- handoff ---------------------------------------------------------------------

def proposal(subject="E001", system="Webex"):
    return handoff.HandoffProposal(subject_employee_id=subject, system=system,
                                   justification="CSM joining 2026-08-01")


def test_handoff_for_a_looked_up_employee():
    made, error = handoff.validate(proposal(), "t-1", "E004", VERIFIED)
    assert error is None and made.status == "pending_approval" and made.source_thread_id == "t-1"


def test_handoff_refused_for_an_employee_nobody_looked_up():
    made, error = handoff.validate(proposal(subject="E010"), "t-1", "E004", VERIFIED)
    assert made is None and "not looked up" in error


def test_caller_may_hand_off_a_request_for_themselves_without_a_lookup():
    # smoke_m2 turn 3: "file a Webex access request for me" from E010.
    made, error = handoff.validate(proposal(subject="E010"), "t-1", "E010", VERIFIED)
    assert error is None and made.requested_by == "E010"


def test_same_request_on_same_thread_has_the_same_id():
    a, _ = handoff.validate(proposal(system="Webex"), "t-1", "E004", VERIFIED)
    b, _ = handoff.validate(proposal(system=" webex "), "t-1", "E004", VERIFIED)
    c, _ = handoff.validate(proposal(system="Webex"), "t-2", "E004", VERIFIED)
    assert a.handoff_id == b.handoff_id != c.handoff_id
