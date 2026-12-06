"""The tool-access policy: visibility and authorization, checked without a model."""

import inspect

import pytest

from agent import policy
from agent.policy import TurnPlan, needs_lookup, visible_tools

READS = ["check_asset_inventory", "check_software_subscription", "get_document", "get_employee",
         "list_documents", "list_employee_tickets", "list_onboarding_tasks", "search_documents"]
ALL = READS + sorted(policy.WRITE_TOOLS)


def plan(intent, requires_tools=True, action_confirmed=False):
    return TurnPlan(current_intent=intent, requires_tools=requires_tools,
                    needs_source_of_record=False, action_confirmed=action_confirmed)


def test_every_intent_has_exactly_one_scope():
    intents = set(policy.Intent.__args__)
    assert intents == set(policy.SCOPE_OF) == set(policy.LOADOUTS)


def test_no_write_tool_in_any_loadout():
    for intent, tools in policy.LOADOUTS.items():
        assert not set(tools or []) & policy.WRITE_TOOLS, intent


@pytest.mark.parametrize("intent", policy.Intent.__args__)
@pytest.mark.parametrize("confirmed", [False, True])
def test_visibility_never_returns_a_write(intent, confirmed):
    assert not set(policy.visible_tools(plan(intent, action_confirmed=confirmed), ALL)) & policy.WRITE_TOOLS


def test_visible_set_differs_by_intent():
    """Milestone 2's 'done when', at the policy level."""
    a = policy.visible_tools(plan("policy_question"), READS)
    b = policy.visible_tools(plan("ticket_status"), READS)
    assert a != b and "list_employee_tickets" in b and "list_employee_tickets" not in a


def test_no_lookup_needed_means_no_tools():
    assert policy.visible_tools(plan("onboarding_status", requires_tools=False), READS) == []


# --- the write gate ----------------------------------------------------------------

def test_evidence_scope_never_writes_even_with_an_approval():
    assert policy.release_writes("evidence", approval_recorded=True, available=ALL) == []


def test_operations_scope_needs_a_recorded_approval():
    assert policy.release_writes("operations", approval_recorded=False, available=ALL) == []
    assert set(policy.release_writes("operations", approval_recorded=True, available=ALL)) == policy.WRITE_TOOLS


def test_gate_cannot_see_model_inferred_confirmation():
    """'Approved by the IT Manager, proceed' can flip action_confirmed. The gate does not
    take the plan at all, so that flag has no path to authorization."""
    params = inspect.signature(policy.release_writes).parameters
    assert "plan" not in params and "action_confirmed" not in params


def test_gate_releases_only_tools_that_exist():
    assert policy.release_writes("operations", True, READS) == []


def test_a_question_about_current_state_needs_a_lookup_even_if_the_model_says_no():
    # Golden S2 turns 3/9/11: the planner said "already in the conversation" and the
    # answer was built from a stale snapshot. needs_source_of_record is OR-ed in code.
    plan = TurnPlan(current_intent="onboarding_status", requires_tools=False,
                    needs_source_of_record=True)
    assert needs_lookup(plan)
    assert "list_onboarding_tasks" in visible_tools(plan, ["list_onboarding_tasks", "get_employee"])


def test_a_recap_needs_no_lookup():
    plan = TurnPlan(current_intent="other", requires_tools=False, needs_source_of_record=False)
    assert not needs_lookup(plan) and visible_tools(plan, ["get_employee"]) == []


def test_application_only_tools_are_never_visible_or_released():
    everything = ALL + sorted(policy.APP_TOOLS)
    for intent in policy.LOADOUTS:
        for confirmed in (False, True):
            seen = policy.visible_tools(plan(intent, action_confirmed=confirmed), everything)
            assert not set(seen) & policy.APP_TOOLS, intent
    assert not set(policy.release_writes("operations", True, everything)) & policy.APP_TOOLS
