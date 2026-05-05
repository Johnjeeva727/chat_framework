import pytest

from app.domain.langgraph.state import LangGraphState
from app.domain.langgraph.router_node import RouterNode
from app.domain.services.intent_schema import IntentSchema
from app.domain.services.routing_arbitrator import RoutingArbitrator


def test_routing_arbitrator_promotes_enterprise_generic_query_to_policy():
    arbitrator = RoutingArbitrator()

    decision = arbitrator.arbitrate(
        user_message="What are Global Transfer Steps through PCR?",
        intents=["GENERIC"],
        sub_intents={"GENERIC": ["GENERAL_QUERY"]},
        confidence=0.45,
    )

    assert decision.routing_class == "policy_guidance"
    assert decision.final_intents == ["POLICY"]
    assert decision.final_sub_intents["POLICY"] == ["SEARCH_POLICY"]
    assert decision.generic_avoided_reason == "enterprise_policy_guidance_detected"


def test_routing_arbitrator_prefers_policy_for_policy_style_payroll_wording():
    arbitrator = RoutingArbitrator()

    decision = arbitrator.arbitrate(
        user_message="What is the policy for bonus deductions?",
        intents=["HR"],
        sub_intents={"HR": ["PAYROLL"]},
        confidence=0.88,
    )

    assert decision.routing_class == "policy_guidance"
    assert decision.final_intents == ["POLICY"]
    assert decision.final_sub_intents["POLICY"] == ["SEARCH_POLICY"]
    assert decision.override_reason == "policy_wording_overrides_tool_like_surface_terms"


def test_routing_arbitrator_adds_hybrid_policy_plus_hr_for_live_and_rules_query():
    arbitrator = RoutingArbitrator()

    decision = arbitrator.arbitrate(
        user_message="my leave balance and carry-forward rules",
        intents=["HR"],
        sub_intents={"HR": ["LEAVE_BALANCE"]},
        confidence=0.9,
    )

    assert decision.routing_class == "hybrid"
    assert decision.final_intents == ["HR", "POLICY"]
    assert decision.final_sub_intents["HR"] == ["LEAVE_BALANCE"]
    assert decision.final_sub_intents["POLICY"] == ["SEARCH_POLICY"]


def test_routing_arbitrator_does_not_map_claim_status_to_submit_claim():
    arbitrator = RoutingArbitrator()

    decision = arbitrator.arbitrate(
        user_message="my claim status and reimbursement rules",
        intents=["HR", "POLICY"],
        sub_intents={"HR": ["SUBMIT_CLAIM"], "POLICY": ["SEARCH_POLICY"]},
        confidence=0.92,
    )

    assert decision.routing_class == "policy_guidance"
    assert decision.final_intents == ["POLICY"]
    assert decision.final_sub_intents["POLICY"] == ["SEARCH_POLICY"]
    assert "HR" not in decision.final_sub_intents
    assert decision.override_reason == "claim_status_without_supported_live_task_falls_back_to_policy_guidance"


def test_routing_arbitrator_preserves_submit_claim_for_explicit_submission_queries():
    arbitrator = RoutingArbitrator()

    decision = arbitrator.arbitrate(
        user_message="submit claim for reimbursement",
        intents=["HR"],
        sub_intents={"HR": ["SUBMIT_CLAIM"]},
        confidence=0.95,
    )

    assert decision.routing_class == "live_personal_data"
    assert decision.final_intents == ["HR"]
    assert decision.final_sub_intents["HR"] == ["SUBMIT_CLAIM"]


def test_routing_arbitrator_routes_claim_document_questions_to_policy():
    arbitrator = RoutingArbitrator()

    decision = arbitrator.arbitrate(
        user_message="what are the certificates required for Death claim?",
        intents=["HR", "GENERIC"],
        sub_intents={"HR": ["SUBMIT_CLAIM"], "GENERIC": ["GENERAL_QUERY"]},
        confidence=0.93,
    )

    assert decision.routing_class == "policy_guidance"
    assert decision.final_intents == ["POLICY"]
    assert decision.final_sub_intents == {"POLICY": ["SEARCH_POLICY"]}
    assert decision.override_reason == "claim_information_without_live_action_falls_back_to_policy_guidance"


def test_routing_arbitrator_routes_typoed_death_claim_document_questions_to_policy():
    arbitrator = RoutingArbitrator()

    decision = arbitrator.arbitrate(
        user_message="What are the documnets required for Death claims?",
        intents=["HR", "GENERIC"],
        sub_intents={"HR": ["SUBMIT_CLAIM"], "GENERIC": ["GENERAL_QUERY"]},
        confidence=0.93,
    )

    assert decision.routing_class == "policy_guidance"
    assert decision.final_intents == ["POLICY"]
    assert decision.final_sub_intents == {"POLICY": ["SEARCH_POLICY"]}
    assert decision.override_reason == "claim_information_without_live_action_falls_back_to_policy_guidance"


def test_routing_arbitrator_keeps_policy_reimbursement_lookup_out_of_hr_claim_flow():
    arbitrator = RoutingArbitrator()

    decision = arbitrator.arbitrate(
        user_message="can you tell me what is the reimbursement amount for Poland in the assignment 12-24 from onsite relocation policy",
        intents=["POLICY"],
        sub_intents={"POLICY": ["SEARCH_POLICY"]},
        confidence=0.95,
    )

    assert decision.routing_class == "policy_guidance"
    assert decision.final_intents == ["POLICY"]
    assert decision.final_sub_intents == {"POLICY": ["SEARCH_POLICY"]}


def test_routing_arbitrator_drops_noisy_hr_subtasks_for_policy_hybrid_wording():
    arbitrator = RoutingArbitrator()

    decision = arbitrator.arbitrate(
        user_message="What is the max travel reimbursement for managers and where is it stated?",
        intents=["POLICY", "HR"],
        sub_intents={"POLICY": ["SEARCH_POLICY"], "HR": ["SUBMIT_CLAIM"]},
        confidence=0.92,
    )

    assert decision.routing_class == "policy_guidance"
    assert decision.final_intents == ["POLICY"]
    assert decision.final_sub_intents == {"POLICY": ["SEARCH_POLICY"]}


@pytest.mark.asyncio
async def test_router_node_surfaces_arbitration_debug_for_generic_rescue():
    router = RouterNode()
    state = LangGraphState(user_message="How to apply for WSS")
    state.intent = IntentSchema(
        high_level_intent="GENERIC",
        intents=["GENERIC"],
        sub_intents={"GENERIC": ["GENERAL_QUERY"]},
        confidence=0.4,
        extracted_entities={},
    )
    state.intents = [state.intent]

    updated = await router.route(state)

    assert updated.selected_agents == ["generic_node"]
    arbitration = updated.intermediate_results["routing_arbitration"]
    assert arbitration["arbitration_decision"] == "policy_guidance"
    assert arbitration["generic_avoided_reason"] is not None
