"""Unit tests for Multi-Agent Graph Nodes, Orchestration, and State Transitions."""

import pytest
from src.core.state import AgentState
from src.agents.nodes import (
    node_user_profile,
    node_rag_retrieval,
    node_analyze_trends,
    node_analyze_styles,
    node_evaluate_nutrition,
    node_generate_recommendations
)
from src.agents.workflow import run_collaborative_workflow


def test_agent_nodes_execution():
    state: AgentState = {
        "user_input": "Looking for high-end organic farm-to-table dining with calm vibes.",
        "user_history": [{"query": "Previous visits: plant-based cafes"}],
        "workflow_step": "init",
        "execution_trace": []
    }

    # 1. Profile node
    res1 = node_user_profile(state)
    state.update(res1)
    assert state["workflow_step"] == "profile_generated"
    assert "user_profile" in state
    assert len(state["execution_trace"]) == 1

    # 2. RAG Retrieval node
    res2 = node_rag_retrieval(state)
    state.update(res2)
    assert state["workflow_step"] == "candidates_retrieved"
    assert len(state["candidate_restaurants"]) > 0

    # 3. Parallel Analysis nodes
    res_t = node_analyze_trends(state)
    res_s = node_analyze_styles(state)
    res_n = node_evaluate_nutrition(state)

    state["trend_analysis"] = res_t["trend_analysis"]
    state["style_analysis"] = res_s["style_analysis"]
    state["nutrition_evaluation"] = res_n["nutrition_evaluation"]

    # 4. Recommendation Synthesis node
    res_final = node_generate_recommendations(state)
    state.update(res_final)
    assert state["workflow_step"] == "completed"
    assert "summary" in state["final_recommendation"]


def test_end_to_end_collaborative_workflow():
    initial_state: AgentState = {
        "user_input": "Find me the best romantic sushi in Los Angeles.",
        "user_history": [],
        "workflow_step": "start"
    }

    final_state = run_collaborative_workflow(initial_state)

    assert final_state["workflow_step"] == "completed"
    assert "final_recommendation" in final_state
    assert len(final_state.get("execution_trace", [])) >= 4
