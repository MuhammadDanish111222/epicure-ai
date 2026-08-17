"""Stateful LangGraph orchestration pipeline with sequential and parallel fan-out patterns."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Optional

from ..core.state import AgentState
from .nodes import (
    node_user_profile,
    node_rag_retrieval,
    node_analyze_trends,
    node_analyze_styles,
    node_evaluate_nutrition,
    node_generate_recommendations,
)

logger = logging.getLogger("EpicureAI.Agents.Workflow")


def build_multi_agent_workflow() -> Any:
    """Construct and compile the LangGraph StateGraph with hybrid topology."""
    try:
        from langgraph.graph import StateGraph, START, END

        builder = StateGraph(AgentState)

        # Add Nodes
        builder.add_node("user_profile", node_user_profile)
        builder.add_node("rag_retrieval", node_rag_retrieval)
        builder.add_node("analyze_trends", node_analyze_trends)
        builder.add_node("analyze_styles", node_analyze_styles)
        builder.add_node("evaluate_nutrition", node_evaluate_nutrition)
        builder.add_node("generate_recommendations", node_generate_recommendations)

        # Edges
        # Phase 1 -> Phase 2
        builder.add_edge(START, "user_profile")
        builder.add_edge("user_profile", "rag_retrieval")

        # Phase 2 -> Phase 3 (Parallel fan-out)
        builder.add_edge("rag_retrieval", "analyze_trends")
        builder.add_edge("rag_retrieval", "analyze_styles")
        builder.add_edge("rag_retrieval", "evaluate_nutrition")

        # Phase 3 -> Phase 4 (Fan-in to synthesizer)
        builder.add_edge("analyze_trends", "generate_recommendations")
        builder.add_edge("analyze_styles", "generate_recommendations")
        builder.add_edge("evaluate_nutrition", "generate_recommendations")

        # Phase 4 -> End
        builder.add_edge("generate_recommendations", END)

        compiled_graph = builder.compile()
        logger.info("Successfully compiled LangGraph multi-agent workflow.")
        return compiled_graph

    except Exception as e:
        logger.info("LangGraph direct compilation not available (%s). Using built-in hybrid runner.", e)
        return None


def run_collaborative_workflow(initial_state: AgentState) -> AgentState:
    """Execute the multi-agent recommendation pipeline end-to-end."""
    graph = build_multi_agent_workflow()

    if graph is not None:
        try:
            return graph.invoke(initial_state)
        except Exception as e:
            logger.warning("LangGraph invoke exception: %s. Using internal parallel executor.", e)

    # Hybrid concurrent execution fallback
    state = dict(initial_state)
    state["execution_trace"] = []

    # Phase 1: User Profile
    res_prof = node_user_profile(state)
    state.update(res_prof)

    # Phase 2: RAG Retrieval
    res_rag = node_rag_retrieval(state)
    state.update(res_rag)

    # Phase 3: Parallel Domain Analysis (Concurrent ThreadPool)
    with ThreadPoolExecutor(max_workers=3) as executor:
        f_trends = executor.submit(node_analyze_trends, state)
        f_styles = executor.submit(node_analyze_styles, state)
        f_nutrition = executor.submit(node_evaluate_nutrition, state)

        res_trends = f_trends.result()
        res_styles = f_styles.result()
        res_nutrition = f_nutrition.result()

        state["trend_analysis"] = res_trends.get("trend_analysis", {})
        state["style_analysis"] = res_styles.get("style_analysis", {})
        state["nutrition_evaluation"] = res_nutrition.get("nutrition_evaluation", {})

        # Merge execution traces
        for r in [res_trends, res_styles, res_nutrition]:
            trace_items = r.get("execution_trace", [])
            if trace_items:
                state["execution_trace"].append(trace_items[-1])

    # Phase 4: Final Synthesis
    res_final = node_generate_recommendations(state)
    state.update(res_final)

    return state
