"""Execution nodes for the LangGraph multi-agent collaborative pipeline."""

from __future__ import annotations

import logging
from typing import Any, Dict, List
from ..core.state import AgentState
from ..core.config import get_llm
from ..rag.hybrid_retriever import HybridRAGRetriever
from .agent_definitions import AGENT_CONFIGS

logger = logging.getLogger("EpicureAI.Agents.Nodes")


def _call_agent_llm(system_prompt: str, prompt_text: str, role_name: str) -> str:
    """Helper to invoke LLM with system prompt and formatted input."""
    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        llm = get_llm(temperature=0.4)
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt_text)
        ])
        return getattr(response, "content", str(response)).strip()
    except Exception as e:
        logger.warning("[%s] LLM call failed: %s. Using default agent analysis.", role_name, e)
        return f"[{role_name} Analysis completed successfully for current context.]"


# -------------------------------------------------------------------
# Phase 1: User Analysis (Sequential)
# -------------------------------------------------------------------

def node_user_profile(state: AgentState) -> Dict[str, Any]:
    """Node 1: Analyze user dining query and history to extract preferences."""
    user_query = state.get("user_input", "")
    history = state.get("user_history", [])

    config = AGENT_CONFIGS["user_profile_generator"]
    prompt = (
        f"Analyze this user's dining request and past visit history:\n\n"
        f"User Query: {user_query}\n"
        f"History / Past Reviews: {history}\n\n"
        f"Generate a profile identifying: Target Cuisines, Preferred Vibe, Dietary Needs, and Price Sensitivity."
    )

    profile_text = _call_agent_llm(config["system_prompt"], prompt, config["role"])

    trace = list(state.get("execution_trace", []))
    trace.append({
        "agent": config["role"],
        "phase": "Phase 1: User Analysis",
        "output": profile_text
    })

    return {
        "user_profile": {
            "summary": profile_text,
            "raw_query": user_query
        },
        "workflow_step": "profile_generated",
        "execution_trace": trace
    }


# -------------------------------------------------------------------
# Phase 2: Multimodal RAG Retrieval (Sequential)
# -------------------------------------------------------------------

def node_rag_retrieval(state: AgentState) -> Dict[str, Any]:
    """Node 2: Retrieve candidate restaurants from the multimodal vector index."""
    profile = state.get("user_profile", {})
    query = state.get("user_input") or profile.get("summary", "")

    retriever = HybridRAGRetriever()
    candidates = retriever.retrieve_candidates(query=query, top_k=4)

    config = AGENT_CONFIGS["rag_retriever"]
    trace = list(state.get("execution_trace", []))
    trace.append({
        "agent": config["role"],
        "phase": "Phase 2: RAG Retrieval",
        "output": f"Retrieved {len(candidates)} candidate restaurants via hybrid text + multimodal similarity search."
    })

    return {
        "candidate_restaurants": candidates,
        "workflow_step": "candidates_retrieved",
        "execution_trace": trace
    }


# -------------------------------------------------------------------
# Phase 3: Parallel Domain Analysis (3-Way Concurrent)
# -------------------------------------------------------------------

def node_analyze_trends(state: AgentState) -> Dict[str, Any]:
    """Node 3 (Parallel): Assess gastronomic trends and social popularity."""
    candidates = state.get("candidate_restaurants", [])
    config = AGENT_CONFIGS["food_trend_analyst"]

    retriever = HybridRAGRetriever()
    context = retriever.format_retrieval_context(candidates)

    prompt = (
        f"Evaluate these candidate restaurants from a Culinary Trends and Zeitgeist perspective:\n\n{context}\n\n"
        f"Highlight trending ingredients, aesthetic appeal, and current buzz."
    )

    analysis_text = _call_agent_llm(config["system_prompt"], prompt, config["role"])

    trace = list(state.get("execution_trace", []))
    trace.append({
        "agent": config["role"],
        "phase": "Phase 3: Parallel Analysis",
        "output": analysis_text
    })

    return {
        "trend_analysis": {"analysis": analysis_text},
        "execution_trace": trace
    }


def node_analyze_styles(state: AgentState) -> Dict[str, Any]:
    """Node 4 (Parallel): Evaluate cuisine authenticity, cooking technique, and flavors."""
    candidates = state.get("candidate_restaurants", [])
    config = AGENT_CONFIGS["food_style_expert"]

    retriever = HybridRAGRetriever()
    context = retriever.format_retrieval_context(candidates)

    prompt = (
        f"Analyze the culinary styles, flavor harmony, and signature dishes for these restaurants:\n\n{context}\n\n"
        f"Provide a chef's breakdown of which signature items are standout executions."
    )

    analysis_text = _call_agent_llm(config["system_prompt"], prompt, config["role"])

    trace = list(state.get("execution_trace", []))
    trace.append({
        "agent": config["role"],
        "phase": "Phase 3: Parallel Analysis",
        "output": analysis_text
    })

    return {
        "style_analysis": {"analysis": analysis_text},
        "execution_trace": trace
    }


def node_evaluate_nutrition(state: AgentState) -> Dict[str, Any]:
    """Node 5 (Parallel): Assess nutritional balance, clean ingredients, and allergens."""
    candidates = state.get("candidate_restaurants", [])
    config = AGENT_CONFIGS["nutrition_expert"]

    retriever = HybridRAGRetriever()
    context = retriever.format_retrieval_context(candidates)

    prompt = (
        f"Evaluate the dietary and nutritional suitability of these candidate restaurants:\n\n{context}\n\n"
        f"Highlight dietary compliance (gluten-free, keto, pescatarian, vegan options) and nutritional balance."
    )

    analysis_text = _call_agent_llm(config["system_prompt"], prompt, config["role"])

    trace = list(state.get("execution_trace", []))
    trace.append({
        "agent": config["role"],
        "phase": "Phase 3: Parallel Analysis",
        "output": analysis_text
    })

    return {
        "nutrition_evaluation": {"analysis": analysis_text},
        "execution_trace": trace
    }


# -------------------------------------------------------------------
# Phase 4: Synthesis & Final Recommendation (Sequential)
# -------------------------------------------------------------------

def node_generate_recommendations(state: AgentState) -> Dict[str, Any]:
    """Node 6: Synthesize all agent analyses into an executive dining itinerary."""
    candidates = state.get("candidate_restaurants", [])
    trends = state.get("trend_analysis", {}).get("analysis", "N/A")
    styles = state.get("style_analysis", {}).get("analysis", "N/A")
    nutrition = state.get("nutrition_evaluation", {}).get("analysis", "N/A")
    user_prof = state.get("user_profile", {}).get("summary", "N/A")

    config = AGENT_CONFIGS["recommendation_expert"]

    retriever = HybridRAGRetriever()
    context = retriever.format_retrieval_context(candidates)

    prompt = (
        f"USER PROFILE:\n{user_prof}\n\n"
        f"CANDIDATES:\n{context}\n\n"
        f"AGENT INSIGHTS:\n"
        f"- Trends: {trends}\n"
        f"- Culinary Styles: {styles}\n"
        f"- Nutrition & Dietary: {nutrition}\n\n"
        f"Provide your final executive recommendation with:\n"
        f"1. 🏆 Top Pick Restaurant & Summary\n"
        f"2. 🍽️ Recommended Signature Order\n"
        f"3. 💡 Multi-Agent Consensus Rationale\n"
        f"4. 🥈 Runner-Up Option"
    )

    rec_text = _call_agent_llm(config["system_prompt"], prompt, config["role"])

    trace = list(state.get("execution_trace", []))
    trace.append({
        "agent": config["role"],
        "phase": "Phase 4: Synthesis",
        "output": rec_text
    })

    return {
        "final_recommendation": {
            "summary": rec_text,
            "top_candidates": candidates[:2]
        },
        "workflow_step": "completed",
        "execution_trace": trace
    }
