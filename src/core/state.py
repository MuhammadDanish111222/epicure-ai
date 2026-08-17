"""State definitions for LangGraph multi-agent orchestration."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state dictionary passed across all multi-agent graph nodes."""

    user_input: str
    user_history: List[Dict[str, Any]]
    user_profile: Dict[str, Any]
    candidate_restaurants: List[Dict[str, Any]]
    trend_analysis: Dict[str, Any]
    style_analysis: Dict[str, Any]
    nutrition_evaluation: Dict[str, Any]
    final_recommendation: Dict[str, Any]
    workflow_step: str
    execution_trace: List[Dict[str, str]]
    error: Optional[str]
