"""Conversational agent with multi-turn preference extraction and dialogue memory."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from ..core.schemas import UserPreference
from ..core.config import get_llm
from .workflow import run_collaborative_workflow

logger = logging.getLogger("EpicureAI.Agents.Chatbot")


class ConversationalConcierge:
    """Conversational AI Concierge maintaining dialogue memory and slot extraction."""

    def __init__(self) -> None:
        self.conversation_history: List[Dict[str, str]] = []
        self.user_preferences = UserPreference()

    def update_preferences_from_text(self, text: str) -> UserPreference:
        """Extract explicit and implicit dining constraints from conversational inputs."""
        text_lower = text.lower()

        # Cuisine detection
        for cuisine in ["italian", "japanese", "mexican", "lebanese", "vietnamese", "korean", "american", "french"]:
            if cuisine in text_lower and cuisine not in self.user_preferences.favorite_cuisines:
                self.user_preferences.favorite_cuisines.append(cuisine)

        # Dietary constraints
        for diet in ["vegan", "vegetarian", "gluten-free", "keto", "pescatarian"]:
            if diet in text_lower and diet not in self.user_preferences.dietary_restrictions:
                self.user_preferences.dietary_restrictions.append(diet)

        # Vibe preferences
        for vibe in ["moody", "zen", "romantic", "sun-drenched", "casual", "upscale", "cyberpunk", "cozy"]:
            if vibe in text_lower and vibe not in self.user_preferences.preferred_vibes:
                self.user_preferences.preferred_vibes.append(vibe)

        # Budget
        if "$$$$" in text or "fine dining" in text_lower or "luxury" in text_lower:
            self.user_preferences.max_price_range = 4
        elif "$$$" in text or "moderate" in text_lower:
            self.user_preferences.max_price_range = 3
        elif "$" in text or "cheap" in text_lower or "budget" in text_lower:
            self.user_preferences.max_price_range = 1

        return self.user_preferences

    def chat(self, user_message: str) -> str:
        """Process chat message and return response with extracted preference awareness."""
        self.conversation_history.append({"role": "user", "content": user_message})
        self.update_preferences_from_text(user_message)

        # If user is asking for comprehensive recommendations, trigger collaborative agent team
        if any(w in user_message.lower() for w in ["recommend", "find", "suggest", "where should i eat", "plan"]):
            workflow_state = run_collaborative_workflow({
                "user_input": user_message,
                "user_history": self.conversation_history,
                "workflow_step": "init"
            })
            final_rec = workflow_state.get("final_recommendation", {}).get("summary", "")
            response = final_rec or "I evaluated the restaurants based on your preferences. Let me know what you'd like to explore further!"
        else:
            llm = get_llm(temperature=0.7)
            try:
                from langchain_core.messages import SystemMessage, HumanMessage
                res = llm.invoke([
                    SystemMessage(content="You are EpicureAI Concierge. Provide helpful, conversational culinary guidance."),
                    HumanMessage(content=user_message)
                ])
                response = getattr(res, "content", str(res))
            except Exception:
                response = f"I noted your dining preferences ({', '.join(self.user_preferences.favorite_cuisines) or 'general'}). How can I assist your dining plans?"

        self.conversation_history.append({"role": "assistant", "content": response})
        return response
