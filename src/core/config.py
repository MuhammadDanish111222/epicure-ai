"""Central configuration and LLM provider factory for EpicureAI."""

from __future__ import annotations

import os
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("EpicureAI.Config")


class Settings:
    """Application settings and environment configurations."""

    def __init__(self) -> None:
        self.BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
        self.DATA_DIR: Path = self.BASE_DIR / "data"

        # Data file paths
        self.RESTAURANTS_FILE: Path = self.DATA_DIR / "structured_restaurant_data.json"
        self.REVIEWS_FILE: Path = self.DATA_DIR / "augmented_user_review.json"
        self.RECIPES_FILE: Path = self.DATA_DIR / "augmented_food_recipe.json"
        self.SYNTHETIC_REVIEWS_FILE: Path = self.DATA_DIR / "synthetic_user_reviews.json"
        self.CULINARY_MAP_FILE: Path = self.DATA_DIR / "California-Culinary-Map.txt"

        # API Keys & Configurations
        self.WATSONX_APIKEY: Optional[str] = os.getenv("WATSONX_APIKEY") or os.getenv("WATSONX_API_KEY")
        self.WATSONX_PROJECT_ID: Optional[str] = os.getenv("WATSONX_PROJECT_ID") or os.getenv("WATSONX_AI_PROJECT_ID")
        self.WATSONX_URL: str = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
        self.WATSONX_MODEL_ID: str = os.getenv("WATSONX_MODEL_ID", "ibm/granite-3-8b-instruct")

        self.OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
        self.OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")

        self.ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
        self.ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")

        # Chroma Vector DB Path
        self.CHROMA_PERSIST_DIR: Path = self.BASE_DIR / "chroma_db"


settings = Settings()


class MockLLMResponse:
    """Mock LLM response object for deterministic offline evaluation."""

    def __init__(self, content: str, tool_calls: Optional[List[Dict[str, Any]]] = None) -> None:
        self.content = content
        self.tool_calls = tool_calls or []

    def __str__(self) -> str:
        return self.content


class MockLLM:
    """Intelligent fallback LLM enabling full local testing without paid API keys."""

    def __init__(self, temperature: float = 0.7) -> None:
        self.temperature = temperature

    def invoke(self, messages: Any, **kwargs: Any) -> MockLLMResponse:
        return self._generate_response(messages)

    async def ainvoke(self, messages: Any, **kwargs: Any) -> MockLLMResponse:
        return self._generate_response(messages)

    def bind_tools(self, tools: Any) -> "MockLLM":
        return self

    def _generate_response(self, messages: Any) -> MockLLMResponse:
        user_text = ""
        if isinstance(messages, list):
            for m in messages:
                content = getattr(m, "content", str(m))
                if isinstance(content, str):
                    user_text += " " + content
        elif isinstance(messages, str):
            user_text = messages

        user_text_lower = user_text.lower()

        # Tool simulation for ReAct agent loop
        if "moody" in user_text_lower and "tool_calls" not in user_text_lower:
            return MockLLMResponse(
                content="",
                tool_calls=[
                    {
                        "name": "recommend_by_vibe",
                        "args": {"vibe": "moody"},
                        "id": "call_vibe_1"
                    }
                ]
            )
        elif "iron & embers" in user_text_lower and "tool_calls" not in user_text_lower:
            return MockLLMResponse(
                content="",
                tool_calls=[
                    {
                        "name": "get_restaurant_info",
                        "args": {"restaurant_name": "Iron & Embers"},
                        "id": "call_info_1"
                    }
                ]
            )

        # Natural synthesis
        if "iron & embers" in user_text_lower:
            return MockLLMResponse(
                content="**Iron & Embers** is a premier industrial American steakhouse located in Downtown LA's Arts District. "
                        "Renowned for its 45-day dry-aged ribeye served with bone marrow chimichurri and moody, white oak smoked atmosphere. "
                        "Rating: **4.8/5** (Price: $$$$). Highly recommended for special occasions!"
            )
        elif "moody" in user_text_lower:
            return MockLLMResponse(
                content="Here are top recommendations for a **moody dining experience** in California:\n\n"
                        "1. **Iron & Embers (Arts District, DTLA)**: Industrial chic with white oak aroma and prime dry-aged steaks.\n"
                        "2. **The Obsidian Room (DTLA)**: Intimate, dark-chic minimalist Japanese omakase.\n"
                        "3. **The Velvet Lounge (Beverly Hills)**: Sultry, old-Hollywood supper club with plush booths."
            )
        elif "profile" in user_text_lower or "preference" in user_text_lower:
            return MockLLMResponse(
                content="Based on the dining history, the user exhibits a strong preference for high-quality artisanal dining, "
                        "specifically coastal seafood and dry-aged steaks, with a moderate-to-high budget ($$-$$$$) and relaxed or moody vibes."
            )

        return MockLLMResponse(
            content="Welcome to EpicureAI. Based on California's culinary dataset, I can assist you in finding top-rated restaurants, "
                    "analyzing culinary trends, matching dietary preferences, or reviewing signature dishes. How can I help you today?"
        )


def get_llm(temperature: float = 0.7) -> Any:
    """Factory function that returns configured LLM or intelligent fallback."""
    # 1. WatsonX
    if settings.WATSONX_APIKEY and settings.WATSONX_PROJECT_ID:
        try:
            from langchain_ibm import ChatWatsonx
            logger.info("Initializing IBM WatsonX Chat Model (%s)", settings.WATSONX_MODEL_ID)
            return ChatWatsonx(
                model_id=settings.WATSONX_MODEL_ID,
                url=settings.WATSONX_URL,
                project_id=settings.WATSONX_PROJECT_ID,
                params={"temperature": temperature, "max_new_tokens": 600}
            )
        except Exception as e:
            logger.warning("Failed to initialize WatsonX LLM: %s. Falling back.", e)

    # 2. OpenAI
    if settings.OPENAI_API_KEY:
        try:
            from langchain_openai import ChatOpenAI
            logger.info("Initializing OpenAI Chat Model (%s)", settings.OPENAI_MODEL)
            return ChatOpenAI(
                model=settings.OPENAI_MODEL,
                temperature=temperature,
                api_key=settings.OPENAI_API_KEY
            )
        except Exception as e:
            logger.warning("Failed to initialize OpenAI LLM: %s. Falling back.", e)

    # 3. Fallback Mock LLM
    logger.info("Running in Deterministic Offline / Demo Mode (No API keys provided)")
    return MockLLM(temperature=temperature)
