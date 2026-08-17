"""Unstructured-to-Structured LLM Data Extraction Engine."""

from __future__ import annotations

import json
import re
import logging
from typing import Any, Dict, List, Optional, Tuple
from ..core.schemas import Restaurant
from ..core.config import get_llm

logger = logging.getLogger("EpicureAI.Ingestion.Extractor")


EXTRACTION_SYSTEM_PROMPT = """
You are an expert culinary data extraction assistant.
Convert the provided restaurant description into exactly one valid JSON object.

Extraction Guidelines:
1. Extract details only from the supplied text; do not hallucinate unsupported facts.
2. Return strictly valid JSON with no markdown backticks or commentary.
3. Use the following schema keys:
   - name (string)
   - location (string)
   - type (string)
   - food_style (string)
   - rating (float or null, e.g. 4.5)
   - price_range (integer 1-4, e.g. $ is 1, $$$$ is 4, or null)
   - signatures (list of strings)
   - vibe (string or list of strings)
   - environment (string)
   - shortcomings (list of strings)
""".strip()


class RestaurantExtractor:
    """Extracts structured entities from unstructured restaurant narratives."""

    def __init__(self, llm: Optional[Any] = None) -> None:
        self.llm = llm or get_llm(temperature=0.1)

    def build_prompt(self, paragraph: str) -> Tuple[str, str]:
        """Construct system and user messages for structured extraction."""
        user_prompt = f"Convert this restaurant paragraph into the structured JSON schema:\n\n{paragraph}"
        return EXTRACTION_SYSTEM_PROMPT, user_prompt

    def extract_from_text(self, paragraph: str) -> Optional[Restaurant]:
        """Extract a single structured Restaurant object from a text paragraph."""
        if not paragraph or not paragraph.strip():
            return None

        # 1. First attempt with LLM
        try:
            from langchain_core.messages import SystemMessage, HumanMessage
            sys_msg, user_msg = self.build_prompt(paragraph)
            response = self.llm.invoke([SystemMessage(content=sys_msg), HumanMessage(content=user_msg)])
            content = getattr(response, "content", str(response)).strip()

            # Clean JSON formatting if wrapped in code blocks
            clean_json = re.sub(r"^```(json)?\n?", "", content)
            clean_json = re.sub(r"\n?```$", "", clean_json).strip()

            data = json.loads(clean_json)
            if isinstance(data, list) and len(data) > 0:
                data = data[0]
            if isinstance(data, dict):
                return Restaurant(**data)
        except Exception as e:
            logger.warning("LLM extraction failed or returned unparseable output: %s. Using heuristic parser.", e)

        # 2. Heuristic rule-based fallback parser
        return self._heuristic_fallback_parse(paragraph)

    def _heuristic_fallback_parse(self, text: str) -> Restaurant:
        """Heuristic fallback extraction when LLM is offline or output is malformed."""
        name_match = re.search(r"\*\*([^*]+)\*\*", text)
        name = name_match.group(1).strip() if name_match else "Culinary Establishment"

        rating_match = re.search(r"(\d\.\d)/5", text)
        rating = float(rating_match.group(1)) if rating_match else None

        price_match = re.search(r"Price range:\s*(\$+)", text)
        price_range = len(price_match.group(1)) if price_match else 2

        # Extract location if found
        location = ""
        loc_match = re.findall(r"\*\*([^*]+)\*\*", text)
        if len(loc_match) > 1:
            location = loc_match[1]

        return Restaurant(
            name=name,
            location=location,
            type="Bistro / Eatery",
            food_style="Californian / Contemporary",
            rating=rating,
            price_range=price_range,
            signatures=[],
            vibe="Ambient",
            environment=text[:180],
            shortcomings=[]
        )

    def extract_from_culinary_map(self, file_content: str) -> List[Restaurant]:
        """Batch extract all restaurant entities from a full Culinary Map text file."""
        paragraphs = [p.strip() for p in file_content.split("\n\n") if p.strip()]
        restaurants: List[Restaurant] = []

        for p in paragraphs:
            if p.startswith("###"):
                continue
            res = self.extract_from_text(p)
            if res:
                restaurants.append(res)

        return restaurants
