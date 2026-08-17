"""Multimodal recipe processing and visual culinary feature extraction."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from ..core.schemas import Recipe

logger = logging.getLogger("EpicureAI.Ingestion.VisionProcessor")


class RecipeVisionProcessor:
    """Processes multimodal culinary recipe records and enriches visual/nutritional metadata."""

    DIETARY_KEYWORDS = {
        "vegan": ["plant-based", "vegan", "dairy-free", "tofu", "jackfruit", "cashew cream"],
        "vegetarian": ["cheese", "paneer", "vegetables", "vegetarian", "basil", "tomato"],
        "gluten_free": ["gluten-free", "tamari", "rice noodle", "quinoa"],
        "keto / low_carb": ["ribeye", "steak", "chicken thighs", "butter", "olive oil", "avocado"],
        "pescatarian": ["snapper", "salmon", "tuna", "octopus", "branzino", "uni", "shrimp", "seafood"],
    }

    def enrich_recipe(self, raw_recipe: Dict[str, Any]) -> Recipe:
        """Parse raw recipe dict and enrich with dietary classification and visual description."""
        name = raw_recipe.get("name", "Unnamed Dish")
        cuisine = raw_recipe.get("cuisine", "International")
        ingredients = raw_recipe.get("ingredients", [])
        directions = raw_recipe.get("directions", [])
        image_desc = raw_recipe.get("image_description") or self._generate_visual_description(name, cuisine, ingredients)

        return Recipe(
            id=raw_recipe.get("id", name),
            name=name,
            cuisine=cuisine,
            servings=raw_recipe.get("servings", 2),
            prep_time=raw_recipe.get("prep_time", "15 mins"),
            cook_time=raw_recipe.get("cook_time", "20 mins"),
            total_time=raw_recipe.get("total_time", "35 mins"),
            ingredients=ingredients,
            directions=directions,
            image_description=image_desc
        )

    def detect_dietary_tags(self, recipe: Recipe) -> List[str]:
        """Infer dietary classification tags from ingredients and recipe description."""
        all_text = " ".join(recipe.ingredients + [recipe.name, str(recipe.image_description)]).lower()
        tags = []

        for tag, keywords in self.DIETARY_KEYWORDS.items():
            if any(k in all_text for k in keywords):
                tags.append(tag)

        return list(set(tags))

    def _generate_visual_description(self, name: str, cuisine: str, ingredients: List[str]) -> str:
        """Generate high-fidelity visual description if image caption is absent."""
        top_ingredients = ", ".join(ingredients[:4]) if ingredients else "fresh culinary components"
        return (
            f"An artisanal presentation of {name}, representing {cuisine} culinary traditions. "
            f"Plated with focus on texture and color contrast, highlighting {top_ingredients}."
        )

    def format_for_multimodal_indexing(self, recipe: Recipe) -> Dict[str, Any]:
        """Format recipe into a unified cross-modal document payload for vector storage."""
        dietary_tags = self.detect_dietary_tags(recipe)
        searchable_text = (
            f"Dish: {recipe.name}\n"
            f"Cuisine: {recipe.cuisine}\n"
            f"Dietary: {', '.join(dietary_tags)}\n"
            f"Ingredients: {', '.join(recipe.ingredients)}\n"
            f"Visual Presentation: {recipe.image_description}"
        )
        return {
            "id": f"recipe_{recipe.id}",
            "text": searchable_text,
            "metadata": {
                "dish_name": recipe.name,
                "cuisine": recipe.cuisine,
                "dietary_tags": ",".join(dietary_tags),
                "total_time": recipe.total_time or "",
                "type": "recipe"
            }
        }
