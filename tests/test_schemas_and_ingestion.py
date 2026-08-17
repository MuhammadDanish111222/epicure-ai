"""Unit tests for schemas, data extraction, vision processing, and database manager."""

import json
import pytest
from pathlib import Path
from src.core.schemas import Restaurant, Review, Recipe, UserPreference
from src.ingestion.extractor import RestaurantExtractor
from src.ingestion.vision_processor import RecipeVisionProcessor
from src.ingestion.data_manager import RestaurantDataManager


def test_restaurant_schema_validation():
    data = {
        "name": "The Gilded Artichoke",
        "location": "Silver Lake",
        "type": "Upscale Bistro",
        "food_style": "Farm-to-Table Californian",
        "rating": 4.5,
        "price_range": "$$$$",
        "signatures": ["lavender-rubbed roasted chicken", "heirloom tomato tarts"],
        "vibe": "bohemian chic",
        "environment": "High-end greenhouse feel with reclaimed wood.",
        "shortcomings": []
    }
    restaurant = Restaurant(**data)
    assert restaurant.name == "The Gilded Artichoke"
    assert restaurant.price_range == 4
    assert len(restaurant.signatures) == 2
    assert "bohemian chic" in restaurant.vibe_list


def test_recipe_vision_processor():
    raw_recipe = {
        "id": 101,
        "name": "Zesty Octopus Ceviche",
        "cuisine": "Baja Mexican",
        "ingredients": ["fresh octopus", "lime juice", "cilantro", "serrano pepper", "avocado"],
        "directions": ["Toss ingredients together in chilled bowl."],
        "image_description": "Vibrant seafood ceviche served in a chilled glass bowl with tortilla chips."
    }
    processor = RecipeVisionProcessor()
    recipe = processor.enrich_recipe(raw_recipe)
    tags = processor.detect_dietary_tags(recipe)

    assert recipe.name == "Zesty Octopus Ceviche"
    assert "pescatarian" in tags
    doc_payload = processor.format_for_multimodal_indexing(recipe)
    assert doc_payload["id"] == "recipe_101"
    assert "Baja Mexican" in doc_payload["text"]


def test_restaurant_extractor_fallback():
    paragraph = (
        "**Iron & Embers** in **DTLA** is a **moody** **industrial American steakhouse**. "
        "With a **4.8/5** rating, it features 45-day dry-aged ribeye. Price range: $$$$"
    )
    extractor = RestaurantExtractor()
    extracted = extractor._heuristic_fallback_parse(paragraph)

    assert extracted.name == "Iron & Embers"
    assert extracted.rating == 4.8
    assert extracted.price_range == 4


def test_data_manager_crud(tmp_path: Path):
    db_file = tmp_path / "test_restaurants.json"
    backup_file = tmp_path / "test_restaurants.json.bak"

    initial_data = [
        {"name": "Baja Bites", "food_style": "Mexican", "rating": 4.3, "price_range": 1, "location": "Venice"}
    ]
    with open(db_file, "w", encoding="utf-8") as f:
        json.dump(initial_data, f)

    mgr = RestaurantDataManager(data_path=db_file, backup_path=backup_file)

    # 1. Load records
    records = mgr.load_records()
    assert len(records) == 1
    assert records[0]["name"] == "Baja Bites"

    # 2. Add restaurant
    new_res = Restaurant(
        name="Sakura Garden",
        location="Little Tokyo",
        type="Kaiseki",
        food_style="Japanese",
        rating=4.9,
        price_range=3,
        environment="Zen ambience"
    )
    added = mgr.add_restaurant(new_res)
    assert added is True
    assert len(mgr.load_records()) == 2
    assert backup_file.exists()

    # 3. Duplicate prevention
    duplicate_res = Restaurant(name="Sakura Garden", environment="Zen")
    assert mgr.add_restaurant(duplicate_res) is False

    # 4. Search
    found = mgr.search(cuisine="Japanese")
    assert len(found) == 1
    assert found[0]["name"] == "Sakura Garden"

    # 5. Stats
    stats = mgr.get_database_stats()
    assert stats["total_restaurants"] == 2
    assert stats["average_rating"] == 4.6
