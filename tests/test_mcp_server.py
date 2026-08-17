"""Unit tests for Model Context Protocol (MCP) Server tools and resources."""

import json
import pytest
from src.mcp.server import (
    get_restaurant_info,
    recommend_by_vibe,
    get_review,
    get_culinary_map
)


def test_mcp_get_restaurant_info():
    # Test existing restaurant
    res_raw = get_restaurant_info("Iron & Embers")
    res = json.loads(res_raw)
    assert res["status"] == "found"
    assert res["count"] >= 1
    assert "Iron & Embers" in res["results"][0]["name"]

    # Test not found
    not_found_raw = get_restaurant_info("NonExistentGalaxyBistro")
    not_found = json.loads(not_found_raw)
    assert not_found["status"] == "not_found"


def test_mcp_recommend_by_vibe():
    res_raw = recommend_by_vibe("moody")
    res = json.loads(res_raw)
    assert "structured_matches" in res
    assert res["structured_matches_count"] >= 1


def test_mcp_get_review():
    res_raw = get_review("Mar de Cortez")
    res = json.loads(res_raw)
    assert res["status"] == "found"
    assert "review_text" in res
    assert res["rating"] is not None


def test_mcp_resource_culinary_map():
    content = get_culinary_map()
    assert isinstance(content, str)
    assert len(content) > 100
