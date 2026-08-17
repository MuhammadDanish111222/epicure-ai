"""FastMCP Server exposing California restaurant tools and culinary knowledge resources."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from fastmcp import FastMCP
except ImportError:
    # Minimal FastMCP interface mock for offline compatibility
    class FastMCP:  # type: ignore
        def __init__(self, name: str) -> None:
            self.name = name
        def resource(self, uri: str):
            def decorator(f): return f
            return decorator
        def tool(self):
            def decorator(f): return f
            return decorator
        def run(self): pass

from ..core.config import settings

logger = logging.getLogger("EpicureAI.MCP.Server")

# Initialize MCP server
mcp = FastMCP("Epicure-Server")


def _load_json_data(file_path: Path) -> List[Dict[str, Any]]:
    """Load JSON data list safely."""
    if not file_path.exists():
        logger.warning("MCP data file missing: %s", file_path)
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception as e:
        logger.error("Error reading %s: %s", file_path, e)
        return []


def load_restaurants() -> List[Dict[str, Any]]:
    return _load_json_data(settings.RESTAURANTS_FILE)


def load_reviews() -> List[Dict[str, Any]]:
    return _load_json_data(settings.REVIEWS_FILE)


def _restaurant_name(r: Dict[str, Any]) -> str:
    return str(r.get("name") or r.get("restaurant_name") or "").strip()


def _format_summary(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": _restaurant_name(r),
        "location": r.get("location") or r.get("neighborhood") or "N/A",
        "cuisine": r.get("food_style") or r.get("cuisine") or "N/A",
        "type": r.get("type", "N/A"),
        "rating": r.get("rating", "N/A"),
        "price_range": r.get("price_range", "N/A"),
        "signatures": r.get("signatures") or r.get("signature_dish") or [],
        "vibe": r.get("vibe") or r.get("vibes") or [],
        "description": r.get("environment") or r.get("description") or "",
        "itemId": r.get("itemId")
    }


# ==============================================================================
# MCP Resource
# ==============================================================================

@mcp.resource("culinary-map://california")
def get_culinary_map() -> str:
    """Return the complete raw California Culinary Map narrative."""
    if not settings.CULINARY_MAP_FILE.exists():
        return "California Culinary Map data file not found."
    return settings.CULINARY_MAP_FILE.read_text(encoding="utf-8")


# ==============================================================================
# MCP Tools
# ==============================================================================

@mcp.tool()
def get_restaurant_info(restaurant_name: str) -> str:
    """Search for a specific restaurant by name and return structured details."""
    query = str(restaurant_name or "").lower().strip()
    if not query:
        return json.dumps({"status": "invalid_request", "message": "Please specify a restaurant name."}, indent=2)

    matches = []
    for r in load_restaurants():
        name = _restaurant_name(r).lower()
        if name and (query in name or name in query):
            matches.append(_format_summary(r))

    if not matches:
        return json.dumps({
            "status": "not_found",
            "message": f"No restaurant found matching '{restaurant_name}'.",
            "suggestion": "Try searching for partial names such as 'Iron', 'Sakura', or 'Gilded'."
        }, indent=2)

    return json.dumps({"status": "found", "count": len(matches), "results": matches}, indent=2, ensure_ascii=False)


@mcp.tool()
def recommend_by_vibe(vibe: str) -> str:
    """Find restaurants matching a specific atmosphere, aesthetic, or vibe keyword."""
    vibe_query = str(vibe or "").lower().strip()
    if not vibe_query:
        return json.dumps({"status": "invalid_request", "message": "Please specify a vibe keyword."}, indent=2)

    matches = []
    for r in load_restaurants():
        summary = _format_summary(r)
        search_blob = f"{summary['vibe']} {summary['description']} {summary['type']}".lower()

        if vibe_query in search_blob:
            matches.append({
                "name": summary["name"],
                "location": summary["location"],
                "cuisine": summary["cuisine"],
                "rating": summary["rating"],
                "vibe": summary["vibe"],
                "price_range": summary["price_range"]
            })

    # Also search raw culinary map paragraphs
    raw_excerpts = []
    if settings.CULINARY_MAP_FILE.exists():
        raw_text = settings.CULINARY_MAP_FILE.read_text(encoding="utf-8")
        for p in raw_text.split("\n\n"):
            p_str = p.strip()
            if p_str and vibe_query in p_str.lower():
                raw_excerpts.append(p_str[:250] + "...")

    return json.dumps({
        "vibe_searched": vibe,
        "structured_matches_count": len(matches),
        "structured_matches": matches[:6],
        "narrative_excerpts": raw_excerpts[:3]
    }, indent=2, ensure_ascii=False)


@mcp.tool()
def get_review(restaurant_name: str) -> str:
    """Retrieve detailed diner reviews and ratings for a restaurant."""
    query = str(restaurant_name or "").lower().strip()
    if not query:
        return json.dumps({"status": "invalid_request", "message": "Please specify a restaurant name."}, indent=2)

    reviews = load_reviews()
    restaurants = load_restaurants()
    id_to_name = {str(r.get("itemId")): _restaurant_name(r) for r in restaurants if r.get("itemId") is not None}

    match = None
    for rev in reviews:
        rev_name = str(rev.get("restaurant_name") or rev.get("restaurant") or id_to_name.get(str(rev.get("itemId")), "")).strip()
        if rev_name and (query in rev_name.lower() or rev_name.lower() in query):
            match = (rev, rev_name)
            break

    if not match:
        return json.dumps({
            "status": "not_found",
            "message": f"No review found for '{restaurant_name}'.",
            "suggestion": "Check spelling or search for popular spots like 'Iron & Embers' or 'Sakura Garden'."
        }, indent=2)

    rev_data, r_name = match
    image_desc = rev_data.get("image_description") or rev_data.get("image_captions") or "N/A"

    return json.dumps({
        "status": "found",
        "restaurant": r_name,
        "reviewer": rev_data.get("userId", "Anonymous Foodie"),
        "rating": rev_data.get("rating", "N/A"),
        "review_text": rev_data.get("text") or rev_data.get("review_text", "N/A"),
        "visual_notes": image_desc,
        "visit_date": rev_data.get("date") or rev_data.get("visit_date", "Recent")
    }, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    logger.info("Starting Epicure FastMCP Server...")
    mcp.run()
