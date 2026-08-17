"""High-reliability JSON Database Manager with Automatic Backups and CRUD Operations."""

from __future__ import annotations

import json
import os
import shutil
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from ..core.schemas import Restaurant
from ..core.config import settings

logger = logging.getLogger("EpicureAI.Ingestion.DataManager")


class RestaurantDataManager:
    """Enterprise-grade data management layer with automated backup protection."""

    def __init__(
        self,
        data_path: Optional[Union[str, Path]] = None,
        backup_path: Optional[Union[str, Path]] = None
    ) -> None:
        self.data_path = Path(data_path or settings.RESTAURANTS_FILE)
        self.backup_path = Path(backup_path or str(self.data_path) + ".bak")

    def load_records(self) -> List[Dict[str, Any]]:
        """Load all restaurant records safely. Returns empty list if missing or corrupted."""
        if not self.data_path.exists():
            logger.warning("Database file not found at %s. Initializing empty dataset.", self.data_path)
            return []

        try:
            with open(self.data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception as e:
            logger.error("Error reading database %s: %s", self.data_path, e)
            return []

    def save_records(self, records: List[Dict[str, Any]]) -> bool:
        """Create a backup of the current database and write updated records safely."""
        try:
            # Create automated backup
            if self.data_path.exists():
                self.backup_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.data_path, self.backup_path)

            self.data_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.data_path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=4, ensure_ascii=False)
            logger.info("Successfully saved %d records to %s", len(records), self.data_path)
            return True
        except Exception as e:
            logger.error("Failed to save records: %s", e)
            return False

    def add_restaurant(self, restaurant: Union[Restaurant, Dict[str, Any]]) -> bool:
        """Validate and append a new restaurant record."""
        validated_record = restaurant if isinstance(restaurant, Restaurant) else Restaurant(**restaurant)
        records = self.load_records()

        # Check for duplicates by name
        for r in records:
            if r.get("name", "").strip().lower() == validated_record.name.strip().lower():
                logger.warning("Restaurant '%s' already exists in the database.", validated_record.name)
                return False

        records.append(validated_record.model_dump())
        return self.save_records(records)

    def get_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """Find a restaurant by exact or partial name match."""
        query = name.strip().lower()
        records = self.load_records()
        for r in records:
            r_name = str(r.get("name") or r.get("restaurant_name") or "").lower()
            if query in r_name or r_name in query:
                return r
        return None

    def search(
        self,
        cuisine: Optional[str] = None,
        location: Optional[str] = None,
        vibe: Optional[str] = None,
        min_rating: Optional[float] = None,
        max_price: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Filter restaurants by multi-attribute criteria."""
        results = []
        for r in self.load_records():
            # Rating filter
            rating = r.get("rating")
            if min_rating is not None and (rating is None or rating < min_rating):
                continue

            # Price filter
            price = r.get("price_range")
            if max_price is not None and price is not None and price > max_price:
                continue

            # Cuisine filter
            if cuisine:
                c_field = str(r.get("food_style") or r.get("cuisine") or "").lower()
                if cuisine.lower() not in c_field:
                    continue

            # Location filter
            if location:
                l_field = str(r.get("location") or r.get("neighborhood") or "").lower()
                if location.lower() not in l_field:
                    continue

            # Vibe filter
            if vibe:
                v_field = str(r.get("vibe") or r.get("vibes") or r.get("environment") or "").lower()
                if vibe.lower() not in v_field:
                    continue

            results.append(r)

        return results

    def get_database_stats(self) -> Dict[str, Any]:
        """Generate high-level analytics over the restaurant dataset."""
        records = self.load_records()
        if not records:
            return {"total_restaurants": 0}

        ratings = [r["rating"] for r in records if r.get("rating") is not None]
        avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else 0.0

        cuisines: Dict[str, int] = {}
        neighborhoods: Dict[str, int] = {}

        for r in records:
            c = str(r.get("food_style") or r.get("cuisine") or "Other").strip()
            loc = str(r.get("location") or r.get("neighborhood") or "Other").strip()
            cuisines[c] = cuisines.get(c, 0) + 1
            neighborhoods[loc] = neighborhoods.get(loc, 0) + 1

        return {
            "total_restaurants": len(records),
            "average_rating": avg_rating,
            "top_cuisines": sorted(cuisines.items(), key=lambda x: x[1], reverse=True)[:5],
            "top_locations": sorted(neighborhoods.items(), key=lambda x: x[1], reverse=True)[:5],
            "backup_available": self.backup_path.exists()
        }
