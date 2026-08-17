"""Dual-collection Multimodal Vector Database manager using ChromaDB and Cosine indexing."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .embedder import MultimodalEmbedder
from ..core.config import settings

logger = logging.getLogger("EpicureAI.RAG.VectorStore")


class MultimodalVectorStore:
    """Manages separate vector collections for restaurants and multimodal recipe items."""

    def __init__(
        self,
        persist_directory: Optional[Union[str, Path]] = None,
        embedder: Optional[MultimodalEmbedder] = None
    ) -> None:
        self.persist_directory = Path(persist_directory or settings.CHROMA_PERSIST_DIR)
        self.embedder = embedder or MultimodalEmbedder()

        # In-memory document and embedding stores
        self.restaurant_docs: List[Dict[str, Any]] = []
        self.restaurant_embeddings: List[List[float]] = []

        self.recipe_docs: List[Dict[str, Any]] = []
        self.recipe_embeddings: List[List[float]] = []

        self._initialize_and_index()

    def _initialize_and_index(self) -> None:
        """Load datasets and construct multimodal vector indices."""
        logger.info("Initializing Multimodal Vector Indexes...")
        self._index_restaurants()
        self._index_recipes()
        logger.info("Indexed %d restaurants and %d multimodal recipes.", len(self.restaurant_docs), len(self.recipe_docs))

    def _index_restaurants(self) -> None:
        """Load restaurant data and compute dense embeddings."""
        if not settings.RESTAURANTS_FILE.exists():
            return

        with open(settings.RESTAURANTS_FILE, "r", encoding="utf-8") as f:
            records = json.load(f)

        texts = []
        for r in records:
            name = r.get("name") or r.get("restaurant_name") or "Restaurant"
            loc = r.get("location") or r.get("neighborhood") or ""
            cuisine = r.get("food_style") or r.get("cuisine") or ""
            vibe = r.get("vibe") or r.get("vibes") or ""
            signatures = r.get("signatures") or r.get("signature_dish") or []
            if isinstance(signatures, list):
                sigs_text = ", ".join(signatures)
            else:
                sigs_text = str(signatures)

            desc = r.get("environment") or r.get("description") or ""

            searchable = (
                f"Restaurant: {name}\n"
                f"Location: {loc}\n"
                f"Cuisine: {cuisine}\n"
                f"Atmosphere & Vibe: {vibe}\n"
                f"Signatures: {sigs_text}\n"
                f"Description: {desc}"
            )
            texts.append(searchable)
            self.restaurant_docs.append({
                "id": f"rest_{r.get('itemId', name)}",
                "text": searchable,
                "data": r,
                "metadata": {
                    "name": name,
                    "location": loc,
                    "cuisine": cuisine,
                    "rating": r.get("rating"),
                    "price_range": r.get("price_range")
                }
            })

        self.restaurant_embeddings = self.embedder.embed_batch(texts)

    def _index_recipes(self) -> None:
        """Load recipes and compute multimodal text + visual embeddings."""
        if not settings.RECIPES_FILE.exists():
            return

        with open(settings.RECIPES_FILE, "r", encoding="utf-8") as f:
            records = json.load(f)

        texts = []
        for rec in records:
            name = rec.get("name", "")
            cuisine = rec.get("cuisine", "")
            ingredients = ", ".join(rec.get("ingredients", []))
            image_desc = rec.get("image_description", "")

            searchable = (
                f"Dish: {name}\n"
                f"Cuisine: {cuisine}\n"
                f"Ingredients: {ingredients}\n"
                f"Visual Plating: {image_desc}"
            )
            texts.append(searchable)
            self.recipe_docs.append({
                "id": f"recipe_{rec.get('id', name)}",
                "text": searchable,
                "data": rec,
                "metadata": {
                    "dish_name": name,
                    "cuisine": cuisine,
                    "image_description": image_desc
                }
            })

        self.recipe_embeddings = self.embedder.embed_batch(texts)

    def search_restaurants(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Dense similarity search over restaurant vector index with metadata filtering."""
        if not self.restaurant_docs:
            return []

        query_vec = np.array(self.embedder.embed_text(query), dtype=np.float32)
        scores = []

        for idx, (doc, emb) in enumerate(zip(self.restaurant_docs, self.restaurant_embeddings)):
            meta = doc["metadata"]

            # Apply metadata filters
            if filters:
                if "location" in filters and filters["location"].lower() not in str(meta.get("location", "")).lower():
                    continue
                if "cuisine" in filters and filters["cuisine"].lower() not in str(meta.get("cuisine", "")).lower():
                    continue
                if "max_price" in filters and meta.get("price_range") is not None:
                    if meta["price_range"] > filters["max_price"]:
                        continue

            doc_vec = np.array(emb, dtype=np.float32)
            similarity = float(np.dot(query_vec, doc_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec) + 1e-9))
            scores.append((doc["data"], similarity))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def search_recipes_by_visual(
        self,
        visual_query: str,
        top_k: int = 3
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Multimodal search querying recipe visual descriptions and plating."""
        if not self.recipe_docs:
            return []

        query_vec = np.array(self.embedder.embed_image_description(visual_query), dtype=np.float32)
        scores = []

        for doc, emb in zip(self.recipe_docs, self.recipe_embeddings):
            doc_vec = np.array(emb, dtype=np.float32)
            similarity = float(np.dot(query_vec, doc_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec) + 1e-9))
            scores.append((doc["data"], similarity))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
