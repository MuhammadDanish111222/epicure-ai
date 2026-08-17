"""Cross-Modal Late Fusion and Reciprocal Rank Fusion (RRF) Retrieval Pipeline."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
from .vector_store import MultimodalVectorStore

logger = logging.getLogger("EpicureAI.RAG.HybridRetriever")


class HybridRAGRetriever:
    """Multimodal RAG Retriever combining dense textual, visual, and metadata signals."""

    def __init__(self, vector_store: Optional[MultimodalVectorStore] = None) -> None:
        self.vector_store = vector_store or MultimodalVectorStore()

    def reciprocal_rank_fusion(
        self,
        ranked_lists: List[List[Tuple[Dict[str, Any], float]]],
        k: int = 60,
        top_n: int = 5
    ) -> List[Dict[str, Any]]:
        """Combine multiple retrieval results using Reciprocal Rank Fusion (RRF)."""
        rrf_scores: Dict[str, float] = {}
        doc_lookup: Dict[str, Dict[str, Any]] = {}

        for rank_list in ranked_lists:
            for rank, (doc, _) in enumerate(rank_list):
                name = doc.get("name") or doc.get("restaurant_name") or str(doc.get("itemId"))
                if not name:
                    continue

                doc_lookup[name] = doc
                score = 1.0 / (k + rank + 1)
                rrf_scores[name] = rrf_scores.get(name, 0.0) + score

        sorted_names = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for name, score in sorted_names[:top_n]:
            doc = doc_lookup[name]
            doc_copy = dict(doc)
            doc_copy["rrf_score"] = round(score, 4)
            results.append(doc_copy)

        return results

    def retrieve_candidates(
        self,
        query: str,
        visual_cue: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve candidate restaurants using hybrid text-visual score fusion."""
        # 1. Text semantic search
        text_matches = self.vector_store.search_restaurants(query, top_k=top_k * 2, filters=filters)

        # 2. Visual / Vibe search if visual cue is provided
        if visual_cue:
            visual_matches = self.vector_store.search_restaurants(f"{query} {visual_cue}", top_k=top_k * 2, filters=filters)
            fused = self.reciprocal_rank_fusion([text_matches, visual_matches], top_n=top_k)
            return fused

        # Fallback to direct text matches formatted
        return [dict(doc, similarity=round(score, 4)) for doc, score in text_matches[:top_k]]

    def format_retrieval_context(self, candidates: List[Dict[str, Any]]) -> str:
        """Format candidate restaurants into structured RAG prompt context."""
        if not candidates:
            return "No matching restaurants found in the database."

        context_lines = []
        for i, c in enumerate(candidates, 1):
            name = c.get("name") or c.get("restaurant_name")
            location = c.get("location") or c.get("neighborhood", "N/A")
            cuisine = c.get("food_style") or c.get("cuisine", "N/A")
            rating = c.get("rating", "N/A")
            price = c.get("price_range", "N/A")
            sigs = c.get("signatures") or c.get("signature_dish", [])
            sigs_str = ", ".join(sigs) if isinstance(sigs, list) else str(sigs)
            vibe = c.get("vibe") or c.get("vibes", "N/A")
            desc = c.get("environment") or c.get("description", "")

            context_lines.append(
                f"[{i}] {name} ({location})\n"
                f"    Cuisine: {cuisine} | Rating: {rating}/5 | Price Tier: {price}\n"
                f"    Atmosphere: {vibe}\n"
                f"    Signatures: {sigs_str}\n"
                f"    Environment: {desc}\n"
            )

        return "\n".join(context_lines)
