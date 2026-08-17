"""Unit tests for Multimodal Embeddings, Vector Store, and Hybrid RRF Retrieval."""

import pytest
from src.rag.embedder import MultimodalEmbedder
from src.rag.vector_store import MultimodalVectorStore
from src.rag.hybrid_retriever import HybridRAGRetriever


def test_embedder_deterministic_and_normalization():
    embedder = MultimodalEmbedder()
    vec1 = embedder.embed_text("lavender roasted chicken")
    vec2 = embedder.embed_text("lavender roasted chicken")

    assert len(vec1) == embedder.dimension
    assert vec1 == vec2  # Deterministic consistency
    # Check that norm is close to 1.0
    import numpy as np
    norm = np.linalg.norm(vec1)
    assert np.isclose(norm, 1.0, atol=1e-3)


def test_vector_store_search():
    store = MultimodalVectorStore()
    results = store.search_restaurants("dry-aged steakhouse", top_k=3)

    assert len(results) > 0
    top_doc, score = results[0]
    assert "name" in top_doc or "restaurant_name" in top_doc
    assert score <= 1.0


def test_hybrid_rrf_fusion():
    retriever = HybridRAGRetriever()
    ranked_1 = [
        ({"name": "Iron & Embers", "cuisine": "Steakhouse"}, 0.95),
        ({"name": "Mar de Cortez", "cuisine": "Seafood"}, 0.85)
    ]
    ranked_2 = [
        ({"name": "Iron & Embers", "cuisine": "Steakhouse"}, 0.92),
        ({"name": "The Obsidian Room", "cuisine": "Japanese"}, 0.88)
    ]

    fused = retriever.reciprocal_rank_fusion([ranked_1, ranked_2], top_n=2)
    assert len(fused) == 2
    assert fused[0]["name"] == "Iron & Embers"  # Highest rank across both lists
    assert "rrf_score" in fused[0]


def test_hybrid_candidate_retrieval_and_formatting():
    retriever = HybridRAGRetriever()
    candidates = retriever.retrieve_candidates(query="coastal tacos near pier", top_k=3)
    assert len(candidates) > 0

    context_str = retriever.format_retrieval_context(candidates)
    assert len(context_str) > 50
    assert "Cuisine:" in context_str
