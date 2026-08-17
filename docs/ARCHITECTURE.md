# 🏛️ EpicureAI System Architecture & Technical Specifications

**EpicureAI** is an enterprise-grade, multimodal restaurant intelligence and autonomous recommendation platform built on top of modern Agentic AI principles, the **Model Context Protocol (MCP)**, **LangGraph stateful multi-agent workflows**, and **Cross-Modal Reciprocal Rank Fusion (RRF)**.

---

## 1. High-Level Architecture Overview

```mermaid
flowchart TD
    subgraph UI_Layer [User Interface & Client Layer]
        App["Gradio Web Application (app.py)"]
        Tab1["Tab 1: ReAct MCP Concierge"]
        Tab2["Tab 2: Multi-Agent Graph"]
        Tab3["Tab 3: Multimodal RAG Search"]
        Tab4["Tab 4: Data Manager & Stats"]
        App --> Tab1 & Tab2 & Tab3 & Tab4
    end

    subgraph Agentic_Layer [Multi-Agent & ReAct Execution Layer]
        HostAgent["ReAct Agent Runtime (host_engine.py)"]
        LangGraphWorkflow["Stateful Multi-Agent Graph (workflow.py)"]
        Tab1 --> HostAgent
        Tab2 --> LangGraphWorkflow
    end

    subgraph MCP_Layer [Model Context Protocol Ecosystem]
        MCPClient["EpicureMCPClient (client.py)"]
        MCPServer["FastMCP Server: Connoisseur-Server (server.py)"]
        HostAgent --> MCPClient --> MCPServer
        MCPServer --> Tool1["Tool: get_restaurant_info"]
        MCPServer --> Tool2["Tool: recommend_by_vibe"]
        MCPServer --> Tool3["Tool: get_review"]
        MCPServer --> Res1["Resource: culinary-map://california"]
    end

    subgraph LangGraph_Topology [LangGraph 4-Phase Hybrid Orchestration]
        N1["Phase 1: User Profile Generator"]
        N2["Phase 2: Multimodal RAG Retriever"]
        subgraph Phase3_Parallel [Phase 3: 3-Way Concurrent Domain Analysis]
            N3["Food Trend Analyst"]
            N4["Food Style Expert"]
            N5["Nutrition & Dietary Expert"]
        end
        N6["Phase 4: Master Concierge Synthesizer"]

        LangGraphWorkflow --> N1 --> N2
        N2 --> N3 & N4 & N5
        N3 & N4 & N5 --> N6
    end

    subgraph RAG_Engine [Multimodal Vector & Retrieval Engine]
        Embedder["Multimodal Embedder (MiniLM + CLIP)"]
        ChromaStore["Dual-Collection Vector Store (vector_store.py)"]
        RRF["Reciprocal Rank Fusion (RRF) Engine"]
        N2 --> RRF
        Tab3 --> RRF
        RRF --> ChromaStore --> Embedder
    end

    subgraph Data_Persistence [Knowledge Base & Entity Store]
        DB_Restaurants[("structured_restaurant_data.json")]
        DB_Reviews[("augmented_user_review.json")]
        DB_Recipes[("augmented_food_recipe.json")]
        DB_Map[("California-Culinary-Map.txt")]
        DataManager["RestaurantDataManager (data_manager.py)"]

        Tool1 & Tool2 & Tool3 --> DataManager
        ChromaStore --> DB_Restaurants & DB_Recipes & DB_Reviews
        DataManager --> DB_Restaurants & DB_Reviews & DB_Map
        Tab4 --> DataManager
    end
```

---

## 2. Core Subsystems

### A. Model Context Protocol (MCP) Integration
- **Protocol:** Standardized Model Context Protocol over `stdio` transport.
- **Server:** `FastMCP("Epicure-Server")` publishing 3 query tools and 1 raw text culinary resource.
- **Client & Host:** Implements dynamic runtime tool discovery, JSON schema parameter negotiation, roots callbacks, and iterative ReAct loop reasoning.

### B. Stateful Multi-Agent LangGraph Orchestration
The multi-agent system uses a **hybrid sequential-parallel topology** to maximize analytical depth while minimizing latency:

1. **Phase 1: User Profile Generation (Sequential)**
   - Extracts dining persona, budget sensitivity, flavor preferences, and past visit patterns.
2. **Phase 2: Multimodal RAG Candidate Retrieval (Sequential)**
   - Queries the dual vector store using hybrid text-visual embeddings to shortlist top candidate restaurants.
3. **Phase 3: Domain Specialization (3-Way Concurrent Parallel Fan-Out)**
   - **Food Trend Analyst:** Assesses culinary buzz, seasonal highlights, and modern gastronomic movements.
   - **Food Style Expert:** Breaks down culinary authenticity, flavor pairings, and cooking technique execution.
   - **Nutrition Expert:** Evaluates dietary restrictions (vegan, keto, pescatarian, gluten-free) and macronutrient balance.
4. **Phase 4: Master Concierge Synthesis (Sequential Fan-In)**
   - Resolves tradeoffs across the 3 specialist reports to produce a final, definitive dining recommendation with signature dishes and insider tips.

### C. Multimodal Retrieval & Reciprocal Rank Fusion (RRF)
- **Dense Vector Embeddings:** Combines Sentence-Transformers (`all-MiniLM-L6-v2`) for semantic narrative/review search with visual dish feature representations.
- **Reciprocal Rank Fusion (RRF):**
  $$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
  Where $k=60$ and $r_m(d)$ is the rank of document $d$ under retrieval modality $m$.
- **Metadata Filtering:** Pre- and post-filtering capabilities by neighborhood/location, cuisine category, rating thresholds, and maximum price tiers.

### D. Safe Data Management & Ingestion
- **Automated Backup Rotation:** Generates timestamped `.bak` files prior to any database write.
- **Pydantic Validation:** All entities pass strict validation against `Restaurant`, `Recipe`, and `Review` schemas.
- **Zero-Loss Crash Protection:** In-memory fallback and graceful degradation when offline or when external APIs are unavailable.
