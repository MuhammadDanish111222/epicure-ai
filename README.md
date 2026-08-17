<div align="center">

# 🌟 EpicureAI
### **Autonomous Multi-Agent & Multimodal RAG Restaurant Intelligence Platform**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Model Context Protocol](https://img.shields.io/badge/Protocol-Model_Context_Protocol_(MCP)-0052CC.svg?logo=anthropic&logoColor=white)](https://modelcontextprotocol.io/)
[![LangGraph](https://img.shields.io/badge/Multi--Agent-LangGraph_StateGraph-FF6F00.svg)](https://langchain-ai.github.io/langgraph/)
[![Vector DB](https://img.shields.io/badge/Vector_Store-ChromaDB_&_RRF-792EE5.svg)](https://www.trychroma.com/)
[![Web UI](https://img.shields.io/badge/Interface-Gradio_Production_UI-orange.svg)](https://gradio.app/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Tests Passing](https://img.shields.io/badge/Tests-Pytest_Suite_Passing-brightgreen.svg)](#-test-suite--quality-assurance)

<p align="center">
  <b>An enterprise-grade, end-to-end AI dining intelligence platform integrating FastMCP tool discovery, 6-agent collaborative LangGraph workflows, and cross-modal Reciprocal Rank Fusion (RRF) retrieval.</b>
</p>

---

[Key Features](#-key-features) • [System Architecture](#-system-architecture) • [Multi-Agent Topology](#-multi-agent-collaborative-system) • [Quick Start](#-quick-start) • [Web Application](#-interactive-web-application) • [Test Suite](#-test-suite--quality-assurance)

</div>

---

## 📌 Executive Summary

**EpicureAI** is an advanced AI platform designed to transform how users discover, evaluate, and experience gastronomy. Moving beyond conventional keyword search or naive single-prompt LLM wrappers, EpicureAI unifies three cutting-edge AI paradigms into a cohesive, production-ready system:

1. **Model Context Protocol (MCP) Standard**: Decoupled, extensible tool and knowledge resources consumed by an autonomous ReAct host agent over stdio transport.
2. **Stateful Multi-Agent Orchestration (LangGraph)**: A 6-agent hybrid pipeline combining sequential persona generation, RAG candidate retrieval, 3-way concurrent parallel analysis (Trend, Style, Nutrition), and executive consensus synthesis.
3. **Cross-Modal Hybrid RAG & Vector Engine**: Dual-collection vector store utilizing Sentence-Transformers and visual dish representations fused via Reciprocal Rank Fusion (RRF).

---

## ✨ Key Features

| Capability | Technical Implementation | Impact |
| :--- | :--- | :--- |
| **Model Context Protocol (MCP)** | FastMCP server publishing 3 tools (`get_restaurant_info`, `recommend_by_vibe`, `get_review`) + 1 resource | Tool-agnostic architecture allowing any MCP-compatible LLM host to dynamically discover dining capabilities. |
| **6-Agent LangGraph Pipeline** | Stateful `StateGraph` with 3-way parallel fan-out and fan-in synthesis | Eliminates single-agent bias by separating persona profiling, trend analysis, culinary craftsmanship, and nutrition. |
| **Multimodal Hybrid RAG** | Late fusion & Reciprocal Rank Fusion ($k=60$) over text semantics & visual plating embeddings | High-precision retrieval across both narrative descriptions and visual dish aesthetics. |
| **Resilient Data Management** | Pydantic v2 schemas + automatic `.bak` rotation and CRUD engine | Enterprise data integrity with schema guarantees and zero-loss crash protection. |
| **Provider-Agnostic LLM Gateway** | Supports **IBM WatsonX**, **OpenAI GPT-4o**, **Anthropic Claude**, and **Offline Mock Mode** | Runs immediately anywhere without requiring active paid API keys. |
| **Interactive Gradio Web Suite** | 4-tab dashboard (ReAct Concierge, Multi-Agent Trace, RAG Explorer, Data Manager) | Full-featured user experience for live dining discovery and operational monitoring. |

---

## 🏛️ System Architecture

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

## 👥 Multi-Agent Collaborative System

The platform's flagship reasoning engine employs 6 specialized AI agents running in a hybrid stateful graph:

```
[User Input / History]
          │
          ▼
┌────────────────────────────────────────┐
│  Phase 1: User Profile Generator       │ ➔ Synthesizes taste, budget, dietary needs
└────────────────────────────────────────┘
          │
          ▼
┌────────────────────────────────────────┐
│  Phase 2: Multimodal RAG Retriever     │ ➔ Queries dual vector index via score fusion
└────────────────────────────────────────┘
          │
          ├───────────────────────────────┬───────────────────────────────┐
          ▼                               ▼                               ▼
┌───────────────────┐           ┌───────────────────┐           ┌───────────────────┐
│ Food Trend        │           │ Food Style        │           │ Nutrition &       │
│ Analyst (Parallel)│           │ Expert (Parallel) │           │ Dietary Expert    │
└───────────────────┘           └───────────────────┘           └───────────────────┘
          │                               │                               │
          └───────────────────────────────┼───────────────────────────────┘
                                          │
                                          ▼
                        ┌───────────────────────────────────┐
                        │ Phase 4: Master Concierge         │ ➔ Final Curated Dining
                        │ Synthesizer (Sequential Fan-In)   │   Recommendation
                        └───────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & Set Up Environment

```bash
# Clone the repository
git clone https://github.com/MuhammadDanish111222/epicure-ai.git
cd epicure-ai

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional)

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

> **Note**: If no API keys are provided in `.env`, the application automatically activates its **Deterministic Offline Evaluation Engine**, allowing full testing of all agents, MCP tools, and RAG search without incurring API costs.

### 3. Launch the Web Application

```bash
python app.py
```
Open [http://localhost:7860](http://localhost:7860) in your browser.

---

## 🖥️ Interactive Web Application

The application features 4 dedicated dashboards:

### 💬 1. AI Concierge (MCP ReAct Agent)
- Autonomous ReAct thought-action-observation loop.
- Discovers MCP server tools dynamically and fetches real-time structured data and reviews.
- Includes quick-start chips for atmosphere searches ("moody spots", "zen sushi in Little Tokyo").

### 🤖 2. Multi-Agent Deliberation Graph
- Real-time visualization of the 6-agent collaborative reasoning pipeline.
- Includes preset user personas: *The Health-Conscious Gourmet*, *The Adventurous Gastronome*, and *The Romantic Luxury Date*.
- Displays individual critique panels for Trends, Culinary Styles, and Nutrition alongside the Master Recommendation.

### 🔍 3. Multimodal Hybrid RAG Search
- Multi-query cross-modal search fusing textual semantics with visual dish plating descriptions.
- Dynamic filtering by neighborhood, cuisine category, and maximum price tiers ($ to $$$$).

### 🗄️ 4. Knowledge Base & Data Manager
- Real-time database metrics, average rating distributions, and backup status.
- Interactive schema-validated entry form with automated `.bak` backup protection.

---

## 🧪 Test Suite & Quality Assurance

Comprehensive unit and integration test coverage across all architectural components:

```bash
# Run the complete test suite
pytest tests/ -v
```

### Test Coverage Highlights:
- `test_schemas_and_ingestion.py`: Pydantic V2 validations, price normalization, VLM recipe processing, and CRUD backup rotation.
- `test_rag_retriever.py`: Dense embeddings, vector search, and Reciprocal Rank Fusion (RRF) math.
- `test_agents_workflow.py`: Multi-agent state transitions, node execution, and end-to-end graph synthesis.
- `test_mcp_server.py`: FastMCP tools (`get_restaurant_info`, `recommend_by_vibe`, `get_review`) and culinary map resources.

---

## 📂 Repository Structure

```
epicure_ai/
├── src/
│   ├── core/                      # Configuration, schemas, and state definitions
│   │   ├── config.py              # LLM factory (WatsonX / OpenAI / Mock fallback)
│   │   ├── schemas.py             # Pydantic v2 data models
│   │   └── state.py               # LangGraph AgentState TypedDict
│   ├── ingestion/                 # Ingestion & data management
│   │   ├── extractor.py           # Unstructured paragraph LLM extraction
│   │   ├── vision_processor.py    # Multimodal recipe enrichment
│   │   └── data_manager.py        # Resilient JSON database with backup rotation
│   ├── rag/                       # Multimodal vector indexing & retrieval
│   │   ├── embedder.py            # Sentence-Transformers & visual embeddings
│   │   ├── vector_store.py        # Dual-collection vector index
│   │   └── hybrid_retriever.py    # Reciprocal Rank Fusion (RRF) pipeline
│   ├── agents/                    # Multi-agent collaborative system
│   │   ├── agent_definitions.py   # Personas, goals, backstories
│   │   ├── nodes.py               # Sequential & parallel execution nodes
│   │   ├── workflow.py            # LangGraph StateGraph compilation
│   │   └── conversational_bot.py  # Conversational memory assistant
│   ├── mcp/                       # Model Context Protocol layer
│   │   ├── server.py              # FastMCP Server with tools & resources
│   │   ├── client.py              # Async MCP Client over stdio
│   │   └── host_engine.py         # ReAct agent loop binding MCP tools
│   └── __init__.py
├── data/                          # Production datasets & knowledge assets
│   ├── structured_restaurant_data.json
│   ├── augmented_food_recipe.json
│   ├── augmented_user_review.json
│   ├── synthetic_user_reviews.json
│   └── California-Culinary-Map.txt
├── tests/                         # Full Pytest test suite
│   ├── test_schemas_and_ingestion.py
│   ├── test_rag_retriever.py
│   ├── test_agents_workflow.py
│   └── test_mcp_server.py
├── docs/                          # Architecture & technical documentation
│   └── ARCHITECTURE.md
├── app.py                         # Unified Gradio production web application
├── requirements.txt               # Dependencies
├── pyproject.toml                 # Package configuration
├── .env.example                   # Environment configuration template
├── .gitignore                     # Git ignore rules
└── README.md                      # Project documentation
```

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Agentic Frameworks** | LangGraph, LangChain Core, ReAct Loop |
| **Tooling Protocol** | Model Context Protocol (MCP), FastMCP |
| **LLM & Inference** | IBM WatsonX (Granite), OpenAI (GPT-4o), Anthropic (Claude), Fallback Mock Engine |
| **Vector Database & RAG** | ChromaDB, Sentence-Transformers (`all-MiniLM-L6-v2`), Reciprocal Rank Fusion |
| **Data Validation** | Pydantic v2 |
| **Web UI** | Gradio |
| **Testing** | Pytest, Pytest-Asyncio |

---

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
