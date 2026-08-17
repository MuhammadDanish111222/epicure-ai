"""EpicureAI: Autonomous Multi-Agent & Multimodal RAG Restaurant Intelligence Platform.

Unified Gradio Production Application.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional
import gradio as gr

from src.core.config import settings
from src.core.schemas import Restaurant
from src.ingestion.data_manager import RestaurantDataManager
from src.rag.hybrid_retriever import HybridRAGRetriever
from src.rag.vector_store import MultimodalVectorStore
from src.agents.workflow import run_collaborative_workflow
from src.mcp.host_engine import chat_with_mcp_agent
from src.mcp.server import get_restaurant_info, recommend_by_vibe, get_review

# Initialize core services
logger = logging.getLogger("EpicureAI.App")
data_mgr = RestaurantDataManager()
vec_store = MultimodalVectorStore()
retriever = HybridRAGRetriever(vector_store=vec_store)


# -----------------------------------------------------------------------------
# Tab 1: ReAct MCP Agent Handlers
# -----------------------------------------------------------------------------

async def mcp_chat_respond(message: str, history: List[Dict[str, str]]):
    if not message or not message.strip():
        yield history
        return

    hist = list(history or [])
    hist.append({"role": "user", "content": message.strip()})
    hist.append({"role": "assistant", "content": "Thinking and querying MCP tools..."})
    yield hist

    response = await chat_with_mcp_agent(message.strip(), hist[:-2])
    hist[-1] = {"role": "assistant", "content": response}
    yield hist


# -----------------------------------------------------------------------------
# Tab 2: Multi-Agent Collaborative Workflow Handlers
# -----------------------------------------------------------------------------

PRESET_PERSONAS = {
    "Health-Conscious Gourmet": (
        "I need a clean-eating dinner in Los Angeles. Prioritize organic, plant-forward or pescatarian options "
        "with high protein, no heavy dairy, in a breezy, zen atmosphere. Budget: $$ - $$$."
    ),
    "Adventurous Gastronome": (
        "Looking for bold, authentic culinary execution with exciting spices and textures. Loved Sichuan street food "
        "and Oaxacan mole in the past. Must have high energy and unique signatures."
    ),
    "Romantic Luxury Date": (
        "Seeking an upscale, moody, and intimate dinner for an anniversary. Great dry-aged steaks or sushi omakase "
        "with refined wine pairings. Budget: $$$$."
    )
}

def load_preset_persona(persona_name: str) -> str:
    return PRESET_PERSONAS.get(persona_name, "")


def execute_multi_agent_pipeline(user_query: str):
    if not user_query or not user_query.strip():
        return "Please enter a dining query or select a preset persona.", "", "", "", ""

    # Execute the 6-agent LangGraph workflow
    state = run_collaborative_workflow({
        "user_input": user_query.strip(),
        "user_history": [{"query": user_query}],
        "workflow_step": "start"
    })

    # Format outputs
    profile = state.get("user_profile", {}).get("summary", "Profile generated.")
    trends = state.get("trend_analysis", {}).get("analysis", "Trend analysis completed.")
    styles = state.get("style_analysis", {}).get("analysis", "Style analysis completed.")
    nutrition = state.get("nutrition_evaluation", {}).get("analysis", "Dietary analysis completed.")
    final_rec = state.get("final_recommendation", {}).get("summary", "Recommendation synthesized.")

    return profile, trends, styles, nutrition, final_rec


# -----------------------------------------------------------------------------
# Tab 3: Multimodal RAG Search Handlers
# -----------------------------------------------------------------------------

def search_rag_knowledge(query: str, visual_cue: str, location_filter: str, max_price: int):
    filters = {}
    if location_filter and location_filter != "All":
        filters["location"] = location_filter
    if max_price:
        filters["max_price"] = int(max_price)

    results = retriever.retrieve_candidates(
        query=query,
        visual_cue=visual_cue if visual_cue.strip() else None,
        top_k=5,
        filters=filters if filters else None
    )

    if not results:
        return "### No matching restaurants found for given criteria."

    md_output = [f"### 🍽️ Found {len(results)} Curated Matches:\n"]
    for i, r in enumerate(results, 1):
        name = r.get("name") or r.get("restaurant_name")
        loc = r.get("location") or r.get("neighborhood", "California")
        cuisine = r.get("food_style") or r.get("cuisine", "Contemporary")
        rating = r.get("rating", "N/A")
        price_symbols = "$" * int(r.get("price_range") or 2)
        sigs = r.get("signatures") or r.get("signature_dish") or []
        sigs_str = ", ".join(sigs) if isinstance(sigs, list) else str(sigs)
        desc = r.get("environment") or r.get("description", "")
        sim = r.get("similarity") or r.get("rrf_score", 0.95)

        md_output.append(
            f"#### {i}. {name} ⭐ `{rating}/5` ({price_symbols})\n"
            f"- **Neighborhood**: {loc} | **Cuisine**: {cuisine}\n"
            f"- **Match Relevance**: `{sim}`\n"
            f"- **Signature Dishes**: *{sigs_str}*\n"
            f"- **Ambience**: {desc}\n"
            f"---\n"
        )

    return "\n".join(md_output)


# -----------------------------------------------------------------------------
# Tab 4: Knowledge Base & CRUD Handlers
# -----------------------------------------------------------------------------

def refresh_stats():
    stats = data_mgr.get_database_stats()
    return json.dumps(stats, indent=2)


def add_new_restaurant_record(name, location, cuisine, r_type, rating, price, signatures, vibe, environment):
    try:
        sigs_list = [s.strip() for s in signatures.split(",") if s.strip()]
        new_res = Restaurant(
            name=name,
            location=location,
            type=r_type,
            food_style=cuisine,
            rating=float(rating) if rating else None,
            price_range=int(price) if price else 2,
            signatures=sigs_list,
            vibe=vibe,
            environment=environment,
            shortcomings=[]
        )
        success = data_mgr.add_restaurant(new_res)
        if success:
            return f"✅ Successfully added '{name}' to the database with automated backup!"
        else:
            return f"⚠️ Restaurant '{name}' already exists in the database."
    except Exception as e:
        return f"❌ Validation Error: {e}"


# -----------------------------------------------------------------------------
# Gradio UI Construction
# -----------------------------------------------------------------------------

CUSTOM_CSS = """
.main-header { text-align: center; margin-bottom: 20px; }
.card-box { padding: 15px; border-radius: 8px; background: rgba(0,0,0,0.03); margin-bottom: 15px; }
.stat-badge { font-weight: bold; color: #10a37f; }
"""

with gr.Blocks(title="EpicureAI - Restaurant Intelligence Platform", theme=gr.themes.Soft(), css=CUSTOM_CSS) as demo:
    gr.Markdown(
        """
        # 🌟 EpicureAI
        ### Autonomous Multi-Agent & Multimodal RAG Restaurant Intelligence Platform
        *Powered by Model Context Protocol (MCP), LangGraph, Hybrid Vector RAG, and Computer Vision Encoders.*
        """
    )

    with gr.Tabs():
        # =====================================================================
        # Tab 1: AI Concierge (MCP ReAct Agent)
        # =====================================================================
        with gr.TabItem("💬 AI Concierge (MCP Agent)"):
            gr.Markdown(
                """
                **Interactive ReAct Agent powered by FastMCP Protocol**.
                Discovers tools at runtime (`get_restaurant_info`, `recommend_by_vibe`, `get_review`) and dynamically executes autonomous reasoning loops.
                """
            )
            chatbot = gr.Chatbot(height=450, type="messages", label="Concierge Dialogue")
            chat_input = gr.Textbox(placeholder="Ask anything (e.g. 'Find me a moody steakhouse in DTLA' or 'Review for Sakura Garden')...", label="Your Query")

            with gr.Row():
                send_btn = gr.Button("Ask Concierge", variant="primary")
                clear_btn = gr.Button("Clear Chat")

            gr.Markdown("#### ⚡ Quick-Start Inquiries")
            with gr.Row():
                q1 = gr.Button("Find moody restaurants in DTLA", size="sm")
                q2 = gr.Button("Tell me about Iron & Embers", size="sm")
                q3 = gr.Button("Zen sushi dining in Little Tokyo", size="sm")
                q4 = gr.Button("Read verified review for Mar de Cortez", size="sm")

            chat_input.submit(mcp_chat_respond, inputs=[chat_input, chatbot], outputs=chatbot)
            chat_input.submit(lambda: "", inputs=None, outputs=chat_input)
            send_btn.click(mcp_chat_respond, inputs=[chat_input, chatbot], outputs=chatbot)
            send_btn.click(lambda: "", inputs=None, outputs=chat_input)

            q1.click(lambda: "Find moody restaurants in DTLA", outputs=chat_input)
            q2.click(lambda: "Tell me about Iron & Embers", outputs=chat_input)
            q3.click(lambda: "What is a zen sushi dining experience in Little Tokyo?", outputs=chat_input)
            q4.click(lambda: "Get review for Mar de Cortez", outputs=chat_input)
            clear_btn.click(lambda: [], inputs=None, outputs=chatbot)

        # =====================================================================
        # Tab 2: Multi-Agent Collaborative Deliberation Graph
        # =====================================================================
        with gr.TabItem("🤖 Multi-Agent Deliberation Graph"):
            gr.Markdown(
                """
                **6-Agent Stateful LangGraph Workflow**
                Simulates 6 specialized domain agents collaborating sequentially and concurrently:
                `User Profile Generator` ➡️ `Multimodal RAG Retriever` ➡️ `[Trend Analyst || Style Expert || Nutritionist]` ➡️ `Master Concierge`.
                """
            )
            with gr.Row():
                persona_dropdown = gr.Dropdown(
                    choices=list(PRESET_PERSONAS.keys()),
                    label="Load Preset Persona (Optional)",
                    value="Health-Conscious Gourmet"
                )
                load_btn = gr.Button("Load Persona Prompt", size="sm")

            query_agent_box = gr.Textbox(
                value=PRESET_PERSONAS["Health-Conscious Gourmet"],
                lines=3,
                label="User Request & Context for Agent Team"
            )
            run_agents_btn = gr.Button("🚀 Run Multi-Agent Deliberation", variant="primary")

            load_btn.click(load_preset_persona, inputs=persona_dropdown, outputs=query_agent_box)

            gr.Markdown("### 📋 Multi-Agent Execution & Domain Insights")
            with gr.Row():
                with gr.Column():
                    user_prof_out = gr.Textbox(label="1️⃣ User Profile Generator Output", lines=4)
                    trend_out = gr.Textbox(label="3️⃣ Food Trend Analyst Output (Parallel)", lines=4)
                with gr.Column():
                    style_out = gr.Textbox(label="4️⃣ Food Style Expert Output (Parallel)", lines=4)
                    nutrition_out = gr.Textbox(label="5️⃣ Nutrition & Dietary Expert Output (Parallel)", lines=4)

            gr.Markdown("### 🏆 Master Concierge Executive Recommendation")
            final_rec_out = gr.Markdown(label="Final Recommendation")

            run_agents_btn.click(
                execute_multi_agent_pipeline,
                inputs=query_agent_box,
                outputs=[user_prof_out, trend_out, style_out, nutrition_out, final_rec_out]
            )

        # =====================================================================
        # Tab 3: Multimodal Hybrid RAG Explorer
        # =====================================================================
        with gr.TabItem("🔍 Multimodal Hybrid RAG Search"):
            gr.Markdown(
                """
                **Cross-Modal Late Fusion & Reciprocal Rank Fusion (RRF)**
                Query across textual semantics, cuisine metadata, and visual plating aesthetics simultaneously.
                """
            )
            with gr.Row():
                with gr.Column(scale=2):
                    rag_query = gr.Textbox(placeholder="e.g. Lavender roasted chicken or wood-fired pizza...", label="Text Semantic Query", value="lavender roasted chicken")
                    rag_visual = gr.Textbox(placeholder="e.g. Rustic wooden presentation with herbs and flowers...", label="Visual / Aesthetic Cue (Optional)", value="rustic wooden table with lavender and pastries")
                with gr.Column(scale=1):
                    location_dropdown = gr.Dropdown(choices=["All", "Silver Lake", "Santa Monica", "DTLA", "Little Tokyo", "Beverly Hills", "Pasadena"], value="All", label="Neighborhood Filter")
                    price_slider = gr.Slider(minimum=1, maximum=4, step=1, value=4, label="Max Price Tier ($ - $$$$)")

            rag_search_btn = gr.Button("Search Knowledge Base", variant="primary")
            rag_output = gr.Markdown()

            rag_search_btn.click(
                search_rag_knowledge,
                inputs=[rag_query, rag_visual, location_dropdown, price_slider],
                outputs=rag_output
            )

        # =====================================================================
        # Tab 4: Knowledge Base & CRUD Data Manager
        # =====================================================================
        with gr.TabItem("🗄️ Knowledge Base & Data Manager"):
            gr.Markdown("**Enterprise Data Management Layer with Automated Backup Rotation & Schema Validation**")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 📊 Real-time Knowledge Base Analytics")
                    stats_display = gr.Code(language="json", value=refresh_stats())
                    refresh_btn = gr.Button("🔄 Refresh Database Stats", size="sm")
                    refresh_btn.click(refresh_stats, outputs=stats_display)

                with gr.Column():
                    gr.Markdown("#### ➕ Add New Restaurant Record")
                    with gr.Row():
                        in_name = gr.Textbox(label="Restaurant Name", placeholder="e.g. Sol de Oaxaca")
                        in_loc = gr.Textbox(label="Neighborhood", placeholder="e.g. Silver Lake")
                    with gr.Row():
                        in_cuisine = gr.Textbox(label="Cuisine / Food Style", placeholder="e.g. Modern Oaxacan")
                        in_type = gr.Textbox(label="Type", placeholder="e.g. Casual Bistro")
                    with gr.Row():
                        in_rating = gr.Number(label="Rating (0.0-5.0)", value=4.5)
                        in_price = gr.Number(label="Price Range (1-4)", value=2)
                    in_sigs = gr.Textbox(label="Signature Dishes (comma-separated)", placeholder="e.g. Tlayudas, Mole Negro")
                    in_vibe = gr.Textbox(label="Atmosphere / Vibe", placeholder="e.g. Vibrant, candlelit, artisanal")
                    in_env = gr.Textbox(label="Environment Description", lines=2)

                    add_btn = gr.Button("Add Restaurant", variant="primary")
                    add_result = gr.Markdown()

                    add_btn.click(
                        add_new_restaurant_record,
                        inputs=[in_name, in_loc, in_cuisine, in_type, in_rating, in_price, in_sigs, in_vibe, in_env],
                        outputs=add_result
                    )

    gr.Markdown(
        """
        ---
        **EpicureAI Portfolio Project** · Developed with IBM WatsonX, LangGraph, FastMCP, ChromaDB, and Gradio.
        """
    )


if __name__ == "__main__":
    demo.launch(share=False)
