"""
Robotic Chef Platform - Multi-Agent AI System
===============================================
Session 5: The Challenge - Agent-to-Agent (A2A) Integration

This Streamlit app integrates two AI agents:
- Agent 1: Food Analysis Agent (analyses dishes using Recipe MCP Server)
- Agent 2: Robotics Agent (designs robots using Robotics MCP Server)

All LLM calls go through llm_client (local LLM service via requests).

Run with:
    streamlit run app.py
"""

import streamlit as st
import asyncio
import os
import json
import re
from dotenv import load_dotenv

from agents import run_robotic_chef_pipeline
import llm_client

load_dotenv()


def _extract_json_block(text: str) -> dict:
    if not text:
        return {}
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass

    # Fallback: accept first bare JSON object that looks like a summary payload.
    for candidate in re.findall(r"\{[\s\S]*?\}", text):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and (
                "within_budget" in parsed
                or "meets_protein_target" in parsed
                or "meets_kcal_target" in parsed
            ):
                return parsed
        except Exception:
            continue
    return {}


def _flatten_exception_messages(exc: BaseException) -> list[str]:
    msgs = []
    stack = [exc]
    while stack:
        current = stack.pop()
        if current is None:
            continue
        msgs.append(f"{type(current).__name__}: {current}")
        nested = getattr(current, "exceptions", None)
        if nested:
            for item in nested:
                stack.append(item)
    return msgs

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Robotic Chef Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("How It Works")
    st.markdown(
        """
        This platform demonstrates **Agent-to-Agent (A2A)** communication
        between two specialised AI agents:

        **1. Food Analysis Agent**
        - Connects to the Recipe MCP Server
        - Analyses the dish: ingredients, techniques, equipment, safety
        - Produces a structured task specification

        **2. Robotics Designer Agent**
        - Receives the task specification from Agent 1
        - Connects to the Robotics MCP Server
        - Searches component databases
        - Designs a complete robotic cooking platform

        The output of Agent 1 flows directly into Agent 2 -- this is
        the A2A pattern in action.
        """
    )

    st.divider()
    st.header("Example Dishes to Try")
    st.markdown(
        """
        - Pasta Carbonara
        - Cheese Souffle
        - Sushi Rolls
        - Pizza Margherita
        - Beef Stir-Fry
        - Chocolate Cake
        - Fish and Chips
        - Pad Thai
        - French Omelette
        - Artisan Bread
        """
    )

    st.divider()
    st.caption(
        "AI Workshop - Session 5: The Challenge\n\n"
        "University of Hertfordshire"
    )

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title("Robotic Chef Platform")
st.markdown("### Agent-to-Agent Multi-Agent System")
st.markdown(
    """
    Enter a dish name below and the system will:
    1. **Analyse** the dish using the Food Analysis Agent (Recipe MCP Server)
    2. **Design** a custom robotic platform using the Robotics Agent (Robotics MCP Server)
    3. Apply your **budget and nutrition targets** as practical constraints
    4. Optionally run dedicated **Budget** and **Nutrition** MCP agent stages

    The Food Analysis Agent's output is automatically passed to the Robotics Agent
    as a structured task specification -- demonstrating A2A communication.
    """
)

# ---------------------------------------------------------------------------
# Check for LLM service connectivity
# ---------------------------------------------------------------------------

llm_url = os.getenv("LLM_SERVICE_URL", "http://localhost:8000")
llm_token = os.getenv("LLM_API_TOKEN", "")

if not llm_token or llm_token == "your-token-here":
    st.warning(
        "**LLM API token not configured.** "
        "Please create a `.env` file in the session5 directory with:\n\n"
        "```\nLLM_SERVICE_URL=http://localhost:8000\nLLM_API_TOKEN=your-token\n```\n\n"
        "Or copy `.env.example` to `.env` and fill in your token."
    )

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

col1, col2 = st.columns([3, 1])

with col1:
    dish_name = st.text_input(
        "Dish or challenge prompt",
        placeholder="e.g. pasta carbonara OR 'I have £12 for two people. We need a high-protein meal.'",
        label_visibility="collapsed",
    )

with col2:
    run_button = st.button(
        "Design Robot Chef",
        type="primary",
        use_container_width=True,
    )

constraint_col1, constraint_col2, constraint_col3 = st.columns(3)
with constraint_col1:
    budget_gbp = st.number_input(
        "Budget (GBP)",
        min_value=1.0,
        max_value=200.0,
        value=15.0,
        step=1.0,
    )
with constraint_col2:
    servings = st.number_input(
        "Servings",
        min_value=1,
        max_value=12,
        value=2,
        step=1,
    )
with constraint_col3:
    protein_target = st.number_input(
        "Min protein per serving (g)",
        min_value=0,
        max_value=100,
        value=25,
        step=1,
    )

kcal_target = st.slider(
    "Max kcal per serving",
    min_value=0,
    max_value=1200,
    value=700,
    step=10,
)

stage_col1, stage_col2 = st.columns(2)
with stage_col1:
    run_budget_stage = st.checkbox("Run Budget MCP stage", value=True)
with stage_col2:
    run_nutrition_stage = st.checkbox("Run Nutrition MCP stage", value=True)

# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------

if run_button and dish_name:
    # Container for status updates
    status_container = st.status(
        f"Designing a robot chef for: **{dish_name}**", expanded=True
    )
    status_lines = []

    def status_callback(msg: str):
        """Callback to update the Streamlit status display."""
        status_lines.append(msg)
        # Avoid live Streamlit writes from deep async callbacks.
        # Streamlit reruns can interrupt UI writes and raise StopException.

    # Run the async pipeline
    try:
        # Handle asyncio event loop for Streamlit compatibility
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # If already in an async context (e.g. some Streamlit setups),
            # create a new loop in a thread
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as pool:
                result = pool.submit(
                    asyncio.run,
                    run_robotic_chef_pipeline(
                        dish_name=dish_name,
                        budget_gbp=budget_gbp,
                        servings=int(servings),
                        nutrition_targets={
                            "protein_g_min": int(protein_target),
                            "kcal_max": int(kcal_target),
                        },
                        run_budget_stage=run_budget_stage,
                        run_nutrition_stage=run_nutrition_stage,
                        status_callback=status_callback,
                    ),
                ).result()
        else:
            result = asyncio.run(
                run_robotic_chef_pipeline(
                    dish_name=dish_name,
                    budget_gbp=budget_gbp,
                    servings=int(servings),
                    nutrition_targets={
                        "protein_g_min": int(protein_target),
                        "kcal_max": int(kcal_target),
                    },
                    run_budget_stage=run_budget_stage,
                    run_nutrition_stage=run_nutrition_stage,
                    status_callback=status_callback,
                )
            )

        status_container.update(label="Pipeline complete!", state="complete", expanded=False)
        if status_lines:
            with st.expander("Pipeline execution log", expanded=False):
                st.text("\n".join(status_lines))

        # Display results
        st.divider()

        # Constraints summary
        st.subheader("Applied Constraints")
        constraints = result.get("constraints", {})
        selected_dishes = constraints.get("selected_dishes", {})
        if constraints.get("meal_mode") == "mixed":
            selection_line = (
                f"- Selected dishes: **vegetarian = {selected_dishes.get('vegetarian', 'n/a')}** "
                f"({constraints.get('vegetarian_servings', 1)} serving), "
                f"**non-vegetarian = {selected_dishes.get('non_vegetarian', 'n/a')}** "
                f"({constraints.get('non_vegetarian_servings', 1)} serving)"
            )
        else:
            selection_line = f"- Selected dish: **{constraints.get('selected_dish', 'n/a')}**"
        st.markdown(
            f"{selection_line}\n"
            f"- Budget: **GBP {constraints.get('budget_gbp', budget_gbp)}**\n"
            f"- Servings: **{constraints.get('servings', servings)}**\n"
            f"- Nutrition target: **protein >= {constraints.get('nutrition_targets', {}).get('protein_g_min', protein_target)} g**, "
            f"**kcal <= {constraints.get('nutrition_targets', {}).get('kcal_max', kcal_target)} per serving**"
        )

        budget_struct = _extract_json_block(result.get("budget_analysis", ""))
        nutrition_struct = _extract_json_block(result.get("nutrition_analysis", ""))
        within_budget = budget_struct.get("within_budget")
        meets_protein = nutrition_struct.get("meets_protein_target")
        meets_kcal = nutrition_struct.get("meets_kcal_target")

        if within_budget is None:
            within_budget = False if constraints.get("run_budget_stage") else True
        if meets_protein is None:
            meets_protein = False if constraints.get("run_nutrition_stage") else True
        if meets_kcal is None:
            meets_kcal = False if constraints.get("run_nutrition_stage") else True

        overall_feasible = bool(within_budget and meets_protein and meets_kcal)

        st.subheader("Recommended Meal Plan")
        status_text = "Feasible ✅" if overall_feasible else "Needs adjustments ⚠️"
        st.markdown(f"**Overall Status:** {status_text}")
        st.markdown(
            f"- Budget check: **{'pass' if within_budget else 'review'}**\n"
            f"- Protein target: **{'pass' if meets_protein else 'review'}**\n"
            f"- Kcal target: **{'pass' if meets_kcal else 'review'}**"
        )
        top_budget_action = budget_struct.get("top_action")
        top_nutrition_action = nutrition_struct.get("top_action")
        if top_budget_action or top_nutrition_action:
            st.markdown(
                f"- Top budget action: **{top_budget_action or 'n/a'}**\n"
                f"- Top nutrition action: **{top_nutrition_action or 'n/a'}**"
            )

        # Agent 1 output
        with st.expander("Agent 1: Food Analysis", expanded=False):
            st.markdown(result["food_analysis"])

        # Agent 2 output
        with st.expander("Agent 2: Robot Design", expanded=True):
            st.markdown(result["robot_design"])

        if constraints.get("run_budget_stage"):
            with st.expander("Agent 3: Budget Optimisation", expanded=False):
                st.markdown(result.get("budget_analysis", "No budget analysis output."))

        if constraints.get("run_nutrition_stage"):
            with st.expander("Agent 4: Nutrition Planner", expanded=False):
                st.markdown(result.get("nutrition_analysis", "No nutrition analysis output."))

    except Exception as e:
        status_container.update(label="Pipeline failed", state="error")
        flattened = _flatten_exception_messages(e)
        err_text = " | ".join(flattened)
        if "429" in err_text or "Too Many Requests" in err_text:
            st.error(
                "LLM provider rate limit hit (429). "
                "Please wait a minute and run again, or reduce enabled stages."
            )
            st.info(
                "Tip: temporarily uncheck 'Run Budget MCP stage' and "
                "'Run Nutrition MCP stage' to reduce total LLM calls."
            )
        else:
            st.error("Pipeline failed. Root cause summary:")
            st.code("\n".join(flattened[:8]))

elif run_button and not dish_name:
    st.warning("Please enter a dish name to get started.")
