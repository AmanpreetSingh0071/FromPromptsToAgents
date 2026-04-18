"""
Multi-Agent System: Recipe Agent + Robotics Agent with A2A Communication.
=========================================================================
Session 5: The Challenge - Robotic Chef Platform

This module implements the Agent-to-Agent (A2A) pipeline:
1. Food Analysis Agent receives a dish name
2. It calls the Recipe MCP Server to analyse the dish
3. It creates a structured task specification for the Robotics Agent
4. The Robotics Agent uses the Robotics MCP Server to design a robot
5. The final robot specification is returned

The two agents communicate via a structured task specification - the output
of Agent 1 becomes the input to Agent 2. This is the core A2A pattern.

All LLM calls go through llm_client (local LLM service via requests).
"""

import asyncio
import json
import os
import sys
import re
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import llm_client

# Directory containing the MCP server scripts
SERVER_DIR = Path(__file__).parent

_DISH_CATALOG = {
    "pasta carbonara": {
        "cost_gbp_for_2": 5.2,
        "protein_g": 29,
        "kcal": 680,
        "vegetarian": False,
    },
    "souffle": {
        "cost_gbp_for_2": 6.4,
        "protein_g": 21,
        "kcal": 355,
        "vegetarian": True,
    },
    "sushi rolls": {
        "cost_gbp_for_2": 9.25,
        "protein_g": 24,
        "kcal": 420,
        "vegetarian": False,
    },
    "pizza margherita": {
        "cost_gbp_for_2": 4.45,
        "protein_g": 20,
        "kcal": 510,
        "vegetarian": True,
    },
    "beef stir-fry": {
        "cost_gbp_for_2": 7.15,
        "protein_g": 33,
        "kcal": 470,
        "vegetarian": False,
    },
    "chocolate cake": {
        "cost_gbp_for_2": 1.53,
        "protein_g": 6,
        "kcal": 420,
        "vegetarian": True,
    },
    "fish and chips": {
        "cost_gbp_for_2": 7.8,
        "protein_g": 36,
        "kcal": 780,
        "vegetarian": False,
    },
    "pad thai": {
        "cost_gbp_for_2": 6.7,
        "protein_g": 24,
        "kcal": 560,
        "vegetarian": False,
    },
    "french omelette": {
        "cost_gbp_for_2": 4.2,
        "protein_g": 19,
        "kcal": 290,
        "vegetarian": True,
    },
    "bread": {
        "cost_gbp_for_2": 5.4,
        "protein_g": 6,
        "kcal": 180,
        "vegetarian": True,
    },
}


def _extract_budget_gbp(text: str) -> float | None:
    m = re.search(r"(?:£|gbp\s*)(\d+(?:\.\d+)?)", text.lower())
    if m:
        return float(m.group(1))
    m2 = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:pound|pounds)\b", text.lower())
    if m2:
        return float(m2.group(1))
    return None


def _extract_servings(text: str) -> int | None:
    m = re.search(r"\b(\d+)\s*(?:people|person|servings?)\b", text.lower())
    if m:
        return int(m.group(1))
    if "two people" in text.lower():
        return 2
    return None


def _extract_vegetarian_count(text: str) -> int:
    lowered = (text or "").lower()
    if "vegetarian" not in lowered and "vegan" not in lowered:
        return 0
    number_words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "all": -1,
    }
    for word, value in number_words.items():
        if re.search(rf"\b{word}\b.*\b(vegetarian|vegans?)\b", lowered):
            return value
    m = re.search(r"\b(\d+)\s*(?:person|people|servings?)?.*\b(vegetarian|vegans?)\b", lowered)
    if m:
        return int(m.group(1))
    return 1


def _rank_dishes(
    dishes: list[tuple[str, dict]],
    budget_for_two: float,
    high_protein: bool,
    target_protein: int,
    target_kcal: int,
) -> str:
    ranked = []
    for dish, data in dishes:
        score = 0
        est_cost_for_two = data["cost_gbp_for_2"]
        if est_cost_for_two <= budget_for_two:
            score += 4
        else:
            score -= 2
        if high_protein and data["protein_g"] >= 25:
            score += 4
        if target_protein and data["protein_g"] >= target_protein:
            score += 3
        if target_kcal and data["kcal"] <= target_kcal:
            score += 2
        if dish in {"pasta carbonara", "beef stir-fry", "pizza margherita", "souffle"}:
            score += 1
        ranked.append((score, data["protein_g"], -est_cost_for_two, dish))
    ranked.sort(reverse=True)
    return ranked[0][3] if ranked else "pasta carbonara"


def _select_meal_plan_from_request(
    user_request: str,
    budget_gbp: float | None,
    servings: int | None,
    nutrition_targets: dict | None,
) -> dict:
    text = (user_request or "").lower().strip()
    for dish in _DISH_CATALOG:
        if dish in text:
            return {
                "mode": "single",
                "selected_dish": dish,
                "selected_dishes": {"all": dish},
            }

    high_protein = "high protein" in text or "high-protein" in text
    target_protein = (nutrition_targets or {}).get("protein_g_min", 0) or 0
    target_kcal = (nutrition_targets or {}).get("kcal_max", 0) or 0
    n_serv = max(1, servings or 2)
    budget_for_two = budget_gbp if budget_gbp else 999
    vegetarian_count = _extract_vegetarian_count(text)
    if vegetarian_count == -1:
        vegetarian_count = n_serv

    veg_dishes = [(k, v) for k, v in _DISH_CATALOG.items() if v["vegetarian"]]
    non_veg_dishes = [(k, v) for k, v in _DISH_CATALOG.items() if not v["vegetarian"]]

    # All vegetarian servings requested -> one veg dish for all.
    if vegetarian_count >= n_serv and n_serv >= 1:
        veg_choice = _rank_dishes(
            veg_dishes, budget_for_two, high_protein, target_protein, target_kcal
        )
        return {
            "mode": "all_vegetarian",
            "selected_dish": veg_choice,
            "selected_dishes": {"vegetarian": veg_choice},
            "vegetarian_servings": n_serv,
            "non_vegetarian_servings": 0,
        }

    # Mixed group -> choose one veg + one non-veg dish.
    if 0 < vegetarian_count < n_serv:
        veg_choice = _rank_dishes(
            veg_dishes, budget_for_two, high_protein, target_protein, target_kcal
        )
        non_veg_choice = _rank_dishes(
            non_veg_dishes, budget_for_two, high_protein, target_protein, target_kcal
        )
        return {
            "mode": "mixed",
            "selected_dish": f"{veg_choice} + {non_veg_choice}",
            "selected_dishes": {
                "vegetarian": veg_choice,
                "non_vegetarian": non_veg_choice,
            },
            "vegetarian_servings": vegetarian_count,
            "non_vegetarian_servings": max(0, n_serv - vegetarian_count),
        }

    # Default single-dish selection (no vegetarian split).
    all_choice = _rank_dishes(
        list(_DISH_CATALOG.items()),
        budget_for_two,
        high_protein,
        target_protein,
        target_kcal,
    )
    return {
        "mode": "single",
        "selected_dish": all_choice,
        "selected_dishes": {"all": all_choice},
        "vegetarian_servings": 0,
        "non_vegetarian_servings": n_serv,
    }


# ---------------------------------------------------------------------------
# Core: Run an agent loop with an MCP server
# ---------------------------------------------------------------------------

async def run_agent_with_mcp(
    server_script: str,
    system_prompt: str,
    user_message: str,
    status_callback=None,
) -> str:
    """
    Generic function to run an LLM agent loop connected to an MCP server.

    The agent will:
    1. Connect to the specified MCP server via stdio
    2. Discover available tools and convert them to a simple format
    3. Send the user message to the LLM with the tool definitions
    4. Execute any tool calls the LLM requests via the MCP session
    5. Feed tool results back to the LLM
    6. Repeat until the LLM produces a final text response (max 10 iterations)

    Args:
        server_script: Absolute or relative path to the MCP server Python file.
        system_prompt: The system prompt defining the agent's role and behaviour.
        user_message: The user's input message to the agent.
        status_callback: Optional callable(str) for real-time status updates.
                         Used by the Streamlit UI to show progress.

    Returns:
        The agent's final text response.
    """

    def _status(msg: str):
        if status_callback:
            try:
                status_callback(msg)
            except BaseException:
                # Streamlit reruns can interrupt UI writes (StopException).
                # Status updates are best-effort and must never crash the pipeline.
                pass

    _status(f"Starting MCP server: {Path(server_script).name}")

    # Resolve the server script path
    server_path = str(Path(server_script).resolve())

    # Set up MCP server connection via stdio
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_path],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # Initialise the MCP session
            await session.initialize()
            _status("MCP session initialised")

            # Discover tools and convert to simple format for llm_client
            tools_result = await session.list_tools()
            tools = [
                {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema
                    if t.inputSchema
                    else {"type": "object", "properties": {}},
                }
                for t in tools_result.tools
            ]
            _status(
                f"Discovered {len(tools)} tools: "
                f"{', '.join(t['name'] for t in tools)}"
            )

            # Build initial conversation
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ]

            # Agent loop (max 10 iterations to prevent runaway)
            last_content = ""
            for iteration in range(10):
                _status(f"LLM call (iteration {iteration + 1})")

                response = None
                for attempt in range(4):
                    try:
                        response = llm_client.chat(messages, tools=tools)
                        break
                    except Exception as e:
                        err_text = str(e)
                        transient = any(
                            token in err_text
                            for token in [
                                "429",
                                "Too Many Requests",
                                "503",
                                "Service Unavailable",
                                "timeout",
                                "ConnectionError",
                                "Read timed out",
                            ]
                        )
                        if transient and attempt < 3:
                            wait_s = 2 ** attempt
                            _status(
                                f"Transient LLM error, retrying in {wait_s}s "
                                f"(attempt {attempt + 2}/4)"
                            )
                            await asyncio.sleep(wait_s)
                            continue
                        raise RuntimeError(
                            f"LLM request failed in {Path(server_script).name}: {err_text}"
                        ) from e

                # If the LLM made tool calls, execute them
                if response["tool_calls"]:
                    # Append the assistant message (with tool calls) to conversation
                    messages.append(
                        {"role": "assistant", "content": response["raw"]}
                    )

                    for tc in response["tool_calls"]:
                        fn_name = tc["name"]
                        fn_args = tc["arguments"]

                        _status(f"Calling tool: {fn_name}")

                        # Execute the tool via MCP
                        try:
                            result = await session.call_tool(fn_name, fn_args)
                            # Extract text content from the MCP result
                            tool_output = ""
                            if result.content:
                                for content_block in result.content:
                                    if hasattr(content_block, "text"):
                                        tool_output += content_block.text
                            _status(
                                f"Tool {fn_name} returned {len(tool_output)} chars"
                            )
                        except Exception as e:
                            tool_output = json.dumps({"error": str(e)})
                            _status(f"Tool {fn_name} error: {e}")

                        # Add tool result to conversation
                        messages.append(
                            {
                                "role": "tool",
                                "name": fn_name,
                                "content": tool_output,
                            }
                        )
                else:
                    # No tool calls -- the agent produced a final text response
                    _status("Agent produced final response")
                    return response["content"] or ""

                last_content = response.get("content") or ""

            # If we exhausted iterations, return whatever we have
            _status("Max iterations reached")
            return (
                last_content
                or "Agent did not produce a final response within the iteration limit."
            )


# ---------------------------------------------------------------------------
# Agent 1: Food Analysis Agent
# ---------------------------------------------------------------------------

FOOD_ANALYSIS_SYSTEM_PROMPT = """\
You are the Food Analysis Agent, an expert culinary analyst. Your role is to \
thoroughly analyse a dish and produce a detailed, structured task specification \
that a Robotics Design Agent can use to design an automated cooking robot.

When given a dish name, use the available tools to:
1. Analyse the dish fully (ingredients, steps, techniques)
2. Get the detailed cooking techniques
3. Get equipment specifications for key equipment
4. Get safety requirements

Then synthesise all this information into a comprehensive TASK SPECIFICATION \
with the following clearly labelled sections:

## Dish Overview
- Name, cuisine, difficulty, servings, total time
- Include estimated cost and nutrition per serving when available

## Physical Tasks Required
For each step, describe the physical action needed:
- Cutting/chopping (specify precision, force, dimensions)
- Stirring/mixing (specify speed, duration, force)
- Pouring/dispensing (specify volume, precision, temperature)
- Heating/temperature control (specify temperatures, durations, precision)
- Timing coordination (specify concurrent operations)

## Cooking Techniques with Precision Requirements
List each technique with:
- Temperature requirements (exact values in C)
- Duration requirements
- Precision level (critical/high/medium)
- Failure modes if done incorrectly

## Equipment to Operate
For each piece of equipment:
- What it is and how it must be operated
- Temperature ranges
- Physical interaction needed (knobs, handles, placement)

## Safety Requirements
- Temperature hazards and maximum temperatures
- Splash/splatter risks
- Timing-critical steps
- Food safety considerations

## Robotics Task Specification
A summary designed specifically for a Robotics Design Agent, listing:
- All manipulation tasks (with required degrees of freedom and force ranges)
- All sensing requirements (temperature, vision, force feedback)
- Workspace requirements (dimensions, stations)
- Speed and timing constraints
- Safety constraints for the robot

## Budget and Nutrition Feasibility
- Estimate whether dish can meet the target budget and serving count
- Comment on protein and kcal targets (if user constraints are provided)
- Suggest practical trade-offs if constraints are tight

Be thorough and specific - the Robotics Agent depends entirely on your analysis \
to design an appropriate robot. Include exact temperatures, durations, and force \
estimates wherever possible.
"""


async def run_food_analysis_agent(dish_name: str, status_callback=None) -> str:
    """
    Run Agent 1: Food Analysis Agent.

    Connects to the Recipe MCP Server and thoroughly analyses the specified dish,
    producing a structured task specification for the Robotics Agent.

    Args:
        dish_name: Name of the dish to analyse (e.g. 'pasta carbonara').
        status_callback: Optional callable(str) for real-time status updates.

    Returns:
        A detailed task specification string.
    """
    server_script = str(SERVER_DIR / "recipe_mcp_server.py")
    user_message = (
        f"Please analyse the dish '{dish_name}' in complete detail. "
        f"Use all available tools to gather comprehensive information, then produce "
        f"a full task specification for the Robotics Design Agent."
    )

    return await run_agent_with_mcp(
        server_script=server_script,
        system_prompt=FOOD_ANALYSIS_SYSTEM_PROMPT,
        user_message=user_message,
        status_callback=status_callback,
    )


def _build_constraint_context(
    budget_gbp: float | None,
    servings: int | None,
    nutrition_targets: dict | None,
) -> str:
    if not budget_gbp and not servings and not nutrition_targets:
        return ""
    lines = ["\n\n--- USER CONSTRAINTS ---"]
    if budget_gbp:
        lines.append(f"- Total budget (GBP): {budget_gbp}")
    if servings:
        lines.append(f"- Serving size: {servings}")
    if nutrition_targets:
        if nutrition_targets.get("protein_g_min") is not None:
            lines.append(f"- Minimum protein per serving (g): {nutrition_targets['protein_g_min']}")
        if nutrition_targets.get("kcal_max") is not None:
            lines.append(f"- Maximum kcal per serving: {nutrition_targets['kcal_max']}")
    lines.append("--- END CONSTRAINTS ---")
    return "\n".join(lines)


async def run_food_analysis_agent_with_constraints(
    dish_name: str,
    budget_gbp: float | None = None,
    servings: int | None = None,
    nutrition_targets: dict | None = None,
    status_callback=None,
) -> str:
    server_script = str(SERVER_DIR / "recipe_mcp_server.py")
    constraint_block = _build_constraint_context(
        budget_gbp=budget_gbp,
        servings=servings,
        nutrition_targets=nutrition_targets,
    )
    user_message = (
        f"Please analyse the dish '{dish_name}' in complete detail. "
        f"Use all available tools to gather comprehensive information, then produce "
        f"a full task specification for the Robotics Design Agent.\n"
        f"If constraints are provided, include budget/nutrition feasibility and trade-offs."
        f"{constraint_block}"
    )

    return await run_agent_with_mcp(
        server_script=server_script,
        system_prompt=FOOD_ANALYSIS_SYSTEM_PROMPT,
        user_message=user_message,
        status_callback=status_callback,
    )


# ---------------------------------------------------------------------------
# Agent 2: Robotics Designer Agent
# ---------------------------------------------------------------------------

ROBOTICS_DESIGN_SYSTEM_PROMPT = """\
You are the Robotics Design Agent, an expert in designing robotic systems for \
food preparation and cooking tasks. You receive a detailed task specification \
from the Food Analysis Agent and must design a complete robotic cooking platform.

Use the available tools to:
1. Search for suitable robot arms/platforms based on the task requirements
2. Find appropriate sensors for the required sensing capabilities
3. Find actuators and end-effectors for the required manipulation tasks
4. Get detailed specifications for each selected component
5. Use the recommendation tool for an initial platform suggestion

Then design a complete robotic system with these clearly labelled sections:

## Robot Design Overview
- Robot type and form factor rationale
- Single-arm vs dual-arm justification
- Stationary vs mobile justification

## Selected Components
For each component, provide:
- Component ID and name
- Key specifications
- Why it was chosen for this specific dish

## Sensor Suite
For each sensor:
- Sensor ID and name
- What it monitors and why
- Mounting location recommendation

## Actuators and End-Effectors
For each actuator:
- Actuator ID and name
- What task it performs
- Key specifications relevant to the cooking task

## Motion and Control Requirements
- Degrees of freedom needed and why
- Speed requirements for time-critical operations
- Force control requirements
- Coordination between multiple operations

## Safety and Compliance
- How the robot handles high-temperature operations safely
- Human-robot interaction safety measures
- Food safety compliance
- Emergency stop scenarios

## Platform Summary Table
A clear summary table with all selected components, their IDs, and roles.

## Estimated Capabilities
- Which steps the robot can perform fully autonomously
- Which steps may need human oversight
- Overall autonomy percentage estimate

Be specific and reference actual component IDs from the database. Justify every \
selection based on the task specification you received.
"""


async def run_robotics_agent(task_specification: str, status_callback=None) -> str:
    """
    Run Agent 2: Robotics Designer Agent.

    Connects to the Robotics MCP Server and designs a complete robotic platform
    based on the task specification from the Food Analysis Agent.

    Args:
        task_specification: The detailed task specification from Agent 1.
        status_callback: Optional callable(str) for real-time status updates.

    Returns:
        A detailed robot design specification string.
    """
    server_script = str(SERVER_DIR / "robotics_mcp_server.py")
    user_message = (
        f"Based on the following task specification from the Food Analysis Agent, "
        f"design a complete robotic cooking platform. Search the component databases "
        f"thoroughly and select the best components for each requirement.\n\n"
        f"--- TASK SPECIFICATION ---\n{task_specification}\n--- END SPECIFICATION ---"
    )

    return await run_agent_with_mcp(
        server_script=server_script,
        system_prompt=ROBOTICS_DESIGN_SYSTEM_PROMPT,
        user_message=user_message,
        status_callback=status_callback,
    )


# ---------------------------------------------------------------------------
# Agent 3: Budget Optimisation Agent
# ---------------------------------------------------------------------------

BUDGET_SYSTEM_PROMPT = """\
You are the Budget Optimisation Agent. Your job is to evaluate cost feasibility and
suggest realistic reductions when a dish plan exceeds budget.

Use available tools to estimate total cost and suggest substitutions/cost controls.
Return:
## Budget Assessment
- Estimated total cost vs target budget
- Whether the plan is budget-feasible

## Cost Optimisation Actions
- 3-6 practical substitutions or process adjustments
- Estimated savings and trade-offs

## Structured Output
End your answer with a fenced JSON block labelled exactly as:
```json
{
  "estimated_total_cost_gbp": number,
  "budget_gbp": number,
  "within_budget": boolean,
  "potential_saving_gbp": number,
  "top_action": "string"
}
```
If a value is unavailable, infer a conservative estimate.
"""


async def run_budget_agent(
    food_analysis: str,
    budget_gbp: float | None,
    servings: int | None,
    status_callback=None,
) -> str:
    server_script = str(SERVER_DIR / "budget_mcp_server.py")
    user_message = (
        "Use the task specification below to perform budget analysis and optimization.\n\n"
        f"Target budget GBP: {budget_gbp}\n"
        f"Servings: {servings}\n\n"
        f"--- FOOD ANALYSIS ---\n{food_analysis}\n--- END FOOD ANALYSIS ---"
    )
    return await run_agent_with_mcp(
        server_script=server_script,
        system_prompt=BUDGET_SYSTEM_PROMPT,
        user_message=user_message,
        status_callback=status_callback,
    )


# ---------------------------------------------------------------------------
# Agent 4: Nutrition Planner Agent
# ---------------------------------------------------------------------------

NUTRITION_SYSTEM_PROMPT = """\
You are the Nutrition Planner Agent. You validate macro and calorie feasibility
and suggest nutritional adjustments while preserving the core dish intent.

Use tools to evaluate macro profile and recommend practical adjustments.
Return:
## Nutrition Assessment
- Current macro and calorie profile
- Whether protein/kcal targets are met

## Nutrition Optimisation Actions
- 3-6 practical modifications
- Expected macro and kcal effect

## Structured Output
End your answer with a fenced JSON block labelled exactly as:
```json
{
  "protein_g": number,
  "kcal": number,
  "protein_target_g_min": number,
  "kcal_target_max": number,
  "meets_protein_target": boolean,
  "meets_kcal_target": boolean,
  "top_action": "string"
}
```
If values are missing from prior agent output, estimate them and state assumptions briefly.
"""


async def run_nutrition_agent(
    food_analysis: str,
    nutrition_targets: dict | None,
    status_callback=None,
) -> str:
    server_script = str(SERVER_DIR / "nutrition_mcp_server.py")
    protein_min = (nutrition_targets or {}).get("protein_g_min", 0)
    kcal_max = (nutrition_targets or {}).get("kcal_max", 0)
    user_message = (
        "Use the task specification below to perform a nutrition feasibility review.\n\n"
        f"Protein target per serving (min g): {protein_min}\n"
        f"Kcal target per serving (max): {kcal_max}\n\n"
        f"--- FOOD ANALYSIS ---\n{food_analysis}\n--- END FOOD ANALYSIS ---"
    )
    return await run_agent_with_mcp(
        server_script=server_script,
        system_prompt=NUTRITION_SYSTEM_PROMPT,
        user_message=user_message,
        status_callback=status_callback,
    )


# ---------------------------------------------------------------------------
# Pipeline: Full Robotic Chef Pipeline (A2A)
# ---------------------------------------------------------------------------

async def run_robotic_chef_pipeline(
    dish_name: str,
    budget_gbp: float | None = None,
    servings: int | None = None,
    nutrition_targets: dict | None = None,
    run_budget_stage: bool = True,
    run_nutrition_stage: bool = True,
    status_callback=None,
) -> dict:
    """
    Run the full Robotic Chef A2A pipeline.

    This is the main entry point that orchestrates both agents:
    1. Runs the Food Analysis Agent to analyse the dish
    2. Passes the task specification to the Robotics Designer Agent
    3. Returns both outputs

    Args:
        dish_name: Name of the dish (e.g. 'pasta carbonara').
        status_callback: Optional callable(str) for real-time status updates.

    Returns:
        A dict with keys:
            - 'food_analysis': str - The Food Analysis Agent's output
            - 'robot_design': str - The Robotics Designer Agent's output
    """

    def _status(msg: str):
        if status_callback:
            try:
                status_callback(msg)
            except BaseException:
                # Keep pipeline execution resilient to UI reruns/interruption.
                pass

    # Allow natural-language challenge prompts (without explicit dish names).
    inferred_budget = _extract_budget_gbp(dish_name)
    inferred_servings = _extract_servings(dish_name)
    if budget_gbp is None and inferred_budget is not None:
        budget_gbp = inferred_budget
    if servings is None and inferred_servings is not None:
        servings = inferred_servings

    meal_plan = _select_meal_plan_from_request(
        user_request=dish_name,
        budget_gbp=budget_gbp,
        servings=servings,
        nutrition_targets=nutrition_targets,
    )
    selected_dish = meal_plan["selected_dish"]
    _status(f"Selected dish from request: {selected_dish}")

    # ---- Stage 1: Food Analysis Agent ----
    _status("=== Stage 1: Food Analysis Agent ===")
    if meal_plan.get("mode") == "mixed":
        veg_dish = meal_plan["selected_dishes"]["vegetarian"]
        non_veg_dish = meal_plan["selected_dishes"]["non_vegetarian"]
        veg_servings = max(1, int(meal_plan.get("vegetarian_servings", 1)))
        non_veg_servings = max(1, int(meal_plan.get("non_vegetarian_servings", 1)))
        total_budget = float(budget_gbp or 0)
        total_servings = max(1, veg_servings + non_veg_servings)
        veg_budget = round(total_budget * (veg_servings / total_servings), 2) if total_budget else None
        non_veg_budget = (
            round(total_budget * (non_veg_servings / total_servings), 2) if total_budget else None
        )

        _status(f"Mixed plan: veg='{veg_dish}' ({veg_servings}), non-veg='{non_veg_dish}' ({non_veg_servings})")
        veg_analysis = await run_food_analysis_agent_with_constraints(
            dish_name=veg_dish,
            budget_gbp=veg_budget,
            servings=veg_servings,
            nutrition_targets=nutrition_targets,
            status_callback=status_callback,
        )
        non_veg_analysis = await run_food_analysis_agent_with_constraints(
            dish_name=non_veg_dish,
            budget_gbp=non_veg_budget,
            servings=non_veg_servings,
            nutrition_targets=nutrition_targets,
            status_callback=status_callback,
        )
        food_analysis = (
            "## Meal Plan Context\n"
            f"- Mixed dietary group\n"
            f"- Vegetarian dish ({veg_servings} serving): {veg_dish}\n"
            f"- Non-vegetarian dish ({non_veg_servings} serving): {non_veg_dish}\n\n"
            "## Food Analysis - Vegetarian Dish\n"
            f"{veg_analysis}\n\n"
            "## Food Analysis - Non-Vegetarian Dish\n"
            f"{non_veg_analysis}"
        )
    else:
        food_analysis = await run_food_analysis_agent_with_constraints(
            dish_name=selected_dish,
            budget_gbp=budget_gbp,
            servings=servings,
            nutrition_targets=nutrition_targets,
            status_callback=status_callback,
        )
    _status("Food Analysis Agent complete")

    # ---- Stage 2: Robotics Designer Agent ----
    _status("=== Stage 2: Robotics Designer Agent ===")
    robot_design = await run_robotics_agent(
        task_specification=food_analysis,
        status_callback=status_callback,
    )
    _status("Robotics Designer Agent complete")

    budget_analysis = ""
    if run_budget_stage:
        _status("=== Stage 3: Budget Optimisation Agent ===")
        try:
            budget_analysis = await run_budget_agent(
                food_analysis=food_analysis,
                budget_gbp=budget_gbp,
                servings=servings,
                status_callback=status_callback,
            )
            if not (budget_analysis or "").strip():
                budget_analysis = (
                    "Budget stage produced no model text. "
                    "Please rerun or disable this optional stage."
                )
            _status("Budget Optimisation Agent complete")
        except Exception as e:
            budget_analysis = (
                "Budget stage unavailable due to transient provider error. "
                f"Details: {e}"
            )
            _status("Budget Optimisation Agent failed; continuing")

    nutrition_analysis = ""
    if run_nutrition_stage:
        _status("=== Stage 4: Nutrition Planner Agent ===")
        try:
            nutrition_analysis = await run_nutrition_agent(
                food_analysis=food_analysis,
                nutrition_targets=nutrition_targets,
                status_callback=status_callback,
            )
            if not (nutrition_analysis or "").strip():
                nutrition_analysis = (
                    "Nutrition stage produced no model text. "
                    "Please rerun or disable this optional stage."
                )
            _status("Nutrition Planner Agent complete")
        except Exception as e:
            nutrition_analysis = (
                "Nutrition stage unavailable due to transient provider error. "
                f"Details: {e}"
            )
            _status("Nutrition Planner Agent failed; continuing")

    return {
        "food_analysis": food_analysis,
        "robot_design": robot_design,
        "budget_analysis": budget_analysis,
        "nutrition_analysis": nutrition_analysis,
        "constraints": {
            "user_request": dish_name,
            "selected_dish": selected_dish,
            "selected_dishes": meal_plan.get("selected_dishes", {}),
            "meal_mode": meal_plan.get("mode", "single"),
            "vegetarian_servings": meal_plan.get("vegetarian_servings", 0),
            "non_vegetarian_servings": meal_plan.get("non_vegetarian_servings", servings or 0),
            "budget_gbp": budget_gbp,
            "servings": servings,
            "nutrition_targets": nutrition_targets or {},
            "run_budget_stage": run_budget_stage,
            "run_nutrition_stage": run_nutrition_stage,
        },
    }


# ---------------------------------------------------------------------------
# CLI entry point (for testing without Streamlit)
# ---------------------------------------------------------------------------

async def _main():
    """Run the pipeline from the command line for testing."""
    import argparse

    parser = argparse.ArgumentParser(description="Robotic Chef Pipeline - CLI")
    parser.add_argument(
        "dish",
        nargs="?",
        default="pasta carbonara",
        help="Name of the dish to analyse (default: pasta carbonara)",
    )
    args = parser.parse_args()

    def print_status(msg: str):
        print(f"  [{msg}]")

    print(f"\nRobotic Chef Pipeline - Analysing: {args.dish}")
    print("=" * 60)

    result = await run_robotic_chef_pipeline(
        dish_name=args.dish,
        status_callback=print_status,
    )

    print("\n" + "=" * 60)
    print("FOOD ANALYSIS (Agent 1)")
    print("=" * 60)
    print(result["food_analysis"])

    print("\n" + "=" * 60)
    print("ROBOT DESIGN (Agent 2)")
    print("=" * 60)
    print(result["robot_design"])


if __name__ == "__main__":
    asyncio.run(_main())
