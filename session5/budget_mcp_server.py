"""
Budget MCP Server - Cost Optimisation Tools
===========================================
Session 5 extension: budget analysis and optimisation support.
"""

import json
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Budget Optimisation")


SUBSTITUTIONS = {
    "gruyère cheese": [
        {"item": "mature cheddar", "saving_gbp": 1.8, "impact": "slightly sharper flavour"},
        {"item": "emmental", "saving_gbp": 1.2, "impact": "milder flavour"},
    ],
    "guanciale": [
        {"item": "pancetta", "saving_gbp": 1.5, "impact": "slightly less rich"},
        {"item": "smoked bacon", "saving_gbp": 2.0, "impact": "smokier profile"},
    ],
    "fresh salmon": [
        {"item": "surimi sticks", "saving_gbp": 3.0, "impact": "lower authenticity"},
        {"item": "cucumber + omelette strips", "saving_gbp": 4.2, "impact": "vegetarian option"},
    ],
}


@mcp.tool()
def estimate_total_cost(dish_name: str, servings: int = 2, baseline_cost_gbp: float = 10.0) -> str:
    """
    Estimate scaled total dish cost for requested servings.
    """
    servings = max(1, int(servings))
    baseline_cost_gbp = max(0.5, float(baseline_cost_gbp))
    estimated = round(baseline_cost_gbp * (servings / 2.0), 2)
    return json.dumps(
        {
            "dish_name": dish_name,
            "servings": servings,
            "baseline_cost_gbp_for_2_servings": baseline_cost_gbp,
            "estimated_total_cost_gbp": estimated,
        },
        indent=2,
    )


@mcp.tool()
def suggest_cost_reductions(dish_name: str, ingredient_list_csv: str = "", gap_to_budget_gbp: float = 0.0) -> str:
    """
    Suggest substitution ideas to reduce cost while preserving feasibility.
    """
    ingredients = [x.strip().lower() for x in ingredient_list_csv.split(",") if x.strip()]
    suggestions = []
    for ing in ingredients:
        for key, options in SUBSTITUTIONS.items():
            if ing in key or key in ing:
                for option in options:
                    suggestions.append(
                        {
                            "ingredient": key,
                            "replacement": option["item"],
                            "estimated_saving_gbp": option["saving_gbp"],
                            "tradeoff": option["impact"],
                        }
                    )
    if not suggestions:
        suggestions.append(
            {
                "ingredient": "general",
                "replacement": "buy store-brand equivalents",
                "estimated_saving_gbp": 1.5,
                "tradeoff": "small quality variance",
            }
        )
    total_saving = round(sum(s["estimated_saving_gbp"] for s in suggestions), 2)
    return json.dumps(
        {
            "dish_name": dish_name,
            "gap_to_budget_gbp": float(gap_to_budget_gbp),
            "suggestions": suggestions[:6],
            "potential_total_saving_gbp": total_saving,
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run()
