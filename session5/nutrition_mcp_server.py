"""
Nutrition MCP Server - Macro Evaluation Tools
============================================
Session 5 extension: nutrition checks and target alignment.
"""

import json
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Nutrition Planner")


@mcp.tool()
def evaluate_macros(
    protein_g: int,
    carbs_g: int,
    fat_g: int,
    target_protein_g_min: int = 0,
    target_kcal_max: int = 0,
) -> str:
    """
    Evaluate macro profile against protein and calorie targets.
    """
    protein_g = max(0, int(protein_g))
    carbs_g = max(0, int(carbs_g))
    fat_g = max(0, int(fat_g))
    kcal = (protein_g * 4) + (carbs_g * 4) + (fat_g * 9)

    return json.dumps(
        {
            "macros": {"protein_g": protein_g, "carbs_g": carbs_g, "fat_g": fat_g},
            "calculated_kcal": kcal,
            "targets": {
                "protein_g_min": int(target_protein_g_min),
                "kcal_max": int(target_kcal_max),
            },
            "checks": {
                "meets_protein_target": True if target_protein_g_min <= 0 else protein_g >= target_protein_g_min,
                "meets_kcal_target": True if target_kcal_max <= 0 else kcal <= target_kcal_max,
            },
        },
        indent=2,
    )


@mcp.tool()
def suggest_macro_adjustments(
    protein_g: int,
    carbs_g: int,
    fat_g: int,
    target_protein_g_min: int = 0,
    target_kcal_max: int = 0,
) -> str:
    """
    Suggest practical macro adjustments.
    """
    protein_g = max(0, int(protein_g))
    carbs_g = max(0, int(carbs_g))
    fat_g = max(0, int(fat_g))
    kcal = (protein_g * 4) + (carbs_g * 4) + (fat_g * 9)

    suggestions = []
    if target_protein_g_min > 0 and protein_g < target_protein_g_min:
        delta = target_protein_g_min - protein_g
        suggestions.append(
            {
                "action": "increase lean protein source",
                "estimated_protein_gain_g": delta,
                "example": "add egg whites, chicken breast, tofu, or Greek yogurt",
            }
        )
    if target_kcal_max > 0 and kcal > target_kcal_max:
        suggestions.append(
            {
                "action": "reduce energy-dense ingredients",
                "estimated_kcal_reduction": kcal - target_kcal_max,
                "example": "reduce butter/cream/oil portions first",
            }
        )
    if not suggestions:
        suggestions.append(
            {
                "action": "maintain current profile",
                "estimated_protein_gain_g": 0,
                "estimated_kcal_reduction": 0,
                "example": "current macro profile is aligned with targets",
            }
        )

    return json.dumps(
        {
            "current_profile": {
                "protein_g": protein_g,
                "carbs_g": carbs_g,
                "fat_g": fat_g,
                "kcal": kcal,
            },
            "targets": {
                "protein_g_min": int(target_protein_g_min),
                "kcal_max": int(target_kcal_max),
            },
            "suggestions": suggestions,
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run()
