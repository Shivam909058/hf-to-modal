"""Canonical Modal GPU catalog.

Single source of truth for which GPU strings are valid in `gpu="..."`. Used
by the analyzer's fallback heuristic AND injected into the codegen LLM's
system prompt so it never invents a GPU class that doesn't exist.

If Modal adds a new SKU, edit this list — both the heuristic and the codegen
will pick it up.

Source: https://modal.com/docs/guide/gpu
"""

from __future__ import annotations


# Ordered cheapest-roughest → most powerful. The heuristic picks the first
# entry whose vram_gb covers the model's estimated needs.
GPU_CATALOG: list[dict] = [
    {"name": "T4",            "vram_gb": 16,  "notes": "cheapest; older arch; fine for sub-7B fp16/int8."},
    {"name": "L4",            "vram_gb": 24,  "notes": "Ada arch; good price/perf for ~7-13B fp16."},
    {"name": "A10",           "vram_gb": 24,  "notes": "Ampere; widely available; good default for 7-13B."},
    {"name": "L40S",          "vram_gb": 48,  "notes": "Ada; great for diffusion + mid-size LLM."},
    {"name": "A100-40GB",     "vram_gb": 40,  "notes": "Ampere; for 13-30B fp16 or large diffusion."},
    {"name": "A100-80GB",     "vram_gb": 80,  "notes": "for 30-70B fp16."},
    {"name": "RTX-PRO-6000",  "vram_gb": 96,  "notes": "Blackwell pro; large VRAM."},
    {"name": "H100",          "vram_gb": 80,  "notes": "Hopper; fastest for ~70B and high-throughput inference."},
    {"name": "H200",          "vram_gb": 141, "notes": "Hopper+; for 70B+ fp16 single-GPU."},
    {"name": "B200",          "vram_gb": 180, "notes": "Blackwell; flagship for 100B+ models."},
]


# Just the strings (in the same order) — convenient for prompt injection.
GPU_NAMES: list[str] = [g["name"] for g in GPU_CATALOG]


def gpu_for_vram(vram_gb: float, *, prefer_cheap: bool = True) -> str:
    """Return the cheapest GPU that fits the requested VRAM."""
    for g in GPU_CATALOG:
        if g["vram_gb"] >= vram_gb:
            return g["name"]
    return GPU_CATALOG[-1]["name"]


def gpu_catalog_markdown() -> str:
    """Render the catalog as a markdown table for system-prompt injection."""
    lines = ["| GPU | VRAM | Notes |", "|---|---|---|"]
    for g in GPU_CATALOG:
        lines.append(f"| `{g['name']}` | {g['vram_gb']} GB | {g['notes']} |")
    return "\n".join(lines)
