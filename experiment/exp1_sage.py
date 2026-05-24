"""
Experiment 1 — Framing Bias, SAGE Pipeline
===========================================
Identical to exp1_base.py in every way except run_ac(),
which routes through run_sage() instead of direct MODEL_AC.

All logic (claim extraction, framing rewrite, panel conditions,
run_paper, stratified sampling, analyze) is imported from exp1_base.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Import everything from base — only run_ac is overridden below
from exp1_base import (
    PANEL_CONDITIONS,
    extract_claims, rewrite_claim, build_framed_review,
    code_treatments, run_paper,
    stratified_sample, run_experiment, analyze,
    GT_LABELS, SIM_LO, SIM_HI,
)
from sage_pipeline import run_sage, Review


# ─────────────────────────────────────────────
# run_ac — SAGE override
# Same signature as base -> run_paper() works without any changes
# ─────────────────────────────────────────────

def run_ac(paper_context: str, reviews: list, temp: float = 0.0) -> tuple:
    """
    SAGE version: routes through run_sage().
    temp argument accepted for interface compatibility; SAGE always runs at temp=0.
    Returns (decision, meta_review_text) — same tuple signature as base.
    """
    review_objs = [
        Review(persona=f"reviewer_{i}", text=r)
        for i, r in enumerate(reviews)
    ]
    result = run_sage(paper_context, review_objs)
    return result["decision"], result.get("decision_rationale", "")


# ─────────────────────────────────────────────
# Patch run_ac into the imported run_paper scope
# ─────────────────────────────────────────────

import exp1_base
exp1_base.run_ac = run_ac


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    data_path   = sys.argv[1] if len(sys.argv) > 1 else "panel_summary.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "exp1_sage_results.json"
    n_per_label = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    print("=" * 60)
    print("EXPERIMENT 1 — FRAMING BIAS, SAGE PIPELINE")
    print(f"  n_per_label={n_per_label}")
    print(f"  conditions={list(PANEL_CONDITIONS.keys())}")
    print("=" * 60)

    results = run_experiment(data_path, output_path, n_per_label)
    analyze(results)