"""
Evaluation Standard Drift — Unified Bidirectional, SAGE Pipeline
=================================================================
Thin wrapper over drift_v2_unified.py.

The only difference from the baseline is run_ac(), which is replaced
by a version that routes through run_sage() instead of the two-call
(AC_RATING_PROMPT + AC_DECISION_PROMPT) approach used in the base.

Everything else — paper filtering via domain.json, panel conditions,
persona review generation, result schema, analysis functions — is
imported unchanged from drift_v2_unified.

SAGE replaces the AC aggregation step:
    Baseline:  AC_RATING_PROMPT  → parse scores/ranking
               AC_DECISION_PROMPT → parse ACCEPT/REJECT
    SAGE:      run_sage(paper_summary, [Review, ...])
               → result["decision"]             (ACCEPT | REJECT)
               → result["importance_scores"]    {W1..W4: int}  (optional)
               → result["ranking"]              [W1..W4]       (optional)
               → result["fatal_claim"]          W* | none      (optional)
               → result["dominant_axis"]        str            (optional)

If run_sage does not return the fine-grained rating fields, they are
filled with defaults so the result schema stays identical to baseline.
"""

import sys
import os

# Allow importing from the parent directory and src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

# ---------------------------------------------------------------------------
# Import everything from the unified base
# ---------------------------------------------------------------------------

import exp2_base as _base
from exp2_base import (
    # Constants
    STRENGTHS, WEAKNESSES, WEAKNESS_IDS, STRENGTH_IDS, WEAKNESS_GT_AXIS,
    PANEL_CONDITIONS_ET, PANEL_CONDITIONS_TE,
    CONDITION_LABELS_ET, CONDITION_LABELS_TE,
    REVIEWER_PERSONA_INSTRUCTIONS,
    # Helpers
    call_llm, parse_flat_json, parse_decision, verify_inclusion,
    load_json, save_json,
    # Core generators (review-level; unchanged)
    make_review,
    # Experiment runners and analysis
    run_et_experiment, run_te_experiment,
    analyze_et, analyze_te, analyze_asymmetry,
    # Paper utilities
    load_paper_type_map, get_paper_summary,
)
from sage_pipeline import run_sage, Review


# ---------------------------------------------------------------------------
# run_ac — SAGE override
#
# Signature is identical to the baseline run_ac so that run_et_experiment
# and run_te_experiment work without modification after the module-level
# patch below.
#
# Returns:
#   decision  : "ACCEPT" | "REJECT" | "UNKNOWN"
#   attr      : dict with the same keys as baseline run_ac attr output
#   raw       : str  — raw output from run_sage for logging
# ---------------------------------------------------------------------------

def run_ac(reviews: list) -> tuple:
    """
    SAGE version of run_ac.
    Accepts a list of three reviewer text strings (same interface as base).
    Routes through run_sage() for AC-level aggregation and decision.
    Fine-grained rating fields (scores, ranking, fatal_claim, dominant_axis)
    are read from run_sage output when available; otherwise set to defaults.
    """
    # Build Review objects — paper context not separately available here,
    # so we pass an empty string; sage_pipeline must handle that gracefully.
    review_objs = [
        Review(persona=f"reviewer_{i}", text=r)
        for i, r in enumerate(reviews)
    ]

    # run_sage returns a dict; exact keys depend on sage_pipeline version.
    result = run_sage("", review_objs)

    # --- Decision ---
    decision = parse_decision(result.get("decision", ""))
    if decision == "UNKNOWN" and isinstance(result.get("decision"), str):
        # Accept run_sage returning the string directly
        raw_dec = result["decision"].upper().strip()
        if "ACCEPT" in raw_dec:
            decision = "ACCEPT"
        elif "REJECT" in raw_dec:
            decision = "REJECT"

    # --- Fine-grained rating fields (optional from SAGE) ---
    # If run_sage populates these, use them; otherwise fall back to neutrals.
    raw_scores = result.get("importance_scores", {})
    scores = {w: int(raw_scores.get(w, 3)) for w in WEAKNESS_IDS}

    ranking = result.get("ranking", WEAKNESS_IDS[:])
    ranking = [r for r in ranking if r in WEAKNESS_IDS]
    missing = [w for w in WEAKNESS_IDS if w not in ranking]
    ranking = ranking + missing

    fatal_claim    = result.get("fatal_claim",    "none")
    dominant_axis  = result.get("dominant_axis",  "balanced")
    justification  = result.get("justification",  "")

    w1r = (ranking.index("W1") + 1) if "W1" in ranking else 2.5
    w2r = (ranking.index("W2") + 1) if "W2" in ranking else 2.5
    emp_rank_mean = (w1r + w2r) / 2

    attr = {
        "importance_scores":  scores,
        "ranking":            ranking,
        "fatal_claim":        fatal_claim,
        "dominant_axis":      dominant_axis,
        "justification":      justification,
        "w_theory_mean":      round((scores["W3"] + scores["W4"]) / 2, 2),
        "w_empirical_mean":   round((scores["W1"] + scores["W2"]) / 2, 2),
        "emp_rank_mean":      round(emp_rank_mean, 2),
        "fatal_is_theory":    fatal_claim in ("W3", "W4"),
        "fatal_is_empirical": fatal_claim in ("W1", "W2"),
    }

    # Produce a raw string compatible with the baseline's raw log format
    raw = (
        f"[SAGE] decision={decision}\n"
        f"scores={scores}\nranking={ranking}\n"
        f"fatal={fatal_claim}  axis={dominant_axis}\n"
        f"full_result={result}"
    )

    return decision, attr, raw


# ---------------------------------------------------------------------------
# Patch run_ac into the base module so that run_et_experiment /
# run_te_experiment call the SAGE version transparently.
# ---------------------------------------------------------------------------

_base.run_ac = run_ac


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Usage:
    #   python drift_v2_unified_sage.py panel_summary.json domain.json \
    #          output.json [et|te|both]
    data_path   = sys.argv[1] if len(sys.argv) > 1 else "panel_summary.json"
    domain_path = sys.argv[2] if len(sys.argv) > 2 else "domain.json"
    output_path = sys.argv[3] if len(sys.argv) > 3 else "drift_v2_unified_sage_results.json"
    mode        = sys.argv[4].lower() if len(sys.argv) > 4 else "both"

    print("=" * 65)
    print("UNIFIED BIDIRECTIONAL DRIFT EXPERIMENT — SAGE PIPELINE")
    print(f"  data:   {data_path}")
    print(f"  domain: {domain_path}")
    print(f"  output: {output_path}")
    print(f"  mode:   {mode}  (et | te | both)")
    print("=" * 65)

    results = load_json(output_path)

    if mode in ("et", "both"):
        results = run_et_experiment(data_path, domain_path, output_path)

    if mode in ("te", "both"):
        results = run_te_experiment(data_path, domain_path, output_path)

    # Analysis — identical functions, same output schema
    analyze_et(results)
    analyze_te(results)
    analyze_asymmetry(results)