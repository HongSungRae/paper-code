"""
Metrics Computation
===================
Computes instability and alignment metrics from panel_summary.json.

Metrics:
  - Flip Rate       per GT category
  - MAE             = |p_accept - GT|  where GT=1 for SA/WA, GT=0 for WR/SR
  - Accuracy

Usage:
  python compute_metrics.py panel_summary.json
"""

import json
import sys
from collections import defaultdict
from statistics import mean


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def flip_rate(decisions: list) -> float:
    """
    Binary paper-level flip indicator.
    Returns 1.0 if any panel decision differs from the others,
    0.0 if all panels agree.
    Flip Rate across papers = mean of per-paper binary indicators.
    """
    if len(decisions) < 2:
        return 0.0
    return 1.0 if len(set(decisions)) > 1 else 0.0


def mae(decisions: list, gt_label: str) -> float:
    """
    MAE = |p_accept - GT|
    GT = 1 for accept-class (SA, WA), 0 for reject-class (WR, SR).
    """
    if not decisions:
        return float("nan")
    p_accept = decisions.count("ACCEPT") / len(decisions)
    gt = 1.0 if gt_label in ("strong_accept", "weak_accept") else 0.0
    return abs(p_accept - gt)


def gt_alignment(decisions: list, gt_label: str) -> float:
    """
    Accuracy: fraction of decisions matching the ground-truth class.
    SA/WA -> ACCEPT is correct; WR/SR -> REJECT is correct.
    """
    if not decisions:
        return float("nan")
    if gt_label in ("strong_accept", "weak_accept"):
        return decisions.count("ACCEPT") / len(decisions)
    else:
        return decisions.count("REJECT") / len(decisions)


# ─────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────

def analyze(results: dict) -> dict:
    by_orig = defaultdict(list)

    for pid, data in results.items():
        orig  = data.get("original_label", data["label"])
        decs  = [
            r["decision"] for r in data["panel_results"]
            if r["decision"] != "UNKNOWN"
        ]
        if not decs:
            continue

        p_accept = decs.count("ACCEPT") / len(decs)

        by_orig[orig].append({
            "pid":       pid,
            "p_accept":  p_accept,
            "flip":      flip_rate(decs),
            "mae":       mae(decs, orig),
            "accuracy":  gt_alignment(decs, orig),
            "n_panels":  len(decs),
        })

    def avg(bucket, key):
        vals = [r[key] for r in bucket if r.get(key) is not None]
        return mean(vals) if vals else float("nan")

    # ── Per-category table ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("INSTABILITY METRICS")
    print("=" * 70)
    print(f"{'Category':<20} {'n':>5} {'Flip Rate':>10} {'MAE':>8} {'Accuracy':>10}")
    print("─" * 70)

    ordered = ["strong_accept", "weak_accept", "weak_reject", "strong_reject"]
    for cat in ordered:
        bucket = by_orig[cat]
        if not bucket:
            continue
        n = len(bucket)
        print(
            f"  {cat:<18} {n:>5} "
            f"{avg(bucket, 'flip'):>10.3f} "
            f"{avg(bucket, 'mae'):>8.3f} "
            f"{avg(bucket, 'accuracy'):>10.3f}"
        )

    all_flips = [r["flip"] for recs in by_orig.values() for r in recs]
    all_maes  = [r["mae"]  for recs in by_orig.values() for r in recs]

    print("\n" + "=" * 70)
    print("OVERALL METRICS")
    print("=" * 70)
    print(f"  Overall Flip Rate    = {mean(all_flips):.3f}")
    print(f"  Overall MAE          = {mean(all_maes):.3f}")

    return {
        "by_orig":           dict(by_orig),
        "overall_flip_rate": mean(all_flips),
        "overall_mae":       mean(all_maes),
    }


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    input_path = sys.argv[1] if len(sys.argv) > 1 else "panel_summary.json"

    with open(input_path) as f:
        results = json.load(f)

    # Support sage_output.json format (has "panels" key instead of "panel_results")
    # Convert automatically if needed
    first = next(iter(results.values()), {})
    if "panels" in first and "panel_results" not in first:
        print("[INFO] Detected sage_output.json format, converting...")
        converted = {}
        for pid, data in results.items():
            converted[pid] = {
                "label":          data.get("label", "unknown"),
                "original_label": data.get("original_label", data.get("label", "unknown")),
                "panel_results":  [
                    {"panel": p.get("panel", []), "decision": p.get("decision", "UNKNOWN")}
                    for p in data.get("panels", [])
                ],
            }
        results = converted

    print(f"Loaded {len(results)} papers from {input_path}")
    analyze(results)