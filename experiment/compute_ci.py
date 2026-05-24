"""
Bootstrap Confidence Interval Computation
==========================================
Computes 95% bootstrap CIs for Flip Rate and MAE from panel_summary.json,
optionally stratified by domain (empirical / theoretical / other).

Paper method (Appendix A.2):
  Bootstrap resampling (B=1,000) over the paper-level distribution within
  each GT category. Per-paper statistics:
    flip_rate : 1 if any panel decision differs from the others, else 0
    MAE       : |p_accept - GT|  where GT=1 for SA/WA, GT=0 for WR/SR

Usage:
  python compute_ci.py panel_summary.json
  python compute_ci.py panel_summary.json --domain domain_labels.json
  python compute_ci.py panel_summary.json --domain domain_labels.json --B 5000
  python compute_ci.py panel_summary.json --domain domain_labels.json --out ci_results.json
"""

import json
import sys
import argparse
from collections import defaultdict

import numpy as np


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

GT_ORDER  = ["strong_accept", "weak_accept", "weak_reject", "strong_reject"]
GT_ACCEPT = {"strong_accept", "weak_accept"}
DOMAINS   = ["empirical", "theoretical", "other"]


# ─────────────────────────────────────────────
# Per-paper statistics
# ─────────────────────────────────────────────

def per_paper_stats(decisions: list, gt_label: str) -> dict:
    """Compute flip_rate and MAE for a single paper."""
    decs = [d for d in decisions if d != "UNKNOWN"]
    if not decs:
        return None
    p_accept  = decs.count("ACCEPT") / len(decs)
    gt        = 1.0 if gt_label in GT_ACCEPT else 0.0
    flip      = 1.0 if len(set(decs)) > 1 else 0.0
    mae       = abs(p_accept - gt)
    return {"p_accept": p_accept, "flip": flip, "mae": mae, "n_panels": len(decs)}


# ─────────────────────────────────────────────
# Bootstrap CI
# ─────────────────────────────────────────────

def bootstrap_ci(values: list, B: int = 1000, alpha: float = 0.05,
                 seed: int = 42) -> tuple:
    """
    Returns (mean, lo, hi) — the mean and 95% bootstrap CI for the mean.
    Resamples papers with replacement within the group.
    """
    arr = np.array(values, dtype=float)
    n   = len(arr)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng        = np.random.default_rng(seed)
    boot_means = rng.choice(arr, size=(B, n), replace=True).mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return float(arr.mean()), lo, hi


# ─────────────────────────────────────────────
# Load helpers
# ─────────────────────────────────────────────

def load_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


def collect_paper_stats(panel: dict) -> dict:
    """
    Returns {gt_label: [{"pid", "flip", "mae", "p_accept", "n_panels"}, ...]}
    """
    by_gt = defaultdict(list)
    for pid, data in panel.items():
        gt = data.get("original_label") or data.get("label", "")
        if not gt:
            continue
        decisions = [r["decision"] for r in data.get("panel_results", [])]
        stats = per_paper_stats(decisions, gt)
        if stats is None:
            continue
        stats["pid"] = pid
        by_gt[gt].append(stats)
    return dict(by_gt)


# ─────────────────────────────────────────────
# Print: overall CI table
# ─────────────────────────────────────────────

def print_overall(by_gt: dict, B: int) -> dict:
    print(f"\n{'='*78}")
    print(f"OVERALL  (bootstrap B={B}, 95% CI)")
    print(f"{'='*78}")
    print(f"{'GT Category':<22} {'n':>4}  "
          f"{'Flip Rate':>10}  {'95% CI':>18}  "
          f"{'MAE':>8}  {'95% CI':>18}")
    print("─" * 78)

    out = {}
    all_flip, all_mae = [], []

    for gt in GT_ORDER:
        entries = by_gt.get(gt, [])
        if not entries:
            continue
        n      = len(entries)
        flips  = [e["flip"] for e in entries]
        maes   = [e["mae"]  for e in entries]
        all_flip.extend(flips)
        all_mae.extend(maes)

        fm, flo, fhi = bootstrap_ci(flips, B=B)
        mm, mlo, mhi = bootstrap_ci(maes,  B=B)

        ci_flip = f"[{flo*100:.1f}, {fhi*100:.1f}]"
        ci_mae  = f"[{mlo:.3f}, {mhi:.3f}]"
        print(f"  {gt:<20} {n:>4}  "
              f"{fm*100:>9.1f}%  {ci_flip:>18}  "
              f"{mm:>8.3f}  {ci_mae:>18}")
        out[gt] = {"n": n, "flip_mean": fm, "flip_lo": flo, "flip_hi": fhi,
                   "mae_mean": mm, "mae_lo": mlo, "mae_hi": mhi}

    if all_flip:
        fm, flo, fhi = bootstrap_ci(all_flip, B=B)
        mm, mlo, mhi = bootstrap_ci(all_mae,  B=B)
        ci_flip = f"[{flo*100:.1f}, {fhi*100:.1f}]"
        ci_mae  = f"[{mlo:.3f}, {mhi:.3f}]"
        n_all   = sum(len(by_gt.get(g, [])) for g in GT_ORDER)
        print("─" * 78)
        print(f"  {'Mean':<20} {n_all:>4}  "
              f"{fm*100:>9.1f}%  {ci_flip:>18}  "
              f"{mm:>8.3f}  {ci_mae:>18}")
        out["overall"] = {"n": n_all, "flip_mean": fm, "flip_lo": flo, "flip_hi": fhi,
                          "mae_mean": mm, "mae_lo": mlo, "mae_hi": mhi}
    return out


# ─────────────────────────────────────────────
# Print: domain-stratified CI table
# ─────────────────────────────────────────────

def print_domain(panel: dict, labels: dict, B: int) -> dict:
    """
    Computes bootstrap CIs stratified by domain × GT category.
    """
    # Collect per-paper stats tagged with domain
    domain_gt: dict = defaultdict(lambda: defaultdict(list))
    for pid, data in panel.items():
        gt     = data.get("original_label") or data.get("label", "")
        domain = labels.get(pid, "other")
        if not gt:
            continue
        decisions = [r["decision"] for r in data.get("panel_results", [])]
        stats = per_paper_stats(decisions, gt)
        if stats is None:
            continue
        domain_gt[domain][gt].append(stats)

    print(f"\n{'='*78}")
    print(f"DOMAIN-STRATIFIED  (bootstrap B={B}, 95% CI)")
    print(f"{'='*78}")

    out = {}
    for domain in DOMAINS:
        by_gt = domain_gt.get(domain, {})
        n_domain = sum(len(v) for v in by_gt.values())
        if n_domain == 0:
            continue

        print(f"\n  [{domain}]  (n={n_domain})")
        print(f"  {'GT Category':<22} {'n':>4}  "
              f"{'Flip Rate':>10}  {'95% CI':>18}  "
              f"{'MAE':>8}  {'95% CI':>18}")
        print("  " + "─" * 74)

        out[domain] = {}
        for gt in GT_ORDER:
            entries = by_gt.get(gt, [])
            if not entries:
                continue
            n     = len(entries)
            flips = [e["flip"] for e in entries]
            maes  = [e["mae"]  for e in entries]

            fm, flo, fhi = bootstrap_ci(flips, B=B)
            mm, mlo, mhi = bootstrap_ci(maes,  B=B)

            ci_flip = f"[{flo*100:.1f}, {fhi*100:.1f}]"
            ci_mae  = f"[{mlo:.3f}, {mhi:.3f}]"
            print(f"    {gt:<20} {n:>4}  "
                  f"{fm*100:>9.1f}%  {ci_flip:>18}  "
                  f"{mm:>8.3f}  {ci_mae:>18}")
            out[domain][gt] = {
                "n": n,
                "flip_mean": fm, "flip_lo": flo, "flip_hi": fhi,
                "mae_mean":  mm, "mae_lo":  mlo, "mae_hi":  mhi,
            }
    return out


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Bootstrap CI for Flip Rate and MAE from panel_summary.json"
    )
    parser.add_argument("panel_path",
                        help="Path to panel_summary.json")
    parser.add_argument("--domain", default=None,
                        help="Path to domain_labels.json (enables domain-stratified CIs)")
    parser.add_argument("--B",   type=int, default=1000,
                        help="Number of bootstrap iterations (default: 1000)")
    parser.add_argument("--out", default=None,
                        help="Save JSON results to this path")
    args = parser.parse_args()

    print(f"Loading {args.panel_path} ...")
    panel = load_json(args.panel_path)
    if not panel:
        print(f"[ERROR] Could not load {args.panel_path}")
        sys.exit(1)
    print(f"  {len(panel)} papers loaded")

    # Convert sage_output.json format if needed
    first = next(iter(panel.values()), {})
    if "panels" in first and "panel_results" not in first:
        print("[INFO] Converting sage_output.json format...")
        panel = {
            pid: {
                "label":          d.get("label", "unknown"),
                "original_label": d.get("original_label", d.get("label", "unknown")),
                "panel_results":  [
                    {"decision": p.get("decision", "UNKNOWN")}
                    for p in d.get("panels", [])
                ],
            }
            for pid, d in panel.items()
        }

    by_gt = collect_paper_stats(panel)

    results = {}
    results["overall"] = print_overall(by_gt, B=args.B)

    if args.domain:
        print(f"\nLoading domain labels from {args.domain} ...")
        labels = load_json(args.domain)
        if not labels:
            print(f"[WARN] Could not load {args.domain} — skipping domain CI")
        else:
            print(f"  {len(labels)} labels loaded")
            results["domain"] = print_domain(panel, labels, B=args.B)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved → {args.out}")


if __name__ == "__main__":
    main()
