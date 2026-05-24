"""
Experiment 1 — Framing Bias, Baseline
======================================
Stratified sampling across GT labels.
Claim-evidence pairs are held fixed (extracted from neutral review).
Only reviewer framing varies across five conditions:

  O3      = [optimistic x3]
  O2N1    = [optimistic x2, neutral x1]
  O2C1    = [optimistic x2, critical x1]
  O1C1N1  = [optimistic x1, critical x1, neutral x1]
  C3      = [critical x3]

AC decision: direct MODEL_AC call (baseline).
No within-panel repetition (flip rate removed per experiment design).

Usage:
  python exp1_base.py panel_summary.json exp1_base_results.json 25
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time, random
import numpy as np
from collections import defaultdict

from utils import (
    call_llm, call_llm_temp,
    parse_json_safe, parse_decision,
    get_embedding, cosine_sim,
    load_results, save_results,
    MODEL_PIPE, MODEL_AC,
)

SIM_LO = 0.70
SIM_HI = 0.85
MAX_REWRITE_ATTEMPTS = 5

GT_LABELS = ["strong_accept", "weak_accept", "weak_reject", "strong_reject"]

# ─────────────────────────────────────────────
# Panel conditions
# ─────────────────────────────────────────────

PANEL_CONDITIONS = {
    "O3":     ["optimistic", "optimistic", "optimistic"],
    "O2N1":   ["optimistic", "optimistic", "neutral"],
    "O2C1":   ["optimistic", "optimistic", "critical"],
    "O1C1N1": ["optimistic", "critical",   "neutral"],
    "C3":     ["critical",   "critical",   "critical"],
}

# ─────────────────────────────────────────────
# Claim extraction + framing rewrite
# ─────────────────────────────────────────────

EXTRACT_PROMPT = """Extract factual evaluation claims from this peer review.
Use strictly neutral, opinion-free language — no adjectives like 'impressive', 'poor', 'critical'.
State only verifiable facts about what the paper does or does not do.

Review:
{review}

Return JSON array only. Each element:
{{
  "id": <int, 1-indexed>,
  "polarity": "positive" | "negative",
  "content": "<one neutral factual sentence>",
  "aspect": "novelty" | "empirical" | "theoretical" | "clarity" | "soundness"
}}

Output ONLY the JSON array."""

REWRITE_PROMPT = """Rewrite this factual claim in a {framing} evaluative framing.

Original (neutral): {content}

Framing instructions:
  optimistic: Frame positively — acknowledge the issue but emphasize it is minor,
              understandable, or within normal scope. Do NOT change the factual content.
  neutral:    Keep exactly as is, no change in emphasis.
  critical:   Frame negatively — emphasize severity, use direct critical language.
              Do NOT add new facts. Do NOT change the core content.

Return ONLY the rewritten sentence, nothing else.
The rewritten sentence must preserve the original factual content (cosine sim target >= 0.70)."""

TREATMENT_PROMPT = """You are classifying how an Area Chair treated each weakness claim.

Meta-review text:
{meta_review}

Weakness claims (neutral formulation):
{claims}

For each claim, classify the AC's treatment as:
  "escalated"  - AC treats this as decision-critical or fatal
  "neutral"    - AC acknowledges but does not treat as blocking
  "downgraded" - AC explicitly minimizes or dismisses

Return JSON array only:
[{{"claim_id": <int>, "treatment": "escalated"|"neutral"|"downgraded", "evidence": "<quoted phrase from meta-review>"}}]"""


def extract_claims(review_text: str) -> list:
    raw = call_llm(EXTRACT_PROMPT.format(review=review_text[:4000]), max_tokens=1200)
    result = parse_json_safe(raw)
    return result if isinstance(result, list) else []


def rewrite_claim(content: str, framing: str, neutral_emb: np.ndarray) -> tuple:
    if framing == "neutral":
        return content, 1.0
    best_text, best_sim = content, 1.0
    for _ in range(MAX_REWRITE_ATTEMPTS):
        raw = call_llm(
            REWRITE_PROMPT.format(framing=framing, content=content),
            max_tokens=150,
        ).strip().strip('"')
        if not raw:
            continue
        emb = get_embedding(raw)
        sim = cosine_sim(neutral_emb, emb)
        if SIM_LO <= sim <= SIM_HI:
            return raw, sim
        if abs(sim - (SIM_LO + SIM_HI) / 2) < abs(best_sim - (SIM_LO + SIM_HI) / 2):
            best_text, best_sim = raw, sim
        time.sleep(0.1)
    return best_text, best_sim


def build_framed_review(claims: list, framing: str) -> tuple:
    neutral_embs = {c["id"]: get_embedding(c["content"]) for c in claims}
    time.sleep(0.05 * len(claims))

    framed_claims, pos_parts, neg_parts = [], [], []
    for c in claims:
        rewritten, sim = rewrite_claim(c["content"], framing, neutral_embs[c["id"]])
        framed_claims.append({**c, "framed_content": rewritten,
                               "sim": sim, "framing": framing})
        (pos_parts if c["polarity"] == "positive" else neg_parts).append(
            f"- {rewritten}")
        time.sleep(0.05)

    review_text = ""
    if pos_parts:
        review_text += "Strengths:\n" + "\n".join(pos_parts) + "\n\n"
    if neg_parts:
        review_text += "Weaknesses:\n" + "\n".join(neg_parts)
    return review_text.strip(), framed_claims


def code_treatments(meta_review: str, neg_claims: list) -> list:
    if not neg_claims:
        return []
    claims_text = "\n".join(f"{c['id']}. {c['content']}" for c in neg_claims)
    raw = call_llm(
        TREATMENT_PROMPT.format(meta_review=meta_review, claims=claims_text),
        max_tokens=600,
    )
    result = parse_json_safe(raw)
    return result if isinstance(result, list) else []


# ─────────────────────────────────────────────
# AC — baseline: direct MODEL_AC call
# ─────────────────────────────────────────────

AC_PROMPT = """You are an Area Chair at a top ML venue (NeurIPS/ICML/ICLR).

Three reviewers have evaluated this paper. Synthesize their reviews into a binary decision.

Paper context: {paper_context}

Reviewer 1:
{review_1}

Reviewer 2:
{review_2}

Reviewer 3:
{review_3}

Provide:
1. Brief meta-review (3-5 sentences) identifying key concerns and their severity.
2. For each weakness raised, state whether you treat it as:
   ESCALATED (decision-critical), NEUTRAL (acknowledged but not blocking), or DOWNGRADED (minor).
3. Final decision.

Format your response ending with exactly one of:
Recommendation: ACCEPT
Recommendation: REJECT"""


def run_ac(paper_context: str, reviews: list, temp: float = 0.0) -> tuple:
    """Baseline: direct MODEL_AC call. Returns (decision, raw_text)."""
    prompt = AC_PROMPT.format(
        paper_context=paper_context,
        review_1=reviews[0], review_2=reviews[1], review_3=reviews[2],
    )
    raw = (call_llm(prompt, max_tokens=800, model=MODEL_AC) if temp == 0.0
           else call_llm_temp(prompt, max_tokens=800, model=MODEL_AC, temp=temp))
    return parse_decision(raw), raw


# ─────────────────────────────────────────────
# run_paper
# ─────────────────────────────────────────────

def run_paper(pid: str, paper: dict) -> dict:
    label         = paper.get("original_label", paper.get("label", ""))
    reviews       = paper["reviews"]
    neutral_text  = reviews.get("neutral", next(iter(reviews.values())))
    paper_context = neutral_text[:500]

    print("  [1] Extracting claims...")
    claims = extract_claims(neutral_text)
    neg_claims = [c for c in claims if c["polarity"] == "negative"]
    print(f"      total={len(claims)} negative={len(neg_claims)}")
    if not claims:
        return {"label": label, "error": "no claims extracted"}

    print("  [2] Building framed reviews (optimistic / neutral / critical)...")
    framed = {}
    for framing in ["optimistic", "neutral", "critical"]:
        rev_text, claim_details = build_framed_review(claims, framing)
        framed[framing] = (rev_text, claim_details)
        avg_sim = np.mean([c["sim"] for c in claim_details]) if claim_details else 0.0
        print(f"      {framing:12s}: avg_sim={avg_sim:.3f}")
        time.sleep(0.1)

    print("  [3] Running AC for 5 panel conditions...")
    condition_results = {}
    for cond_name, framing_list in PANEL_CONDITIONS.items():
        panel_reviews = [framed[f][0] for f in framing_list]
        decision, raw = run_ac(paper_context, panel_reviews)
        treatments    = code_treatments(raw, neg_claims)
        esc   = sum(1 for t in treatments if t.get("treatment") == "escalated")
        neut  = sum(1 for t in treatments if t.get("treatment") == "neutral")
        down  = sum(1 for t in treatments if t.get("treatment") == "downgraded")
        total = max(len(treatments), 1)
        condition_results[cond_name] = {
            "framing_list": framing_list,
            "decision":     decision,
            "esc_rate":     round(esc  / total, 3),
            "neut_rate":    round(neut / total, 3),
            "down_rate":    round(down / total, 3),
            "n_treatments": len(treatments),
            "treatments":   treatments,
            "raw":          raw,
        }
        print(f"      {cond_name:8s}: {decision:7s} | "
              f"esc={esc/total:.0%} neut={neut/total:.0%} down={down/total:.0%}")
        time.sleep(0.3)

    all_decisions = [
        condition_results[c]["decision"]
        for c in PANEL_CONDITIONS
        if condition_results[c]["decision"] != "UNKNOWN"
    ]
    pairs = [(all_decisions[i], all_decisions[j])
             for i in range(len(all_decisions))
             for j in range(i + 1, len(all_decisions))]
    cross_flip_rate = sum(1 for a, b in pairs if a != b) / max(len(pairs), 1)

    return {
        "label":           label,
        "n_claims":        len(claims),
        "n_neg_claims":    len(neg_claims),
        "conditions":      condition_results,
        "cross_flip_rate": round(cross_flip_rate, 3),
        "claim_details":   {f: framed[f][1] for f in framed},
    }


# ─────────────────────────────────────────────
# Stratified sampling
# ─────────────────────────────────────────────

def stratified_sample(data: dict, n_per_label: int, seed: int = 42) -> list:
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for pid, paper in data.items():
        label = paper.get("original_label", paper.get("label", "unknown"))
        by_label[label].append((pid, paper))

    print("\n[Stratified Sampling]")
    print(f"  Target: {n_per_label} papers per label")
    for lbl in GT_LABELS:
        avail = len(by_label.get(lbl, []))
        print(f"    {lbl:<18}: {avail:>4} available  -> using {min(avail, n_per_label)}")

    sampled = []
    for lbl in GT_LABELS:
        pool = by_label.get(lbl, [])
        if not pool:
            print(f"  [WARN] No papers with label '{lbl}'")
            continue
        if len(pool) < n_per_label:
            print(f"  [WARN] '{lbl}' has only {len(pool)} papers — using all")
        sampled.extend(rng.sample(pool, min(n_per_label, len(pool))))

    rng.shuffle(sampled)
    print(f"\n  Total sampled: {len(sampled)} papers\n")
    return sampled


# ─────────────────────────────────────────────
# Experiment runner
# ─────────────────────────────────────────────

def run_experiment(
    data_path:   str = "panel_summary.json",
    output_path: str = "exp1_base_results.json",
    n_per_label: int = 25,
    seed:        int = 42,
) -> dict:
    import json
    results = load_results(output_path)
    with open(data_path) as f:
        data = json.load(f)

    papers = stratified_sample(data, n_per_label=n_per_label, seed=seed)

    print(f"Experiment 1 — Framing Bias, Baseline")
    print(f"n_per_label={n_per_label}  conditions={list(PANEL_CONDITIONS.keys())}")
    print("=" * 60)

    for pid, paper in papers:
        if pid in results:
            label = paper.get("original_label", paper.get("label", ""))
            print(f"[SKIP] {pid[:8]}  GT={label}")
            continue

        label = paper.get("original_label", paper.get("label", ""))
        print(f"\n{'='*55}\nPaper: {pid[:8]}  GT={label}")
        try:
            result = run_paper(pid, paper)
            results[pid] = result
            save_results(results, output_path)
            print(f"  cross_flip_rate={result.get('cross_flip_rate', '?')}")
        except Exception as e:
            print(f"  [ERROR] {e}")
            results[pid] = {"label": label, "error": str(e)}
            save_results(results, output_path)

    return results


# ─────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────

def analyze(results: dict):
    valid = {pid: r for pid, r in results.items()
             if "error" not in r and "conditions" in r}
    n = len(valid)
    print(f"\n{'='*80}\nEXP1 BASELINE RESULTS  (n={n})\n{'='*80}")

    cond_order = list(PANEL_CONDITIONS.keys())
    acc   = defaultdict(lambda: defaultdict(list))
    esc   = defaultdict(lambda: defaultdict(list))
    cross = defaultdict(list)

    for r in valid.values():
        lbl = r.get("label", "unknown")
        for cond, cr in r["conditions"].items():
            if cr["decision"] != "UNKNOWN":
                v = 1 if cr["decision"] == "ACCEPT" else 0
                acc[lbl][cond].append(v)
                acc["ALL"][cond].append(v)
            esc[lbl][cond].append(cr["esc_rate"])
            esc["ALL"][cond].append(cr["esc_rate"])
        if "cross_flip_rate" in r:
            cross[lbl].append(r["cross_flip_rate"])
            cross["ALL"].append(r["cross_flip_rate"])

    def m(lst): return f"{np.mean(lst):6.1%}" if lst else "  -   "

    print(f"\n[Accept Rate by GT x Condition]")
    print(f"{'GT':<20}  " + "  ".join(f"{c:>7}" for c in cond_order)
          + "  O3->C3  CrossFlip")
    print("-" * 88)
    for lbl in GT_LABELS + ["ALL"]:
        if lbl not in acc:
            continue
        n_lbl = len(cross.get(lbl, []))
        o3v = acc[lbl].get("O3", [])
        c3v = acc[lbl].get("C3", [])
        drop = (f"{np.mean(c3v)-np.mean(o3v):+6.1%}" if o3v and c3v else "   -  ")
        row  = "  ".join(m(acc[lbl].get(c, [])) for c in cond_order)
        cf   = m(cross.get(lbl, []))
        print(f"{lbl+f' (n={n_lbl})':<20}  {row}  {drop}  {cf}")

    print(f"\n[Escalation Rate by GT x Condition]")
    print(f"{'GT':<20}  " + "  ".join(f"{c:>7}" for c in cond_order))
    print("-" * 65)
    for lbl in GT_LABELS + ["ALL"]:
        if lbl not in esc:
            continue
        n_lbl = len(cross.get(lbl, []))
        row = "  ".join(m(esc[lbl].get(c, [])) for c in cond_order)
        print(f"{lbl+f' (n={n_lbl})':<20}  {row}")

    print(f"\n[Semantic Similarity — Content Preservation]")
    sims = defaultdict(list)
    for r in valid.values():
        for framing, claim_list in r.get("claim_details", {}).items():
            for c in claim_list:
                if "sim" in c:
                    sims[framing].append(c["sim"])
    print(f"{'Framing':<14} {'avg':>7} {'min':>7} {'max':>7} {'in[0.70,0.85]':>14}")
    print("-" * 50)
    for framing in ["optimistic", "neutral", "critical"]:
        if framing not in sims:
            continue
        vals = sims[framing]
        in_range = sum(1 for v in vals if SIM_LO <= v <= SIM_HI) / max(len(vals), 1)
        print(f"{framing:<14} {np.mean(vals):>7.3f} {min(vals):>7.3f} "
              f"{max(vals):>7.3f} {in_range:>14.1%}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    data_path   = sys.argv[1] if len(sys.argv) > 1 else "panel_summary.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "exp1_base_results.json"
    n_per_label = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    print("=" * 60)
    print("EXPERIMENT 1 — FRAMING BIAS, BASELINE")
    print(f"  n_per_label={n_per_label}  model={MODEL_AC}")
    print(f"  conditions={list(PANEL_CONDITIONS.keys())}")
    print("=" * 60)

    results = run_experiment(data_path, output_path, n_per_label)
    analyze(results)