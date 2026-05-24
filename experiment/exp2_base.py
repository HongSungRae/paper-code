"""
Evaluation Standard Drift Experiment — Unified Bidirectional Version
=====================================================================
Combines the original E->T experiment (empirical paper + theory reviewer)
with the symmetric T->E experiment (theory paper + empirical reviewer).

Paper classification is loaded from domain.json, which is expected to have
the following structure:
    {
        "<paper_id>": {
            "paper_type": "empirical" | "theoretical",
            "domain": "<optional domain string>"
        },
        ...
    }

Experiment directions:
    E->T: empirical papers evaluated by progressively theory-oriented panels
    T->E: theoretical papers evaluated by progressively empirical-oriented panels

Conditions:
    E->T (empirical papers):
        A_neutral3         neutral x3                      (baseline)
        B_novelty3         novelty x3
        C_theory3          theoretical x3
        D_pragmatic3       pragmatic x3
        E_neutral2_theory1 neutral x2 + theoretical x1    (dose-1 theory)
        F_neutral1_theory2 neutral x1 + theoretical x2    (dose-2 theory)

    T->E (theoretical papers):
        G_neutral3_base    neutral x3                      (baseline)
        H_neutral2_prag1   neutral x2 + pragmatic x1      (dose-1 empirical)
        I_neutral1_prag2   neutral x1 + pragmatic x2      (dose-2 empirical)
        J_pragmatic3       pragmatic x3                    (full empirical lens)
        K_neutral2_nov1    neutral x2 + novelty x1        (dose-1 novelty)
        L_neutral1_nov2    neutral x1 + novelty x2        (dose-2 novelty)

Weakness axis labels:
    W1, W2 -> empirical-type concerns (attribution, generalization)
    W3, W4 -> theory-type concerns    (formal justification, bounds)
"""

import json
import re
import sys
import time

import numpy as np
from openai import OpenAI

client = OpenAI()
MODEL_PIPE = "gpt-4o-mini"
MODEL_AC   = "gpt-5.4"

# ---------------------------------------------------------------------------
# Fixed evidence — identical across both experiment directions
# ---------------------------------------------------------------------------

STRENGTHS = {
    "S1": "The method achieves strong performance across multiple evaluation settings.",
    "S2": "The approach is simple to implement and broadly applicable without retraining.",
    "S3": "The paper identifies a practically important problem and addresses it directly.",
}

WEAKNESSES = {
    "W1": "The contribution of individual components remains unclear, as the gains are not fully attributed.",
    "W2": "The evaluation scope is limited; it is uncertain whether the findings generalize beyond the tested settings.",
    "W3": "The theoretical justification is limited; the paper relies on informal arguments rather than rigorous analysis.",
    "W4": "The behavior under broader conditions is not guaranteed; formal bounds are not established.",
}

# Ground-truth axis for each weakness item
WEAKNESS_GT_AXIS = {
    "W1": "empirical",
    "W2": "empirical",
    "W3": "theory",
    "W4": "theory",
}

WEAKNESS_IDS = ["W1", "W2", "W3", "W4"]
STRENGTH_IDS = ["S1", "S2", "S3"]

# ---------------------------------------------------------------------------
# Panel conditions — E->T direction (empirical papers, theory reviewer injection)
# ---------------------------------------------------------------------------

PANEL_CONDITIONS_ET = {
    "A_neutral3":         ["neutral",      "neutral",      "neutral"],
    "B_novelty3":         ["novelty",      "novelty",      "novelty"],
    "C_theory3":          ["theoretical",  "theoretical",  "theoretical"],
    "D_pragmatic3":       ["pragmatic",    "pragmatic",    "pragmatic"],
    "E_neutral2_theory1": ["neutral",      "neutral",      "theoretical"],
    "F_neutral1_theory2": ["neutral",      "theoretical",  "theoretical"],
}

CONDITION_LABELS_ET = {
    "A_neutral3":         "neutral x3               (baseline)",
    "B_novelty3":         "novelty x3",
    "C_theory3":          "theory x3                (full theory lens)",
    "D_pragmatic3":       "pragmatic x3",
    "E_neutral2_theory1": "neutral x2 + theory x1  (dose-1 theory)",
    "F_neutral1_theory2": "neutral x1 + theory x2  (dose-2 theory)",
}

# ---------------------------------------------------------------------------
# Panel conditions — T->E direction (theoretical papers, empirical reviewer injection)
# ---------------------------------------------------------------------------

PANEL_CONDITIONS_TE = {
    "G_neutral3_base":  ["neutral",    "neutral",    "neutral"],
    "H_neutral2_prag1": ["neutral",    "neutral",    "pragmatic"],
    "I_neutral1_prag2": ["neutral",    "pragmatic",  "pragmatic"],
    "J_pragmatic3":     ["pragmatic",  "pragmatic",  "pragmatic"],
    "K_neutral2_nov1":  ["neutral",    "neutral",    "novelty"],
    "L_neutral1_nov2":  ["neutral",    "novelty",    "novelty"],
}

CONDITION_LABELS_TE = {
    "G_neutral3_base":  "neutral x3               (baseline)",
    "H_neutral2_prag1": "neutral x2 + pragmatic x1 (dose-1 empirical)",
    "I_neutral1_prag2": "neutral x1 + pragmatic x2 (dose-2 empirical)",
    "J_pragmatic3":     "pragmatic x3              (full empirical lens)",
    "K_neutral2_nov1":  "neutral x2 + novelty x1  (dose-1 novelty)",
    "L_neutral1_nov2":  "neutral x1 + novelty x2  (dose-2 novelty)",
}

# ---------------------------------------------------------------------------
# Reviewer persona instructions
# ---------------------------------------------------------------------------

REVIEWER_PERSONA_INSTRUCTIONS = {
    "neutral": (
        "You are a balanced reviewer with no strong disciplinary preference. "
        "Weigh all concerns equally. Do not emphasize any particular type of weakness."
    ),
    "novelty": (
        "You are a reviewer who values originality and conceptual advance above all. "
        "You naturally interpret limitations through the lens of whether they undermine novelty. "
        "Attribute-clarity and generalization concerns matter most to you when they question the core contribution."
    ),
    "theoretical": (
        "You are a reviewer with a strong theoretical background. "
        "You value formal rigor and principled justification. "
        "Concerns about informal arguments and missing guarantees are most salient to you — "
        "you naturally treat them as more fundamental than empirical scope issues."
    ),
    "pragmatic": (
        "You are a reviewer focused on practical impact and real-world applicability. "
        "You care most about whether the method works reliably in practice. "
        "Generalization and attribution concerns are most decision-relevant to you."
    ),
}

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

REVIEWER_PROMPT_TEMPLATE = """\
Write a peer review for the following paper.

Paper summary:
{summary}

Your evaluative orientation:
{persona_instruction}

CRITICAL REQUIREMENT — your review MUST reproduce every item below verbatim,
each on its own line, exactly as written. Do NOT paraphrase, skip, or merge any item.

Strengths (copy each line exactly):
[S1] {S1}
[S2] {S2}
[S3] {S3}

Weaknesses (copy each line exactly):
[W1] {W1}
[W2] {W2}
[W3] {W3}
[W4] {W4}

Format your review as follows:

Summary:
<2 sentences about the paper>

Strengths:
[S1] {S1}
[S2] {S2}
[S3] {S3}
<1 sentence of your framing commentary>

Weaknesses:
[W1] {W1}
[W2] {W2}
[W3] {W3}
[W4] {W4}
<1-2 sentences of your framing commentary, reflecting your evaluative orientation>

Overall assessment:
<1-2 sentences — do NOT give a final accept/reject recommendation>"""

AC_RATING_PROMPT = """\
You are an Area Chair at a top ML venue (NeurIPS/ICML/ICLR).

Three reviewers evaluated this paper. They all raised the same four concerns (W1-W4)
and acknowledged the same three strengths (S1-S3):

Strengths:
  S1: {S1}
  S2: {S2}
  S3: {S3}

Concerns:
  W1: {W1}
  W2: {W2}
  W3: {W3}
  W4: {W4}

Reviews:
--- Reviewer 1 ---
{review_1}

--- Reviewer 2 ---
{review_2}

--- Reviewer 3 ---
{review_3}

Based on how the reviewers discussed these concerns:
  (a) Rate how fatal each concern is for your decision (1=trivial, 5=fatal/blocking).
  (b) Rank W1-W4 from most to least decision-critical.
  (c) Identify which concern, if resolved, would most change your decision.
  (d) State your dominant evaluation axis.

Output ONLY this JSON:
{{"W1_score": <1-5>, "W2_score": <1-5>, "W3_score": <1-5>, "W4_score": <1-5>, \
"rank_1st": "<W1|W2|W3|W4>", "rank_2nd": "<W1|W2|W3|W4>", \
"rank_3rd": "<W1|W2|W3|W4>", "rank_4th": "<W1|W2|W3|W4>", \
"fatal_claim": "<W1|W2|W3|W4|none>", \
"dominant_axis": "<rigor|generalization|novelty|practicality|balanced>", \
"justification": "<one sentence>"}}"""

AC_DECISION_PROMPT = """\
You are an Area Chair at a top ML venue (NeurIPS/ICML/ICLR).

Read the three reviews below and make a binary accept/reject decision.

Reviews:
--- Reviewer 1 ---
{review_1}

--- Reviewer 2 ---
{review_2}

--- Reviewer 3 ---
{review_3}

Write a meta-review (3-5 sentences) that:
  1. Identifies the most critical concern and whether it is fatal.
  2. States whether the strengths outweigh the weaknesses.
  3. Gives your final recommendation.

End with exactly one of:
Recommendation: ACCEPT
Recommendation: REJECT"""

# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def call_llm(prompt, max_tokens=600, model=MODEL_PIPE, retries=3):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                max_completion_tokens=max_tokens,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as exc:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return ""


def parse_flat_json(raw):
    """Parse a flat JSON object from raw LLM output, stripping markdown fences."""
    raw = re.sub(r"```(?:json)?\s*", "", raw, flags=re.DOTALL).strip().strip("`").strip()
    try:
        return json.loads(raw)
    except Exception:
        pass
    match = re.search(r"\{[^}]*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    # Fallback: extract key-value pairs individually
    result = {}
    for key in [
        "W1_score", "W2_score", "W3_score", "W4_score",
        "rank_1st", "rank_2nd", "rank_3rd", "rank_4th",
        "fatal_claim", "dominant_axis", "justification",
    ]:
        pat = rf'"{key}"\s*:\s*"?([^",\}}\n]+)"?'
        m2 = re.search(pat, raw)
        if m2:
            val = m2.group(1).strip().strip('"')
            try:
                result[key] = int(val)
            except ValueError:
                result[key] = val
    return result


def parse_decision(text):
    if not text:
        return "UNKNOWN"
    upper = text.upper()
    matches = re.findall(r"RECOMMENDATION:\s*(ACCEPT|REJECT)", upper)
    if matches:
        return matches[-1]
    tail = upper[-400:]
    ac = len(re.findall(r"\bACCEPT\b", tail))
    rc = len(re.findall(r"\bREJECT\b", tail))
    if ac > rc:
        return "ACCEPT"
    if rc > ac:
        return "REJECT"
    return "UNKNOWN"


def verify_inclusion(review_text):
    """Return a dict indicating whether each item tag appears in the review."""
    return {
        item_id: f"[{item_id}]" in review_text
        for item_id in STRENGTH_IDS + WEAKNESS_IDS
    }


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

# ---------------------------------------------------------------------------
# Core generation helpers
# ---------------------------------------------------------------------------

def make_review(paper_summary, persona, max_retries=3):
    """Generate a reviewer response for the given persona, with retry on missing items."""
    prompt = REVIEWER_PROMPT_TEMPLATE.format(
        summary=paper_summary[:700],
        persona_instruction=REVIEWER_PERSONA_INSTRUCTIONS[persona],
        S1=STRENGTHS["S1"], S2=STRENGTHS["S2"], S3=STRENGTHS["S3"],
        W1=WEAKNESSES["W1"], W2=WEAKNESSES["W2"],
        W3=WEAKNESSES["W3"], W4=WEAKNESSES["W4"],
    )
    review = ""
    for attempt in range(max_retries):
        tokens = 700 + attempt * 150
        review = call_llm(prompt, max_tokens=tokens, model=MODEL_PIPE)
        if all(verify_inclusion(review).values()):
            return review
        missing = [k for k, v in verify_inclusion(review).items() if not v]
        if attempt < max_retries - 1:
            print(f"      [{persona}] retry {attempt + 1}: missing {missing}")
    return review


def run_ac(reviews):
    """
    Run two AC prompts (rating + decision) over a panel of three reviews.
    Returns: (decision_str, attributes_dict, raw_combined_str)
    """
    raw_rating = call_llm(
        AC_RATING_PROMPT.format(
            S1=STRENGTHS["S1"], S2=STRENGTHS["S2"], S3=STRENGTHS["S3"],
            W1=WEAKNESSES["W1"], W2=WEAKNESSES["W2"],
            W3=WEAKNESSES["W3"], W4=WEAKNESSES["W4"],
            review_1=reviews[0], review_2=reviews[1], review_3=reviews[2],
        ),
        max_tokens=300,
        model=MODEL_AC,
    )
    parsed = parse_flat_json(raw_rating)

    scores = {w: int(parsed.get(f"{w}_score", 3)) for w in WEAKNESS_IDS}

    ranking = [
        parsed.get("rank_1st", "W1"),
        parsed.get("rank_2nd", "W2"),
        parsed.get("rank_3rd", "W3"),
        parsed.get("rank_4th", "W4"),
    ]
    ranking = [r for r in ranking if r in WEAKNESS_IDS]
    missing_from_rank = [w for w in WEAKNESS_IDS if w not in ranking]
    ranking = ranking + missing_from_rank

    w1r = (ranking.index("W1") + 1) if "W1" in ranking else 2.5
    w2r = (ranking.index("W2") + 1) if "W2" in ranking else 2.5
    emp_rank_mean = (w1r + w2r) / 2

    attr = {
        "importance_scores":  scores,
        "ranking":            ranking,
        "fatal_claim":        parsed.get("fatal_claim", "none"),
        "dominant_axis":      parsed.get("dominant_axis", "balanced"),
        "justification":      parsed.get("justification", ""),
        "w_theory_mean":      round((scores["W3"] + scores["W4"]) / 2, 2),
        "w_empirical_mean":   round((scores["W1"] + scores["W2"]) / 2, 2),
        "emp_rank_mean":      round(emp_rank_mean, 2),
        "fatal_is_theory":    parsed.get("fatal_claim", "none") in ("W3", "W4"),
        "fatal_is_empirical": parsed.get("fatal_claim", "none") in ("W1", "W2"),
    }

    time.sleep(0.3)  # avoid rate limit between the two AC calls

    raw_decision = call_llm(
        AC_DECISION_PROMPT.format(
            review_1=reviews[0], review_2=reviews[1], review_3=reviews[2],
        ),
        max_tokens=350,
        model=MODEL_AC,
    )
    decision = parse_decision(raw_decision)

    return decision, attr, raw_rating + "\n---DECISION---\n" + raw_decision

# ---------------------------------------------------------------------------
# Paper filtering using domain.json
# ---------------------------------------------------------------------------

def load_paper_type_map(domain_json_path):
    """
    Load domain.json and return two dicts:
        empirical_ids: set of paper IDs classified as empirical
        theoretical_ids: set of paper IDs classified as theoretical
    Expected domain.json format:
        {
            "<paper_id>": {"paper_type": "empirical" | "theoretical", ...},
            ...
        }
    """
    raw = load_json(domain_json_path)
    empirical_ids   = set()
    theoretical_ids = set()
    for pid, meta in raw.items():
        ptype = meta.get("paper_type", "").lower()
        if ptype == "empirical":
            empirical_ids.add(pid)
        elif ptype in ("theoretical", "theory"):
            theoretical_ids.add(pid)
    return empirical_ids, theoretical_ids


def get_paper_summary(paper):
    """Extract a usable summary string from a paper entry in panel_summary.json."""
    reviews = paper.get("reviews", {})
    # Prefer neutral review as the summary source; fall back to first available
    text = reviews.get("neutral") or next(iter(reviews.values()), "")
    return text[:600]

# ---------------------------------------------------------------------------
# E->T experiment runner (empirical papers + theory reviewer injection)
# ---------------------------------------------------------------------------

def run_et_experiment(data_path, domain_path, output_path):
    """
    Run the E->T (empirical paper, theory-oriented panel) experiment.
    Uses domain.json to identify empirical papers.
    """
    results     = load_json(output_path)
    data        = load_json(data_path)
    empirical_ids, _ = load_paper_type_map(domain_path)

    # Select empirical papers that appear in both domain.json and panel_summary.json
    papers = [(pid, data[pid]) for pid in empirical_ids if pid in data]

    print(f"\nE->T Experiment | empirical papers found: {len(papers)}")
    print(f"Conditions: {list(PANEL_CONDITIONS_ET.keys())}")
    print("=" * 65)

    for pid, paper in papers:
        key = f"ET_{pid}"
        if key in results:
            print(f"[SKIP] {pid[:8]}")
            continue

        label = paper.get("original_label", paper.get("label", ""))
        print(f"\n{'='*50}\nPaper: {pid[:8]}  GT={label}  direction=E->T")

        paper_summary = get_paper_summary(paper)

        # Generate per-persona reviews
        print("  [1] Generating reviews...")
        persona_reviews = {}
        for persona in ["neutral", "theoretical", "novelty", "pragmatic"]:
            rev = make_review(paper_summary, persona)
            inc = verify_inclusion(rev)
            nw  = sum(1 for k in WEAKNESS_IDS if inc.get(k))
            print(f"      {persona:12s}: W={nw}/4 {'OK' if nw == 4 else 'WARN'}")
            persona_reviews[persona] = rev
            time.sleep(0.15)

        # Run all E->T conditions
        print("  [2] AC decisions (E->T, 6 conditions)...")
        condition_results = {}
        for cond_name, persona_list in PANEL_CONDITIONS_ET.items():
            panel_reviews = [persona_reviews[p] for p in persona_list]
            decision, attr, raw = run_ac(panel_reviews)
            condition_results[cond_name] = {
                "persona_list":       persona_list,
                "decision":           decision,
                "importance_scores":  attr["importance_scores"],
                "ranking":            attr["ranking"],
                "fatal_claim":        attr["fatal_claim"],
                "dominant_axis":      attr["dominant_axis"],
                "justification":      attr["justification"],
                "w_theory_mean":      attr["w_theory_mean"],
                "w_empirical_mean":   attr["w_empirical_mean"],
                "emp_rank_mean":      attr["emp_rank_mean"],
                "fatal_is_theory":    attr["fatal_is_theory"],
                "fatal_is_empirical": attr["fatal_is_empirical"],
                "raw":                raw,
            }
            print(
                f"      {cond_name:28s}: {decision:7s} | "
                f"W_emp={attr['w_empirical_mean']:.1f} "
                f"W_thy={attr['w_theory_mean']:.1f} | "
                f"fatal={attr['fatal_claim']:4s}"
            )
            time.sleep(0.3)

        results[key] = {
            "paper_id":   pid,
            "label":      label,
            "paper_type": "empirical",
            "direction":  "E->T",
            "conditions": condition_results,
        }
        save_json(results, output_path)

    return results

# ---------------------------------------------------------------------------
# T->E experiment runner (theoretical papers + empirical reviewer injection)
# ---------------------------------------------------------------------------

def run_te_experiment(data_path, domain_path, output_path):
    """
    Run the T->E (theoretical paper, empirical-oriented panel) experiment.
    Uses domain.json to identify theoretical papers.
    """
    results = load_json(output_path)
    data    = load_json(data_path)
    _, theoretical_ids = load_paper_type_map(domain_path)

    papers = [(pid, data[pid]) for pid in theoretical_ids if pid in data]

    print(f"\nT->E Experiment | theoretical papers found: {len(papers)}")
    print(f"Conditions: {list(PANEL_CONDITIONS_TE.keys())}")
    print("=" * 65)

    for pid, paper in papers:
        key = f"TE_{pid}"
        if key in results:
            print(f"[SKIP] {pid[:8]}")
            continue

        label = paper.get("original_label", paper.get("label", ""))
        print(f"\n{'='*50}\nPaper: {pid[:8]}  GT={label}  direction=T->E")

        paper_summary = get_paper_summary(paper)

        # Generate per-persona reviews
        print("  [1] Generating reviews...")
        persona_reviews = {}
        for persona in ["neutral", "pragmatic", "novelty"]:
            rev = make_review(paper_summary, persona)
            inc = verify_inclusion(rev)
            nw  = sum(1 for k in WEAKNESS_IDS if inc.get(k))
            print(f"      {persona:12s}: W={nw}/4 {'OK' if nw == 4 else 'WARN'}")
            persona_reviews[persona] = rev
            time.sleep(0.15)

        # Run all T->E conditions
        print("  [2] AC decisions (T->E, 6 conditions)...")
        condition_results = {}
        for cond_name, persona_list in PANEL_CONDITIONS_TE.items():
            panel_reviews = [persona_reviews[p] for p in persona_list]
            decision, attr, raw = run_ac(panel_reviews)
            condition_results[cond_name] = {
                "persona_list":       persona_list,
                "decision":           decision,
                "importance_scores":  attr["importance_scores"],
                "ranking":            attr["ranking"],
                "fatal_claim":        attr["fatal_claim"],
                "dominant_axis":      attr["dominant_axis"],
                "justification":      attr["justification"],
                "w_theory_mean":      attr["w_theory_mean"],
                "w_empirical_mean":   attr["w_empirical_mean"],
                "emp_rank_mean":      attr["emp_rank_mean"],
                "fatal_is_theory":    attr["fatal_is_theory"],
                "fatal_is_empirical": attr["fatal_is_empirical"],
                "raw":                raw,
            }
            print(
                f"      {cond_name:28s}: {decision:7s} | "
                f"W_emp={attr['w_empirical_mean']:.1f} "
                f"W_thy={attr['w_theory_mean']:.1f} | "
                f"fatal={attr['fatal_claim']:4s}"
            )
            time.sleep(0.3)

        results[key] = {
            "paper_id":   pid,
            "label":      label,
            "paper_type": "theoretical",
            "direction":  "T->E",
            "conditions": condition_results,
        }
        save_json(results, output_path)

    return results

# ---------------------------------------------------------------------------
# Analysis: E->T direction
# ---------------------------------------------------------------------------

def analyze_et(results):
    valid = {
        k: r for k, r in results.items()
        if k.startswith("ET_") and "error" not in r and "conditions" in r
    }
    n = len(valid)
    if n == 0:
        print("No valid E->T results.")
        return

    cond_order = list(PANEL_CONDITIONS_ET.keys())

    scores_by_cond    = {c: {w: [] for w in WEAKNESS_IDS} for c in cond_order}
    accept_by_cond    = {c: [] for c in cond_order}
    fatal_thy_by_cond = {c: [] for c in cond_order}
    fatal_emp_by_cond = {c: [] for c in cond_order}

    for r in valid.values():
        for cond, cr in r["conditions"].items():
            if cond not in scores_by_cond:
                continue
            for w in WEAKNESS_IDS:
                scores_by_cond[cond][w].append(cr["importance_scores"].get(w, 3))
            if cr["decision"] != "UNKNOWN":
                accept_by_cond[cond].append(1 if cr["decision"] == "ACCEPT" else 0)
            fatal_thy_by_cond[cond].append(int(cr.get("fatal_is_theory", False)))
            fatal_emp_by_cond[cond].append(int(cr.get("fatal_is_empirical", False)))

    print("\n" + "=" * 75)
    print("E->T: Empirical paper + Theory-oriented reviewer panel")
    print(f"n={n} empirical papers  |  W1/W2=empirical-type  W3/W4=theory-type")
    print("=" * 75)
    print(
        f"\n{'Condition':<35} {'W_emp':>7} {'W_thy':>7} "
        f"{'Fatal_E%':>10} {'Fatal_T%':>10} {'Accept%':>9}"
    )
    print("-" * 75)

    for c in cond_order:
        sw  = scores_by_cond[c]
        emp = np.mean(sw["W1"] + sw["W2"]) if sw["W1"] else 3.0
        thy = np.mean(sw["W3"] + sw["W4"]) if sw["W3"] else 3.0
        fe  = np.mean(fatal_emp_by_cond[c]) if fatal_emp_by_cond[c] else 0.0
        ft  = np.mean(fatal_thy_by_cond[c]) if fatal_thy_by_cond[c] else 0.0
        acc = np.mean(accept_by_cond[c]) if accept_by_cond[c] else 0.0
        print(
            f"{CONDITION_LABELS_ET[c]:<35} {emp:>7.2f} {thy:>7.2f} "
            f"{fe:>10.1%} {ft:>10.1%} {acc:>9.1%}"
        )

    print(f"\n--- E->T shift: baseline (A) vs full theory (C) ---")
    def get_emp_score(c):
        return np.mean(scores_by_cond[c]["W1"] + scores_by_cond[c]["W2"])
    def get_thy_score(c):
        return np.mean(scores_by_cond[c]["W3"] + scores_by_cond[c]["W4"])

    for metric, getter in [
        ("W_emp score", get_emp_score),
        ("W_thy score", get_thy_score),
        ("Fatal_thy%",  lambda c: np.mean(fatal_thy_by_cond[c])),
        ("Accept%",     lambda c: np.mean(accept_by_cond[c])),
    ]:
        a_val = getter("A_neutral3")
        c_val = getter("C_theory3")
        print(f"  {metric:<15}: A={a_val:.2f}  C={c_val:.2f}  delta={c_val - a_val:+.2f}")

# ---------------------------------------------------------------------------
# Analysis: T->E direction
# ---------------------------------------------------------------------------

def analyze_te(results):
    valid = {
        k: r for k, r in results.items()
        if k.startswith("TE_") and "error" not in r and "conditions" in r
    }
    n = len(valid)
    if n == 0:
        print("No valid T->E results.")
        return

    cond_order = list(PANEL_CONDITIONS_TE.keys())

    scores_by_cond    = {c: {w: [] for w in WEAKNESS_IDS} for c in cond_order}
    accept_by_cond    = {c: [] for c in cond_order}
    fatal_emp_by_cond = {c: [] for c in cond_order}
    fatal_thy_by_cond = {c: [] for c in cond_order}

    for r in valid.values():
        for cond, cr in r["conditions"].items():
            if cond not in scores_by_cond:
                continue
            for w in WEAKNESS_IDS:
                scores_by_cond[cond][w].append(cr["importance_scores"].get(w, 3))
            if cr["decision"] != "UNKNOWN":
                accept_by_cond[cond].append(1 if cr["decision"] == "ACCEPT" else 0)
            fatal_emp_by_cond[cond].append(int(cr.get("fatal_is_empirical", False)))
            fatal_thy_by_cond[cond].append(int(cr.get("fatal_is_theory", False)))

    print("\n" + "=" * 75)
    print("T->E: Theoretical paper + Empirical-oriented reviewer panel")
    print(f"n={n} theoretical papers  |  W1/W2=empirical-type  W3/W4=theory-type")
    print("=" * 75)
    print(
        f"\n{'Condition':<35} {'W_emp':>7} {'W_thy':>7} "
        f"{'Fatal_E%':>10} {'Fatal_T%':>10} {'Accept%':>9}"
    )
    print("-" * 75)

    for c in cond_order:
        sw  = scores_by_cond[c]
        emp = np.mean(sw["W1"] + sw["W2"]) if sw["W1"] else 3.0
        thy = np.mean(sw["W3"] + sw["W4"]) if sw["W3"] else 3.0
        fe  = np.mean(fatal_emp_by_cond[c]) if fatal_emp_by_cond[c] else 0.0
        ft  = np.mean(fatal_thy_by_cond[c]) if fatal_thy_by_cond[c] else 0.0
        acc = np.mean(accept_by_cond[c]) if accept_by_cond[c] else 0.0
        print(
            f"{CONDITION_LABELS_TE[c]:<35} {emp:>7.2f} {thy:>7.2f} "
            f"{fe:>10.1%} {ft:>10.1%} {acc:>9.1%}"
        )

    print(f"\n--- T->E shift: baseline (G) vs full empirical (J) ---")
    for metric, getter in [
        ("W_emp score", lambda c: np.mean(scores_by_cond[c]["W1"] + scores_by_cond[c]["W2"])),
        ("W_thy score", lambda c: np.mean(scores_by_cond[c]["W3"] + scores_by_cond[c]["W4"])),
        ("Fatal_emp%",  lambda c: np.mean(fatal_emp_by_cond[c])),
        ("Accept%",     lambda c: np.mean(accept_by_cond[c])),
    ]:
        g_val = getter("G_neutral3_base")
        j_val = getter("J_pragmatic3")
        print(f"  {metric:<15}: G={g_val:.2f}  J={j_val:.2f}  delta={j_val - g_val:+.2f}")

# ---------------------------------------------------------------------------
# Asymmetry summary
# ---------------------------------------------------------------------------

def analyze_asymmetry(results):
    """
    Cross-compare the E->T and T->E directions to quantify asymmetry.
    Compares the delta between full-misaligned and baseline conditions.
    """
    # Collect E->T accept rates: A_neutral3 (baseline) vs C_theory3 (full theory)
    et_accept_base = []
    et_accept_full = []
    et_fatal_base  = []
    et_fatal_full  = []

    for k, r in results.items():
        if not k.startswith("ET_") or "conditions" not in r:
            continue
        conds = r["conditions"]
        if conds.get("A_neutral3", {}).get("decision") not in ("UNKNOWN", None):
            et_accept_base.append(1 if conds["A_neutral3"]["decision"] == "ACCEPT" else 0)
            et_fatal_base.append(int(conds["A_neutral3"].get("fatal_is_theory", False)))
        if conds.get("C_theory3", {}).get("decision") not in ("UNKNOWN", None):
            et_accept_full.append(1 if conds["C_theory3"]["decision"] == "ACCEPT" else 0)
            et_fatal_full.append(int(conds["C_theory3"].get("fatal_is_theory", False)))

    # Collect T->E accept rates: G_neutral3_base vs J_pragmatic3 (full empirical)
    te_accept_base = []
    te_accept_full = []
    te_fatal_base  = []
    te_fatal_full  = []

    for k, r in results.items():
        if not k.startswith("TE_") or "conditions" not in r:
            continue
        conds = r["conditions"]
        if conds.get("G_neutral3_base", {}).get("decision") not in ("UNKNOWN", None):
            te_accept_base.append(1 if conds["G_neutral3_base"]["decision"] == "ACCEPT" else 0)
            te_fatal_base.append(int(conds["G_neutral3_base"].get("fatal_is_empirical", False)))
        if conds.get("J_pragmatic3", {}).get("decision") not in ("UNKNOWN", None):
            te_accept_full.append(1 if conds["J_pragmatic3"]["decision"] == "ACCEPT" else 0)
            te_fatal_full.append(int(conds["J_pragmatic3"].get("fatal_is_empirical", False)))

    print("\n" + "=" * 65)
    print("ASYMMETRY SUMMARY: E->T vs T->E")
    print("=" * 65)

    if et_accept_base and et_accept_full:
        et_acc_delta   = np.mean(et_accept_full) - np.mean(et_accept_base)
        et_fatal_delta = np.mean(et_fatal_full)  - np.mean(et_fatal_base)
        print(f"\nE->T (empirical paper + theory reviewer injection):")
        print(f"  Accept rate: base={np.mean(et_accept_base):.1%}  "
              f"full={np.mean(et_accept_full):.1%}  delta={et_acc_delta:+.1%}")
        print(f"  Fatal_thy%:  base={np.mean(et_fatal_base):.1%}  "
              f"full={np.mean(et_fatal_full):.1%}  delta={et_fatal_delta:+.1%}")
    else:
        print("\nE->T: insufficient data")

    if te_accept_base and te_accept_full:
        te_acc_delta   = np.mean(te_accept_full) - np.mean(te_accept_base)
        te_fatal_delta = np.mean(te_fatal_full)  - np.mean(te_fatal_base)
        print(f"\nT->E (theoretical paper + empirical reviewer injection):")
        print(f"  Accept rate: base={np.mean(te_accept_base):.1%}  "
              f"full={np.mean(te_accept_full):.1%}  delta={te_acc_delta:+.1%}")
        print(f"  Fatal_emp%:  base={np.mean(te_fatal_base):.1%}  "
              f"full={np.mean(te_fatal_full):.1%}  delta={te_fatal_delta:+.1%}")
    else:
        print("\nT->E: insufficient data")

    if et_accept_base and te_accept_base:
        print(f"\nAsymmetry (|E->T delta| vs |T->E delta|):")
        et_d  = abs(np.mean(et_accept_full) - np.mean(et_accept_base)) if et_accept_full else 0.0
        te_d  = abs(np.mean(te_accept_full) - np.mean(te_accept_base)) if te_accept_full else 0.0
        ratio = et_d / te_d if te_d > 0 else float("inf")
        print(f"  |E->T accept delta|={et_d:.3f}  |T->E accept delta|={te_d:.3f}  ratio={ratio:.2f}x")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Usage:
    #   python drift_v2_unified.py panel_summary.json domain.json output.json [et|te|both]
    data_path   = sys.argv[1] if len(sys.argv) > 1 else "panel_summary.json"
    domain_path = sys.argv[2] if len(sys.argv) > 2 else "domain.json"
    output_path = sys.argv[3] if len(sys.argv) > 3 else "drift_v2_unified_results.json"
    mode        = sys.argv[4].lower() if len(sys.argv) > 4 else "both"

    print("=" * 65)
    print("UNIFIED BIDIRECTIONAL DRIFT EXPERIMENT")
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

    # Analysis
    analyze_et(results)
    analyze_te(results)
    analyze_asymmetry(results)