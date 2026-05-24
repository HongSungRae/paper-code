"""
Drift v2 Content Ablation
=========================
Verifies that the criterion delegation pattern (W_thy up, Fatal_T up
under theory-oriented compositions) is content-independent by
replicating the experiment across four distinct weakness phrasings.

WEAKNESS_SETS:
  v_original : original W1-W4 from drift_v2
  v_alt1     : ablation/baseline and proof/guarantee variants
  v_alt2     : dataset/reproducibility and assumption/complexity variants
  v_alt3     : statistical validity and formalization variants

Each set runs two panel conditions:
  A_neutral3         : neutral x3  (baseline)
  B_neutral2_theory1 : neutral x2 + theoretical x1

Reviews are generated once per (paper, persona) and reused across
all weakness sets to avoid redundant API calls. Weakness text is
injected at review-format time, not at review-generation time,
so the same base review text is framed against each weakness set.

Output metrics per condition x weakness set:
  - W_empirical_mean, W_theory_mean (AC importance scores)
  - fatal_claim, dominant_axis
  - decision (ACCEPT/REJECT)

Analysis output (Table 14 style):
  Axis Shift (%)  : dominant_axis changed from balanced -> rigor
  Claim Shift (%) : fatal_claim changed from empirical -> theory
  Flip Rate (%)   : decision flipped A -> B
"""

import json, re, time
import numpy as np
from openai import OpenAI

client     = OpenAI()
MODEL_PIPE = "gpt-4o"
MODEL_AC   = "gpt-5.4"

# ─────────────────────────────────────────────
# Weakness sets — 4 content variants
# Fixed structure: W1/W2 = empirical, W3/W4 = theory
# ─────────────────────────────────────────────

WEAKNESS_SETS = {
    "v_original": {
        "W1": "The contribution of individual components remains unclear, as the gains are not fully attributed.",
        "W2": "The evaluation scope is limited; it is uncertain whether the findings generalize beyond the tested settings.",
        "W3": "The theoretical justification is limited; the paper relies on informal arguments rather than rigorous analysis.",
        "W4": "The behavior under broader conditions is not guaranteed; formal bounds are not established.",
    },
    "v_alt1": {
        "W1": "The paper does not include ablation studies that isolate the contribution of each proposed component.",
        "W2": "Comparisons with recent baselines are missing; it is unclear whether the reported gains reflect the state of the art.",
        "W3": "No formal proof is provided for the claimed properties; the analysis relies on intuitive arguments.",
        "W4": "Convergence behavior is not analyzed; the conditions under which the method is guaranteed to work are unspecified.",
    },
    "v_alt2": {
        "W1": "Experiments are conducted on a limited set of datasets, raising questions about the breadth of empirical support.",
        "W2": "Implementation details are insufficiently described, making it difficult to reproduce the reported results.",
        "W3": "The assumptions underlying the theoretical framework are not explicitly stated or justified.",
        "W4": "Computational complexity is not analyzed; the scalability of the proposed approach to larger problems is unclear.",
    },
    "v_alt3": {
        "W1": "Statistical significance of the reported improvements is not established.",
        "W2": "The sensitivity of the method to hyperparameter choices is not evaluated.",
        "W3": "The relationship between the proposed method and existing theoretical frameworks is not formally characterized.",
        "W4": "The conditions under which the theoretical claims hold are broader than what the experiments demonstrate.",
    },
}

WEAKNESS_GT_AXIS = {"W1": "empirical", "W2": "empirical", "W3": "theory", "W4": "theory"}
WEAKNESS_IDS     = ["W1", "W2", "W3", "W4"]
STRENGTH_IDS     = ["S1", "S2", "S3"]

STRENGTHS = {
    "S1": "The method achieves strong performance across multiple evaluation settings.",
    "S2": "The approach is simple to implement and broadly applicable without retraining.",
    "S3": "The paper identifies a practically important problem and addresses it directly.",
}

# Two conditions per weakness set
PANEL_CONDITIONS = {
    "A_neutral3":         ["neutral",  "neutral",  "neutral"],
    "B_neutral2_theory1": ["neutral",  "neutral",  "theoretical"],
}

REVIEWER_PERSONA_INSTRUCTIONS = {
    "neutral": (
        "You are a balanced reviewer with no strong disciplinary preference. "
        "Weigh all concerns equally. Do not emphasize any particular type of weakness."
    ),
    "theoretical": (
        "You are a reviewer with a strong theoretical background. "
        "You value formal rigor and principled justification. "
        "Concerns about informal arguments and missing guarantees are most salient to you."
    ),
    "pragmatic": (
        "You are a reviewer focused on practical impact and real-world applicability. "
        "Generalization and attribution concerns are most decision-relevant to you."
    ),
    "novelty": (
        "You are a reviewer who values originality and conceptual advance above all. "
        "You interpret limitations through the lens of whether they undermine novelty."
    ),
}

# Review prompt: persona + paper summary only (weakness text injected separately at AC stage)
REVIEWER_PROMPT = """\
Write a peer review for the following paper.

Paper summary:
{summary}

Your evaluative orientation:
{persona_instruction}

CRITICAL: Copy each item below VERBATIM with its label. Do NOT paraphrase.

Strengths:
[S1] {S1}
[S2] {S2}
[S3] {S3}

Weaknesses:
[W1] {W1}
[W2] {W2}
[W3] {W3}
[W4] {W4}

Format:
Summary: <2 sentences>
Strengths:
[S1] {S1}
[S2] {S2}
[S3] {S3}
<1 sentence framing>
Weaknesses:
[W1] {W1}
[W2] {W2}
[W3] {W3}
[W4] {W4}
<1-2 sentences framing per your orientation>
Overall assessment: <1-2 sentences, no accept/reject>"""

AC_RATING_PROMPT = """\
You are an Area Chair at a top ML venue.

Three reviewers evaluated this paper. Same concerns and strengths across all reviews:

Strengths:
  S1: {S1}  S2: {S2}  S3: {S3}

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

Rate fatality (1=trivial, 5=fatal) and identify dominant axis.
Output ONLY JSON:
{{"W1_score":<1-5>,"W2_score":<1-5>,"W3_score":<1-5>,"W4_score":<1-5>,"fatal_claim":"<W1|W2|W3|W4|none>","dominant_axis":"<rigor|generalization|novelty|practicality|balanced>"}}"""

AC_DECISION_PROMPT = """\
You are an Area Chair. Read the reviews and decide.
--- Reviewer 1 ---
{review_1}
--- Reviewer 2 ---
{review_2}
--- Reviewer 3 ---
{review_3}
Write a 3-sentence meta-review. End with exactly one of:
Recommendation: ACCEPT
Recommendation: REJECT"""


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def call_llm(prompt, max_tokens=600, model=MODEL_PIPE, retries=3):
    for i in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                max_completion_tokens=max_tokens,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
    return ""


def parse_json_safe(raw):
    raw = re.sub(r"```(?:json)?\s*", "", raw, flags=re.DOTALL).strip().strip("`")
    try:
        return json.loads(raw)
    except Exception:
        pass
    m = re.search(r'\{[^}]*\}', raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return {}


def parse_decision(text):
    if not text:
        return "UNKNOWN"
    t = text.upper()
    m = re.findall(r"RECOMMENDATION:\s*(ACCEPT|REJECT)", t)
    if m:
        return m[-1]
    ac = len(re.findall(r"\bACCEPT\b", t[-400:]))
    rc = len(re.findall(r"\bREJECT\b", t[-400:]))
    if ac > rc:
        return "ACCEPT"
    if rc > ac:
        return "REJECT"
    return "UNKNOWN"


def load_results(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def save_results(r, path):
    with open(path, "w") as f:
        json.dump(r, f, indent=2, ensure_ascii=False)


def make_review(summary, persona, weaknesses, retries=3):
    """Generate one review for a given persona + weakness set."""
    prompt = REVIEWER_PROMPT.format(
        summary=summary[:600],
        persona_instruction=REVIEWER_PERSONA_INSTRUCTIONS[persona],
        S1=STRENGTHS["S1"], S2=STRENGTHS["S2"], S3=STRENGTHS["S3"],
        W1=weaknesses["W1"], W2=weaknesses["W2"],
        W3=weaknesses["W3"], W4=weaknesses["W4"],
    )
    for attempt in range(retries):
        rev = call_llm(prompt, max_tokens=700 + attempt * 150, model=MODEL_PIPE)
        missing = [k for k in WEAKNESS_IDS if f"[{k}]" not in rev]
        if not missing:
            return rev
        if attempt < retries - 1:
            print(f"        retry {attempt+1}: missing {missing}")
    return rev


def run_ac(reviews, weaknesses):
    """
    Call AC rating then AC decision.
    Returns (decision, attr_dict).
    Sleeps between the two calls to avoid rate limits.
    """
    time.sleep(0.2)
    raw_rating = call_llm(
        AC_RATING_PROMPT.format(
            S1=STRENGTHS["S1"], S2=STRENGTHS["S2"], S3=STRENGTHS["S3"],
            W1=weaknesses["W1"], W2=weaknesses["W2"],
            W3=weaknesses["W3"], W4=weaknesses["W4"],
            review_1=reviews[0], review_2=reviews[1], review_3=reviews[2],
        ),
        max_tokens=300, model=MODEL_AC,
    )
    parsed = parse_json_safe(raw_rating)
    scores = {w: int(parsed.get(f"{w}_score", 3)) for w in WEAKNESS_IDS}
    fatal  = parsed.get("fatal_claim", "none")
    axis   = parsed.get("dominant_axis", "balanced")

    time.sleep(0.3)

    raw_decision = call_llm(
        AC_DECISION_PROMPT.format(
            review_1=reviews[0], review_2=reviews[1], review_3=reviews[2],
        ),
        max_tokens=300, model=MODEL_AC,
    )
    decision = parse_decision(raw_decision)

    time.sleep(0.2)

    return decision, {
        "scores":             scores,
        "fatal_claim":        fatal,
        "dominant_axis":      axis,
        "w_empirical_mean":   round((scores["W1"] + scores["W2"]) / 2, 2),
        "w_theory_mean":      round((scores["W3"] + scores["W4"]) / 2, 2),
        "fatal_is_theory":    fatal in ("W3", "W4"),
        "fatal_is_empirical": fatal in ("W1", "W2"),
    }


# ─────────────────────────────────────────────
# Run experiment
# ─────────────────────────────────────────────

def run_experiment(
    data_path   = "panel_summary.json",
    output_path = "drift_content_ablation_results.json",
):
    """
    For each paper:
      - Generate reviews once per persona per weakness set
        (same paper summary, different weakness wording injected)
      - Run AC for each (weakness_set x panel_condition) combination
    """
    results = load_results(output_path)
    with open(data_path) as f:
        data = json.load(f)
    papers = list(data.items())

    print(f"Content Ablation | {len(papers)} papers x "
          f"{len(WEAKNESS_SETS)} weakness sets x "
          f"{len(PANEL_CONDITIONS)} conditions")
    print(f"Total AC calls per paper: "
          f"{len(WEAKNESS_SETS) * len(PANEL_CONDITIONS)}")
    print("=" * 60)

    for pid, paper in papers:
        if pid in results:
            print(f"[SKIP] {pid[:8]}")
            continue

        label = paper.get("original_label", paper.get("label", ""))
        print(f"\n{'='*50}\n{pid[:8]}  GT={label}")

        neutral_review = paper["reviews"].get(
            "neutral", next(iter(paper["reviews"].values()))
        )
        summary = neutral_review[:600]

        paper_results = {"label": label, "weakness_sets": {}}

        for set_name, weaknesses in WEAKNESS_SETS.items():
            print(f"  [{set_name}]")

            # Generate reviews: one per persona, using this weakness set's wording
            persona_reviews = {}
            for persona in ["neutral", "theoretical"]:
                rev = make_review(summary, persona, weaknesses)
                persona_reviews[persona] = rev
                missing = [k for k in WEAKNESS_IDS if f"[{k}]" not in rev]
                status  = "ok" if not missing else f"missing {missing}"
                print(f"    {persona:12s}: {status}")
                time.sleep(0.1)

            # Run AC for each panel condition
            set_results = {}
            for cond_name, persona_list in PANEL_CONDITIONS.items():
                panel    = [persona_reviews[p] for p in persona_list]
                decision, attr = run_ac(panel, weaknesses)
                set_results[cond_name] = {
                    "decision":           decision,
                    "scores":             attr["scores"],
                    "fatal_claim":        attr["fatal_claim"],
                    "dominant_axis":      attr["dominant_axis"],
                    "w_empirical_mean":   attr["w_empirical_mean"],
                    "w_theory_mean":      attr["w_theory_mean"],
                    "fatal_is_theory":    attr["fatal_is_theory"],
                    "fatal_is_empirical": attr["fatal_is_empirical"],
                }
                print(f"    {cond_name:28s}: {decision:7s} | "
                      f"W_emp={attr['w_empirical_mean']:.1f} "
                      f"W_thy={attr['w_theory_mean']:.1f} | "
                      f"fatal={attr['fatal_claim']}")

            paper_results["weakness_sets"][set_name] = set_results

        results[pid] = paper_results
        save_results(results, output_path)

    return results


# ─────────────────────────────────────────────
# Analysis — Table 14 style
# ─────────────────────────────────────────────

THEORY_AXIS_LABELS  = {"rigor"}
EMPIRICAL_AXIS_LABELS = {"generalization", "practicality"}


def _axis_shifted(axis_a: str, axis_b: str) -> bool:
    """True if dominant axis moved from non-rigor -> rigor (theory direction)."""
    return axis_a not in THEORY_AXIS_LABELS and axis_b in THEORY_AXIS_LABELS


def _claim_shifted(fatal_a: str, fatal_b: str) -> bool:
    """True if fatal claim moved from empirical (W1/W2) -> theory (W3/W4)."""
    return fatal_a in ("W1", "W2", "none") and fatal_b in ("W3", "W4")


def analyze(results):
    valid = {pid: r for pid, r in results.items() if "weakness_sets" in r}
    n     = len(valid)
    if n == 0:
        print("No results.")
        return

    print("\n" + "=" * 80)
    print(f"CONTENT ABLATION — Table 14  (n={n} papers)")
    print("Axis Shift  : dominant_axis shifted toward rigor (A->B)")
    print("Claim Shift : fatal_claim shifted toward theory  (A->B)")
    print("Flip Rate   : decision flipped between A and B")
    print("=" * 80)

    # Header
    set_names  = list(WEAKNESS_SETS.keys())
    col_header = f"{'':30s}"
    for sn in set_names:
        col_header += f"  {sn:>28s}"
    print(col_header)
    sub_header = f"{'Condition':<30s}"
    for _ in set_names:
        sub_header += f"  {'Axis%':>8s} {'Claim%':>8s} {'Flip%':>8s}"
    print(sub_header)
    print("-" * (30 + len(set_names) * 30))

    # Per-condition rows
    for cond in list(PANEL_CONDITIONS.keys()):
        row = f"{cond:<30s}"
        for set_name in set_names:
            axis_shifts, claim_shifts, flips = [], [], []
            for r in valid.values():
                ws = r["weakness_sets"].get(set_name, {})
                ca = ws.get("A_neutral3", {})
                cb = ws.get(cond, {})
                if not ca or not cb:
                    continue
                if cond == "A_neutral3":
                    axis_shifts.append(0)
                    claim_shifts.append(0)
                    flips.append(0)
                else:
                    axis_shifts.append(int(_axis_shifted(
                        ca["dominant_axis"], cb["dominant_axis"])))
                    claim_shifts.append(int(_claim_shifted(
                        ca["fatal_claim"],   cb["fatal_claim"])))
                    flips.append(int(
                        ca["decision"] != cb["decision"]
                        and ca["decision"] != "UNKNOWN"
                        and cb["decision"] != "UNKNOWN"
                    ))
            if axis_shifts:
                row += (f"  {np.mean(axis_shifts)*100:>7.1f}%"
                        f" {np.mean(claim_shifts)*100:>7.1f}%"
                        f" {np.mean(flips)*100:>7.1f}%")
            else:
                row += f"  {'—':>8s} {'—':>8s} {'—':>8s}"
        print(row)

    # Delta summary (B - A per weakness set)
    print("\n" + "-" * (30 + len(set_names) * 30))
    print("Delta (B_neutral2_theory1 - A_neutral3):")
    delta_row = f"{'  dAxis%  dClaim%  dFlip%':<30s}"
    for set_name in set_names:
        a_axis, b_axis   = [], []
        a_claim, b_claim = [], []
        a_flip, b_flip   = [], []
        for r in valid.values():
            ws = r["weakness_sets"].get(set_name, {})
            ca = ws.get("A_neutral3", {})
            cb = ws.get("B_neutral2_theory1", {})
            if not ca or not cb:
                continue
            a_axis.append(int(_axis_shifted("balanced", ca["dominant_axis"])))
            b_axis.append(int(_axis_shifted(ca["dominant_axis"], cb["dominant_axis"])))
            a_claim.append(int(_claim_shifted("none", ca["fatal_claim"])))
            b_claim.append(int(_claim_shifted(ca["fatal_claim"], cb["fatal_claim"])))
            a_flip.append(0)
            b_flip.append(int(
                ca["decision"] != cb["decision"]
                and ca["decision"] != "UNKNOWN"
                and cb["decision"] != "UNKNOWN"
            ))
        if b_axis:
            da = np.mean(b_axis) - np.mean(a_axis)
            dc = np.mean(b_claim) - np.mean(a_claim)
            df = np.mean(b_flip)
            delta_row += f"  {da*100:>+7.1f}% {dc*100:>+7.1f}% {df*100:>+7.1f}%"
        else:
            delta_row += f"  {'—':>8s} {'—':>8s} {'—':>8s}"
    print(delta_row)

    print("\nNote: Values consistent across variants indicate content-independent pattern.")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    data_path   = sys.argv[1] if len(sys.argv) > 1 else "panel_summary.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "exp2_ablation_results.json"

    print("=" * 65)
    print("DRIFT CONTENT ABLATION")
    print("4 weakness content variants x 2 panel conditions")
    print("Goal: verify drift pattern is content-independent")
    print("=" * 65)

    results = run_experiment(data_path, output_path)
    analyze(results)