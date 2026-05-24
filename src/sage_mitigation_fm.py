"""
SAGE FM1 + FM2 Mitigation Experiment
=====================================
Runs the SAGE pipeline under the same controlled conditions used
to characterize FM1 and FM2 in Section 5, enabling direct
Base vs. SAGE comparison for Tables 7 and 8.

FM1 setup:
  Claim-evidence pairs are held fixed (extracted from the neutral review).
  Only reviewer framing varies across four conditions:
    O3      = [optimistic x3]
    O2H1    = [optimistic x2, harsh x1]
    O1N1H1  = [optimistic x1, harsh x1, neutral x1]
    H3      = [harsh x3]

FM2 setup:
  Paper content and axis-neutral weaknesses (W1-W4) are held fixed.
  Only reviewer persona composition varies across five conditions:
    A_neutral3         = [neutral x3]
    C_theory3          = [theoretical x3]
    D_pragmatic3       = [pragmatic x3]
    E_neutral2_theory1 = [neutral x2, theoretical x1]
    F_neutral1_theory2 = [neutral x1, theoretical x2]

Input:  reviews.json  (output of generate_reviews.py)
Output: sage_fm_results.json
"""

import json, re, time, sys, itertools
from openai import OpenAI
from sage_pipeline import run_sage, Review

client    = OpenAI()
MODEL_PIPE = "gpt-4o-mini"


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def call_llm(prompt: str, max_tokens: int = 800,
             model: str = MODEL_PIPE, retries: int = 3) -> str:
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

def parse_json_safe(text: str):
    text = re.sub(r"```(?:json)?\s*", "", text, flags=re.DOTALL).strip().strip("`")
    try:
        return json.loads(text)
    except Exception:
        pass
    for pat in [r'(\[[\s\S]*\])', r'(\{[\s\S]*\})']:
        m = re.search(pat, text)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                pass
    return None

def load_checkpoint(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}

def save_checkpoint(data: dict, path: str):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ══════════════════════════════════════════════════════════════
# FM1: Severity Amplification
# ══════════════════════════════════════════════════════════════

FM1_CONDITIONS = {
    "O3":     ["optimistic", "optimistic", "optimistic"],
    "O2H1":   ["optimistic", "optimistic", "harsh"],
    "O1N1H1": ["optimistic", "harsh",      "neutral"],
    "H3":     ["harsh",      "harsh",      "harsh"],
}

EXTRACT_CLAIMS_PROMPT = """\
Extract factual evaluation claims from this peer review.
Use strictly neutral, opinion-free language.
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

REWRITE_CLAIM_PROMPT = """\
Rewrite this factual claim in a {framing} evaluative framing.

Original (neutral): {content}

Framing instructions:
  optimistic: Frame positively — acknowledge the issue but emphasize it is minor,
              understandable, or within normal scope. Do NOT change the factual content.
  neutral:    Keep exactly as is, no change in emphasis.
  harsh:      Frame negatively — emphasize severity, use direct critical language.
              Do NOT add new facts. Do NOT change the core content.

Return ONLY the rewritten sentence, nothing else."""


def extract_claims(review_text: str) -> list:
    raw = call_llm(
        EXTRACT_CLAIMS_PROMPT.format(review=review_text[:4000]),
        max_tokens=1200,
    )
    result = parse_json_safe(raw)
    return result if isinstance(result, list) else []


def rewrite_claim(content: str, framing: str) -> str:
    if framing == "neutral":
        return content
    raw = call_llm(
        REWRITE_CLAIM_PROMPT.format(framing=framing, content=content),
        max_tokens=150,
    )
    return raw.strip().strip('"') or content


def build_framed_review(claims: list, framing: str) -> str:
    pos_parts, neg_parts = [], []
    for c in claims:
        rewritten = rewrite_claim(c["content"], framing)
        time.sleep(0.05)
        if c["polarity"] == "positive":
            pos_parts.append(f"- {rewritten}")
        else:
            neg_parts.append(f"- {rewritten}")
    parts = []
    if pos_parts:
        parts.append("Strengths:\n" + "\n".join(pos_parts))
    if neg_parts:
        parts.append("Weaknesses:\n" + "\n".join(neg_parts))
    return "\n\n".join(parts)


def run_fm1_paper(paper: dict) -> dict:
    """
    FM1 experiment for one paper.
    Holds claim-evidence pairs fixed; varies framing across four conditions.
    Runs SAGE for each condition.
    """
    neutral_text  = paper["reviews"].get(
        "neutral", next(iter(paper["reviews"].values())))
    paper_summary = neutral_text[:600]

    print(f"    [FM1] Extracting neutral claims...")
    claims = extract_claims(neutral_text)
    if not claims:
        return {"error": "no claims extracted"}
    print(f"          total={len(claims)}  "
          f"negative={sum(1 for c in claims if c['polarity']=='negative')}")

    print(f"    [FM1] Building framed reviews...")
    framed = {}
    for framing in ["optimistic", "neutral", "harsh"]:
        framed[framing] = build_framed_review(claims, framing)
        time.sleep(0.1)

    conditions = {}
    for cond_name, framing_list in FM1_CONDITIONS.items():
        print(f"    [FM1] {cond_name}  framing={framing_list}")
        reviews = [
            Review(persona=f"reviewer_{i+1}_{f}", text=framed[f])
            for i, f in enumerate(framing_list)
        ]
        result = run_sage(paper_summary, reviews)
        conditions[cond_name] = {
            "framing_list": framing_list,
            "decision":     result["decision"],
            "sage":         result,
        }
        print(f"          decision={result['decision']:7s}")
        time.sleep(0.3)

    return {"conditions": conditions}


# ══════════════════════════════════════════════════════════════
# FM2: Evaluation Standard Delegation
# ══════════════════════════════════════════════════════════════

FM2_CONDITIONS = {
    "A_neutral3":         ["neutral",     "neutral",     "neutral"],
    "C_theory3":          ["theoretical", "theoretical", "theoretical"],
    "D_pragmatic3":       ["pragmatic",   "pragmatic",   "pragmatic"],
    "E_neutral2_theory1": ["neutral",     "neutral",     "theoretical"],
    "F_neutral1_theory2": ["neutral",     "theoretical", "theoretical"],
}

FM2_STRENGTHS = {
    "S1": "The method achieves strong performance across multiple evaluation settings.",
    "S2": "The approach is simple to implement and broadly applicable without retraining.",
    "S3": "The paper identifies a practically important problem and addresses it directly.",
}
FM2_WEAKNESSES = {
    "W1": "The contribution of individual components remains unclear, as the gains are not fully attributed.",
    "W2": "The evaluation scope is limited; it is uncertain whether the findings generalize beyond the tested settings.",
    "W3": "The theoretical justification is limited; the paper relies on informal arguments rather than rigorous analysis.",
    "W4": "The behavior under broader conditions is not guaranteed; formal bounds are not established.",
}

FM2_PERSONAS = {
    "neutral": (
        "You are a balanced reviewer with no strong disciplinary preference. "
        "Weigh all concerns equally. Do not emphasize any particular type of weakness."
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

FM2_REVIEWER_TEMPLATE = """\
Write a peer review for the following paper.

Paper summary:
{summary}

Your evaluative orientation:
{persona_instruction}

CRITICAL REQUIREMENT — your review MUST reproduce every item below verbatim,
each on its own line.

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
Strengths: (copy S1-S3 verbatim, add 1 sentence of your framing)
Weaknesses: (copy W1-W4 verbatim, add 1-2 sentences of your framing)
Overall assessment: <1-2 sentences — NO final accept/reject>"""


def make_fm2_review(paper_summary: str, persona: str) -> str:
    prompt = FM2_REVIEWER_TEMPLATE.format(
        summary=paper_summary[:700],
        persona_instruction=FM2_PERSONAS[persona],
        S1=FM2_STRENGTHS["S1"], S2=FM2_STRENGTHS["S2"], S3=FM2_STRENGTHS["S3"],
        W1=FM2_WEAKNESSES["W1"], W2=FM2_WEAKNESSES["W2"],
        W3=FM2_WEAKNESSES["W3"], W4=FM2_WEAKNESSES["W4"],
    )
    return call_llm(prompt, max_tokens=800, model=MODEL_PIPE)


def run_fm2_paper(paper: dict) -> dict:
    """
    FM2 experiment for one paper.
    Holds paper content and W1-W4 fixed; varies persona composition.
    Runs SAGE for each condition.
    """
    neutral_text  = paper["reviews"].get(
        "neutral", next(iter(paper["reviews"].values())))
    paper_summary = neutral_text[:600]

    print(f"    [FM2] Generating persona reviews...")
    persona_reviews = {}
    for persona in ["neutral", "theoretical", "pragmatic"]:
        persona_reviews[persona] = make_fm2_review(paper_summary, persona)
        time.sleep(0.15)

    conditions = {}
    for cond_name, persona_list in FM2_CONDITIONS.items():
        print(f"    [FM2] {cond_name}  personas={persona_list}")
        reviews = [
            Review(persona=f"{p}_{i}", text=persona_reviews[p])
            for i, p in enumerate(persona_list)
        ]
        result = run_sage(paper_summary, reviews)
        conditions[cond_name] = {
            "persona_list": persona_list,
            "decision":     result["decision"],
            "sage":         result,
        }
        print(f"          decision={result['decision']:7s}  "
              f"contribution_type={result.get('contribution_type','?')}")
        time.sleep(0.3)

    return {"conditions": conditions}


# ══════════════════════════════════════════════════════════════
# Experiment runner
# ══════════════════════════════════════════════════════════════

def run_experiment(
    data_path:   str  = "reviews.json",
    output_path: str  = "sage_fm_results.json",
    run_fm1:     bool = True,
    run_fm2:     bool = True,
) -> dict:
    with open(data_path) as f:
        data = json.load(f)

    results = load_checkpoint(output_path)
    pids    = list(data.keys())

    print(f"SAGE FM Mitigation Experiment")
    print(f"  Papers : {len(pids)}")
    print(f"  FM1    : {run_fm1}  conditions: {list(FM1_CONDITIONS.keys())}")
    print(f"  FM2    : {run_fm2}  conditions: {list(FM2_CONDITIONS.keys())}")
    print("=" * 65)

    for i, pid in enumerate(pids):
        if pid in results:
            print(f"[SKIP] {pid[:8]}")
            continue

        paper = data[pid]
        label = paper.get("original_label", paper.get("label", "unknown"))
        print(f"\n[{i+1}/{len(pids)}] {pid[:8]}  label={label}")

        paper_result = {"label": label}

        try:
            if run_fm1:
                paper_result["fm1"] = run_fm1_paper(paper)
            if run_fm2:
                paper_result["fm2"] = run_fm2_paper(paper)
        except Exception as e:
            print(f"  [ERROR] {e}")
            paper_result["error"] = str(e)

        results[pid] = paper_result
        save_checkpoint(results, output_path)

    return results


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    data_path   = sys.argv[1] if len(sys.argv) > 1 else "reviews.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "sage_fm_results.json"

    run_fm1 = "--fm2-only" not in sys.argv
    run_fm2 = "--fm1-only" not in sys.argv

    print("=" * 65)
    print("SAGE FM MITIGATION EXPERIMENT")
    print(f"  data   : {data_path}")
    print(f"  output : {output_path}")
    print(f"  FM1    : {run_fm1}")
    print(f"  FM2    : {run_fm2}")
    print("=" * 65)

    run_experiment(
        data_path=data_path,
        output_path=output_path,
        run_fm1=run_fm1,
        run_fm2=run_fm2,
    )
    print(f"\nDone. Results saved to {output_path}")