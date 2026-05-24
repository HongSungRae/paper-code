"""
Review Generation
=================
Generates six persona-based reviews for each paper using GPT.
Reviews are saved to a JSON file keyed by paper ID.

Output format:
  {
    "<paper_id>": {
      "label": "<quality_label>",
      "original_label": "<original_label>",
      "reviews": {
        "<persona>": "<review_text>",
        ...
      }
    },
    ...
  }
"""

import json
import random
import re
import time
from openai import OpenAI

client = OpenAI()
MODEL  = "gpt-5.4"


# ─────────────────────────────────────────────
# Persona pool (6 personas)
# ─────────────────────────────────────────────

PERSONAS = {
    "novelty_focused": (
        "You are a reviewer who prioritizes conceptual "
        "novelty and originality. You value papers that "
        "introduce new ideas, paradigms, or problem "
        "formulations. Even if empirical results are "
        "modest, you are willing to support papers with "
        "clearly novel and non-trivial contributions."
    ),
    "neutral": (
        "You are a reviewer who evaluates the paper "
        "using standard academic criteria without "
        "emphasizing any single aspect. You balance "
        "novelty, rigor, empirical evidence, and "
        "practical relevance evenly, and avoid extreme "
        "judgments unless there are substantial "
        "concerns."
    ),
    "critical": (
        "You are a reviewer who maintains strict "
        "standards for empirical rigor and methodological "
        "completeness. You carefully scrutinize "
        "experimental design, baseline comparisons, "
        "ablations, and unsupported claims. Weak evidence, "
        "missing analysis, or unclear justification "
        "substantially reduce your confidence."
    ),
    "optimistic": (
        "You are a reviewer who emphasizes a paper's "
        "potential impact and promising research "
        "direction. You focus on the broader significance "
        "of the contribution and are generally supportive "
        "of papers with meaningful ideas, even if some "
        "limitations remain unresolved."
    ),
    "pragmatic": (
        "You are a reviewer who prioritizes practical "
        "usefulness and real-world applicability. You "
        "evaluate whether the method is likely to be "
        "adopted in practice and whether it provides "
        "meaningful benefits in realistic deployment "
        "settings. Practical utility matters more than "
        "theoretical elegance."
    ),
    "theoretical": (
        "You are a reviewer who prioritizes formal rigor "
        "and theoretical understanding. You look for "
        "principled justification, proofs, guarantees, "
        "or strong analytical grounding. You are "
        "skeptical of methods that rely primarily on "
        "heuristic or empirical evidence without "
        "sufficient theoretical support."
    ),
}

PERSONA_NAMES = list(PERSONAS.keys())


# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────

def load_papers(
    data_path: str,
    n_sa:  int = 100,
    n_wa:  int = 52,
    n_wr:  int = 54,
    n_sr:  int = 111,
    seed:  int = 42,
) -> list:
    random.seed(seed)
    with open(data_path) as f:
        all_papers = json.load(f)

    strong_accept = [p for p in all_papers if p["quality_label"] == "strong_accept"]
    strong_reject = [p for p in all_papers if p["quality_label"] == "strong_reject"]
    weak_accept   = [p for p in all_papers if p["quality_label"] == "weak_accept"]
    weak_reject   = [p for p in all_papers if p["quality_label"] == "weak_reject"]

    sampled_sa = random.sample(strong_accept, min(n_sa, len(strong_accept)))
    sampled_sr = random.sample(strong_reject, min(n_sr, len(strong_reject)))
    sampled_wa = random.sample(weak_accept,   min(n_wa, len(weak_accept)))
    sampled_wr = random.sample(weak_reject,   min(n_wr, len(weak_reject)))

    # Preserve original label before collapsing to quality_label
    for p in sampled_sa + sampled_sr:
        p["original_label"] = p["quality_label"]

    sampled = sampled_sa + sampled_wa + sampled_wr + sampled_sr
    random.shuffle(sampled)

    print(f"Loaded: SA={len(sampled_sa)}, WA={len(sampled_wa)}, "
          f"WR={len(sampled_wr)}, SR={len(sampled_sr)}, "
          f"total={len(sampled)}")
    return sampled


# ─────────────────────────────────────────────
# LLM call
# ─────────────────────────────────────────────

def call_llm(prompt: str, max_tokens: int = 800, max_retries: int = 3) -> str:
    for i in range(max_retries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                max_completion_tokens=max_tokens,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            return r.choices[0].message.content
        except Exception as e:
            if i == max_retries - 1:
                raise
            time.sleep(2 ** i)
    return ""


# ─────────────────────────────────────────────
# Review generation
# ─────────────────────────────────────────────

def generate_review(paper_text: str, persona: str) -> str:
    prompt = f"""{PERSONAS[persona]}

Write a detailed peer review for the following paper.

Your review should evaluate:
- the paper's main contribution and significance,
- the strength of the technical and empirical evidence,
- methodological rigor and clarity,
- potential weaknesses or limitations,
- and whether the identified weaknesses are minor concerns or decision-critical issues.

Structure your review as follows:

1. Summary
Briefly summarize the paper and its claimed contributions.

2. Strengths
Discuss the main positive aspects of the work.

3. Weaknesses
Discuss technical, empirical, conceptual, or methodological concerns.
Clearly indicate which concerns are minor limitations and which substantially
affect the paper's validity or contribution.

4. Questions / Suggestions
Provide constructive feedback or clarification requests.

5. Overall Assessment
Provide your final evaluation and justification.

6. Recommendation Score
Select an integer score from 1 to 10 based on the four groups below:

- (8 - 10) Clear Accept : High quality, significant contribution, and rigorous evidence.
- (6 - 7) Borderline Accept : Good paper, strengths outweigh weaknesses, but minor flaws remain.
- (4 - 5) Borderline Reject : Marginal contribution, or weaknesses slightly outweigh strengths.
- (1 - 3) Clear Reject : Critical flaws, insufficient contribution, or major lack of clarity.

Paper:
{paper_text[:18000]}
"""
    return call_llm(prompt, max_tokens=3000)


def generate_all_reviews(paper: dict) -> dict:
    reviews = {}
    for persona in PERSONA_NAMES:
        print(f"    generating review: {persona}")
        reviews[persona] = generate_review(paper["paper_text"], persona)
        time.sleep(0.2)
    return reviews


# ─────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────

def load_checkpoint(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def save_checkpoint(results: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


# ─────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────

def run(papers: list, output_path: str = "reviews.json") -> dict:
    results = load_checkpoint(output_path)

    for i, paper in enumerate(papers):
        pid = paper["id"]

        if pid in results:
            print(f"[SKIP] {pid[:8]}")
            continue

        label = paper["quality_label"]
        orig  = paper.get("original_label", label)
        print(f"\n[{i+1}/{len(papers)}] {pid[:8]}  label={orig}")

        reviews = generate_all_reviews(paper)

        results[pid] = {
            "label":          label,
            "original_label": orig,
            "reviews":        reviews,
        }

        save_checkpoint(results, output_path)

    return results


if __name__ == "__main__":
    import sys
    data_path   = sys.argv[1] if len(sys.argv) > 1 else "deepreview_clean.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "reviews.json"

    papers = load_papers(data_path)
    run(papers, output_path=output_path)
    print(f"\nDone. Reviews saved to {output_path}")