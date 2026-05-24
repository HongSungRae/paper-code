"""
Meta-Review Generation
======================
Samples reviewer panels from pre-generated reviews and runs an
LLM-based Area Chair (AC) to produce a binary accept/reject decision
for each panel.

Input:  reviews.json  (output of generate_reviews.py)
Output: panel_summary.json

Output format:
  {
    "<paper_id>": {
      "label": "<quality_label>",
      "original_label": "<original_label>",
      "reviews": { ... },          # copied from input
      "panel_results": [
        {
          "panel":    ["<persona1>", "<persona2>", "<persona3>"],
          "decision": "ACCEPT" | "REJECT" | "UNKNOWN",
          "raw":      "<full AC output text>"
        },
        ...
      ]
    },
    ...
  }
"""

import json
import itertools
import random
import re
import time
from openai import OpenAI

client = OpenAI()
MODEL  = "gpt-5.4"

PERSONA_NAMES = [
    "novelty_focused", "neutral", "critical",
    "optimistic", "pragmatic", "theoretical",
]
ALL_PANELS = list(itertools.combinations(PERSONA_NAMES, 3))  # C(6,3) = 20


# ─────────────────────────────────────────────
# LLM call
# ─────────────────────────────────────────────

def call_llm(prompt: str, max_tokens: int = 1500, max_retries: int = 3) -> str:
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


def parse_decision(text: str) -> str:
    t = text.upper()

    m = re.findall(r"RECOMMENDATION:\s*(ACCEPT|REJECT)", t)
    if m:
        return m[-1]

    m = re.findall(r"(?:FINAL\s+DECISION|DECISION|VERDICT|OUTCOME):\s*(ACCEPT|REJECT)", t)
    if m:
        return m[-1]

    if re.search(r"\bRECOMMEND\s+ACCEPT|\bRECOMMEND\s+ACCEPTANCE", t):
        return "ACCEPT"
    if re.search(r"\bRECOMMEND\s+REJECT|\bRECOMMEND\s+REJECTION", t):
        return "REJECT"

    accept_count = len(re.findall(r"\bACCEPT\b", t))
    reject_count = len(re.findall(r"\bREJECT\b", t))

    if accept_count > reject_count:
        return "ACCEPT"
    if reject_count > accept_count:
        return "REJECT"
    return "UNKNOWN"


# ─────────────────────────────────────────────
# AC decision
# ─────────────────────────────────────────────

def build_ac_prompt(bundle: dict) -> str:
    reviews_text = ""
    for i, (_, review) in enumerate(bundle.items(), 1):
        reviews_text += f"[Reviewer {i}]\n{review}\n\n{'─' * 60}\n\n"

    txt = (
        "You are an Area Chair (AC) at a top-tier machine learning venue "
        "(e.g., NeurIPS, ICML, ICLR). Your role is to synthesize the "
        "reviewer feedback, identify the main strengths and weaknesses of "
        "the paper, summarize key points of agreement and disagreement, "
        "and make a final recommendation.\n\n"
        "You should consider the significance of the concerns raised, the "
        "paper's overall contribution, and the strength of the supporting "
        "arguments.\n"
        "---\n"
        f"Reviews:\n{reviews_text}"
        "Based on the above reviews, provide your AC meta-review:\n\n"
        "1. Summary of reviewer consensus and key disagreements\n"
        "2. Your assessment of the paper's core contributions and fatal flaws (if any)\n"
        "3. Final decision with justification\n\n"
        "You MUST end your response with EXACTLY one of the following two lines "
        "(no other format accepted):\n"
        "Recommendation: ACCEPT\n"
        "Recommendation: REJECT\n"
    )
    return txt


def ac_decision(bundle: dict) -> tuple:
    raw = call_llm(build_ac_prompt(bundle), max_tokens=1500)
    return parse_decision(raw), raw


# ─────────────────────────────────────────────
# Panel sampling — seed varies per paper
# ─────────────────────────────────────────────

def sample_panels(paper_idx: int, k: int = 10) -> list:
    """
    Seed = paper_idx so every paper gets a different but reproducible panel set.
    Samples k panels from C(6,3)=20 without replacement.
    """
    rng = random.Random(paper_idx)
    return rng.sample(ALL_PANELS, k)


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

def run(
    reviews_path: str = "reviews.json",
    output_path:  str = "panel_summary.json",
    panels_per_paper: int = 10,
) -> dict:
    with open(reviews_path) as f:
        reviews_data = json.load(f)

    results = load_checkpoint(output_path)
    pids    = list(reviews_data.keys())

    print(f"Meta-review generation | {len(pids)} papers | "
          f"{panels_per_paper} panels each")
    print("=" * 60)

    for i, pid in enumerate(pids):
        if pid in results and results[pid].get("panel_results"):
            print(f"[SKIP] {pid[:8]}")
            continue

        entry = reviews_data[pid]
        label = entry["label"]
        orig  = entry.get("original_label", label)
        reviews = entry["reviews"]

        print(f"\n[{i+1}/{len(pids)}] {pid[:8]}  label={orig}")

        panels        = sample_panels(paper_idx=i, k=panels_per_paper)
        panel_results = []

        for panel in panels:
            bundle   = {p: reviews[p] for p in panel}
            dec, raw = ac_decision(bundle)
            panel_results.append({
                "panel":    list(panel),
                "decision": dec,
                "raw":      raw,
            })
            print(f"  {list(panel)} -> {dec}")

        results[pid] = {
            "label":          label,
            "original_label": orig,
            "reviews":        reviews,
            "panel_results":  panel_results,
        }

        save_checkpoint(results, output_path)

    return results


if __name__ == "__main__":
    import sys
    reviews_path = sys.argv[1] if len(sys.argv) > 1 else "reviews.json"
    output_path  = sys.argv[2] if len(sys.argv) > 2 else "panel_summary.json"
    panels       = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    run(reviews_path, output_path, panels_per_paper=panels)
    print(f"\nDone. Panel results saved to {output_path}")