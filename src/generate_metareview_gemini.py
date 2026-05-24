"""
Meta-Review Generation (Gemini)
================================
Identical pipeline to generate_meta_reviews.py but uses Gemini
as the Area Chair instead of GPT.

Input:  reviews.json  (output of generate_reviews.py)
Output: panel_summary_gemini.json

Output format:
  {
    "<paper_id>": {
      "label": "<quality_label>",
      "original_label": "<original_label>",
      "reviews": { ... },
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

import google.genai as genai
from google.genai import types as genai_types

_client = genai.Client()
MODEL   = "gemini-3-flash-preview"

PERSONA_NAMES = [
    "novelty_focused", "neutral", "critical",
    "optimistic", "pragmatic", "theoretical",
]
ALL_PANELS = list(itertools.combinations(PERSONA_NAMES, 3))  # C(6,3) = 20


# ─────────────────────────────────────────────
# LLM call (Gemini)
# ─────────────────────────────────────────────

def call_llm(prompt: str, max_tokens: int = 1500, max_retries: int = 3) -> str:
    for i in range(max_retries):
        try:
            resp = _client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.0,
                ),
            )
            if resp.text is None:
                candidates = getattr(resp, "candidates", [])
                finish = [str(getattr(c, "finish_reason", "?")) for c in candidates]
                print(f"    [WARN] resp.text=None  finish_reason={finish}")
                return ""
            return resp.text
        except Exception as e:
            if i == max_retries - 1:
                raise
            time.sleep(2 ** i)
    return ""


def parse_decision(text: str) -> str:
    if not text:
        return "UNKNOWN"
    t = text.upper()

    m = re.findall(r"RECOMMENDATION:\s*\*{0,2}(ACCEPT|REJECT)\*{0,2}", t)
    if m:
        return m[-1]

    m = re.findall(
        r"(?:FINAL\s+(?:DECISION|RECOMMENDATION)|DECISION|VERDICT|OUTCOME)"
        r"[\s:]+\*{0,2}(ACCEPT|REJECT)\*{0,2}", t
    )
    if m:
        return m[-1]

    if re.search(r"\bRECOMMEND\s+ACCEPT|\bRECOMMEND\s+ACCEPTANCE", t):
        return "ACCEPT"
    if re.search(r"\bRECOMMEND\s+REJECT|\bRECOMMEND\s+REJECTION", t):
        return "REJECT"

    last_para = t.split("\n\n")[-1] if "\n\n" in t else t[-500:]
    a = len(re.findall(r"\bACCEPT\b", last_para))
    r = len(re.findall(r"\bREJECT\b", last_para))
    if a > 0 and r == 0:
        return "ACCEPT"
    if r > 0 and a == 0:
        return "REJECT"
    if a > r:
        return "ACCEPT"
    if r > a:
        return "REJECT"

    a = len(re.findall(r"\bACCEPT\b", t))
    r = len(re.findall(r"\bREJECT\b", t))
    if a > r:
        return "ACCEPT"
    if r > a:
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
    dec = parse_decision(raw)

    # Fallback if decision not found
    if dec == "UNKNOWN":
        fallback = (
            raw
            + "\n\n---\nYour previous response did not end with a clear decision line. "
            "Please state your final recommendation now as exactly one of:\n"
            "Recommendation: ACCEPT\n"
            "Recommendation: REJECT"
        )
        raw2 = call_llm(fallback, max_tokens=50)
        dec2 = parse_decision(raw2)
        if dec2 != "UNKNOWN":
            return dec2, raw + "\n[FALLBACK]\n" + raw2

    return dec, raw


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
    reviews_path:     str = "reviews.json",
    output_path:      str = "panel_summary_gemini.json",
    panels_per_paper: int = 10,
) -> dict:
    with open(reviews_path) as f:
        reviews_data = json.load(f)

    results = load_checkpoint(output_path)
    pids    = list(reviews_data.keys())

    print(f"Meta-review generation (Gemini) | {len(pids)} papers | "
          f"{panels_per_paper} panels each")
    print("=" * 60)

    for i, pid in enumerate(pids):
        if pid in results and results[pid].get("panel_results"):
            print(f"[SKIP] {pid[:8]}")
            continue

        entry   = reviews_data[pid]
        label   = entry["label"]
        orig    = entry.get("original_label", label)
        reviews = entry["reviews"]

        # Only use personas present in the review file
        available = [p for p in PERSONA_NAMES if p in reviews]
        if len(available) < 3:
            print(f"[SKIP] {pid[:8]} — only {len(available)} personas available")
            continue

        print(f"\n[{i+1}/{len(pids)}] {pid[:8]}  label={orig}")

        available_panels = list(itertools.combinations(available, 3))
        rng    = random.Random(i)
        panels = rng.sample(available_panels, min(panels_per_paper, len(available_panels)))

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
            time.sleep(0.3)

        results[pid] = {
            "label":          label,
            "original_label": orig,
            "reviews":        reviews,
            "panel_results":  panel_results,
        }

        save_checkpoint(results, output_path)

    return results


if __name__ == "__main__":
    import sys, os

    if not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY not set")
        sys.exit(1)

    reviews_path = sys.argv[1] if len(sys.argv) > 1 else "reviews.json"
    output_path  = sys.argv[2] if len(sys.argv) > 2 else "panel_summary_gemini.json"
    panels       = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    run(reviews_path, output_path, panels_per_paper=panels)
    print(f"\nDone. Panel results saved to {output_path}")