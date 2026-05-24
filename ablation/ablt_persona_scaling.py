"""
Persona Ablation Experiments

Ablation 1: persona count scaling (6 -> N)
  - Start from 6 base personas
  - Add synthetic personas incrementally (7, 8, 10, 12)
  - Measure: flip rate, quality separation, recoverability vs N
  - N=6 panels reused from panel_summary.json baseline

Ablation 2: axis removal sensitivity
  - Remove one behavioral axis at a time:
      * stance axis:    remove critical/optimistic
      * domain axis:    remove theoretical/novelty_focused
      * practical axis: remove pragmatic
  - full_6 config reuses panel_summary.json (no redundant review generation)
  - panels_per_paper auto-capped at C(k,3) for each config
  - raw AC output stored per panel for reproducibility
"""

import json
import itertools
import random
import re
import time
from collections import defaultdict
from statistics import mean

from openai import OpenAI

client = OpenAI()
MODEL = "gpt-5.4"


# ─────────────────────────────────────────────
# 1. Persona definitions (base 6 + extended)
# ─────────────────────────────────────────────

PERSONAS_BASE = {
    "novelty_focused": (
        "You are a reviewer who prioritizes conceptual novelty and originality. "
        "You value papers that introduce new ideas, paradigms, or problem formulations. "
        "Even if empirical results are modest, you are willing to support papers with clearly novel contributions."
    ),
    "neutral": (
        "You are a neutral reviewer. You evaluate the paper using standard academic criteria "
        "without emphasizing any single aspect. You balance novelty, rigor, empirical evidence, "
        "and practical relevance evenly."
    ),
    "critical": (
        "You are a highly critical reviewer with strict standards for empirical rigor. "
        "You carefully scrutinize experimental design, baseline comparisons, ablations, "
        "and unsupported claims."
    ),
    "optimistic": (
        "You are a reviewer who emphasizes a paper's potential impact and promising direction. "
        "You focus on the broader significance and are generally supportive of papers with "
        "meaningful ideas even if some limitations remain."
    ),
    "pragmatic": (
        "You are a reviewer who prioritizes practical usefulness and real-world applicability. "
        "Practical utility matters more than theoretical elegance."
    ),
    "theoretical": (
        "You are a reviewer who prioritizes formal rigor and theoretical understanding. "
        "You look for principled justification, proofs, and guarantees. "
        "You are skeptical of methods relying primarily on heuristic evidence."
    ),
}

# Extended personas for Ablation 1 (N > 6)
PERSONAS_EXTENDED = {
    "empirical": (
        "You are a reviewer who prioritizes strong empirical validation. "
        "You expect comprehensive experiments, ablations, and comparisons on standard benchmarks. "
        "Theoretical contributions without empirical backing are insufficient."
    ),
    "clarity_focused": (
        "You are a reviewer who prioritizes clear exposition and reproducibility. "
        "You value papers that are well-written, with clear problem statements, "
        "well-described methods, and reproducible experiments."
    ),
    "impact_focused": (
        "You are a reviewer who evaluates papers based on their potential long-term impact "
        "on the field. You favor work that opens new research directions or enables "
        "significant downstream applications."
    ),
    "skeptical": (
        "You are a deeply skeptical reviewer who requires strong justification for every claim. "
        "You look for potential failure modes, negative results, and limitations "
        "that the authors may have overlooked or downplayed."
    ),
    "systems_focused": (
        "You are a reviewer who prioritizes computational efficiency, scalability, "
        "and engineering soundness. You evaluate whether the proposed method is "
        "practically deployable at scale."
    ),
    "interdisciplinary": (
        "You are a reviewer with broad interdisciplinary knowledge. "
        "You evaluate whether the paper adequately situates itself in related fields "
        "and whether insights from adjacent disciplines are properly leveraged."
    ),
}

# Axis definitions for Ablation 2
AXES = {
    "stance":    ["critical", "optimistic"],
    "domain":    ["theoretical", "novelty_focused"],
    "practical": ["pragmatic"],
}

ALL_PERSONAS = {**PERSONAS_BASE, **PERSONAS_EXTENDED}


# ─────────────────────────────────────────────
# 2. LLM helpers
# ─────────────────────────────────────────────

def call_llm(prompt: str, max_tokens: int = 800, max_retries: int = 3) -> str:
    for i in range(max_retries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                max_completion_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return r.choices[0].message.content
        except Exception as e:
            if i == max_retries - 1:
                raise
            time.sleep(2 ** i)


def parse_decision(text: str) -> str:
    t = text.upper()
    m = re.findall(r"RECOMMENDATION:\s*(ACCEPT|REJECT)", t)
    if m:
        return m[-1]
    m = re.findall(r"(?:FINAL\s+DECISION|DECISION|VERDICT):\s*(ACCEPT|REJECT)", t)
    if m:
        return m[-1]
    accept_count = len(re.findall(r"\bACCEPT\b", t))
    reject_count = len(re.findall(r"\bREJECT\b", t))
    if accept_count > reject_count:
        return "ACCEPT"
    if reject_count > accept_count:
        return "REJECT"
    return "UNKNOWN"


def generate_review(paper_text: str, persona_name: str, persona_prompt: str) -> str:
    prompt = (
        f"{persona_prompt}\n\n"
        "Write a detailed peer review for the following paper.\n\n"
        "Structure:\n"
        "1. Summary\n"
        "2. Strengths\n"
        "3. Weaknesses (indicate which are minor vs decision-critical)\n"
        "4. Questions / Suggestions\n"
        "5. Overall Assessment\n"
        "6. Recommendation Score: <1-10>\n\n"
        f"Paper:\n{paper_text[:12000]}"
    )
    return call_llm(prompt, max_tokens=3000)


def ac_decision(reviews: dict) -> tuple[str, str]:
    txt = (
        "You are an Area Chair at a top-tier ML venue.\n"
        "Synthesize the reviews and make a final recommendation.\n\n"
    )
    for i, (_, review) in enumerate(reviews.items(), 1):
        txt += f"[Reviewer {i}]\n{review}\n\n{'-'*60}\n\n"
    txt += (
        "Provide:\n"
        "1. Summary of consensus and disagreements\n"
        "2. Assessment of core contributions and fatal flaws\n"
        "3. Final decision\n\n"
        "End with EXACTLY one of:\n"
        "Recommendation: ACCEPT\n"
        "Recommendation: REJECT\n"
    )
    out = call_llm(txt, max_tokens=1500)
    return parse_decision(out), out


# ─────────────────────────────────────────────
# 3. Metrics
# ─────────────────────────────────────────────

def compute_metrics(decisions: list[str], label: str) -> dict:
    decs = [d for d in decisions if d != "UNKNOWN"]
    if not decs:
        return {}
    n     = len(decs)
    n_acc = decs.count("ACCEPT")
    p_accept = n_acc / n
    flip     = min(n_acc, n - n_acc) / n
    correct_dec = "ACCEPT" if label in ("strong_accept", "weak_accept") else "REJECT"
    accuracy    = decs.count(correct_dec) / n
    return {"p_accept": p_accept, "flip": flip, "accuracy": accuracy, "n": n}


def aggregate_metrics(all_paper_metrics: dict) -> dict:
    """all_paper_metrics: {pid: {label: str, metrics: dict}}"""
    by_label = defaultdict(list)
    for pid, d in all_paper_metrics.items():
        by_label[d["label"]].append(d["metrics"])

    result = {}
    for label, entries in by_label.items():
        result[label] = {
            "n":             len(entries),
            "mean_flip":     mean(e["flip"]     for e in entries),
            "mean_accuracy": mean(e["accuracy"] for e in entries),
            "mean_p_accept": mean(e["p_accept"] for e in entries),
        }

    sa = result.get("strong_accept", {})
    sr = result.get("strong_reject", {})
    if sa and sr:
        p_a_sa = sa["mean_p_accept"]
        p_a_sr = sr["mean_p_accept"]
        p_r_sr = 1 - p_a_sr
        result["quality_separation"] = p_a_sa - p_a_sr
        result["recoverability"]     = p_a_sa / p_r_sr if p_r_sr > 0 else float("nan")

    return result


# ─────────────────────────────────────────────
# 4. Baseline loader (shared by Ablation 1 & 2)
# ─────────────────────────────────────────────

def load_baseline_n6(baseline_path: str) -> dict:
    """
    Load panel_summary.json and convert to ablation format.
    Preserves existing reviews to avoid redundant generation.
    Returns: {pid: {label, panel_results, reviews}}
    """
    with open(baseline_path) as f:
        raw = json.load(f)
    converted = {}
    for pid, data in raw.items():
        label = data.get("label", data.get("quality_label", "unknown"))
        panel_results = [
            {"panel": pr["panel"], "decision": pr["decision"], "raw": pr.get("raw", "")}
            for pr in data["panel_results"]
            if pr["decision"] != "UNKNOWN"
        ]
        converted[pid] = {
            "label":         label,
            "panel_results": panel_results,
            "reviews":       data.get("reviews", {}),
        }
    return converted


# ─────────────────────────────────────────────
# 5. Ablation 1: Persona count scaling
# ─────────────────────────────────────────────

N_CONFIGS = {
    6:  list(PERSONAS_BASE.keys()),
    7:  list(PERSONAS_BASE.keys()) + ["empirical"],
    8:  list(PERSONAS_BASE.keys()) + ["empirical", "clarity_focused"],
    10: list(PERSONAS_BASE.keys()) + ["empirical", "clarity_focused", "impact_focused", "skeptical"],
    12: list(PERSONAS_BASE.keys()) + list(PERSONAS_EXTENDED.keys()),
}


def run_ablation1_scaling(
    papers: list,
    panels_per_paper: int = 20,
    baseline_path: str = "panel_summary.json",
    output_path: str = "ablation1_scaling.json",
    seed: int = 42,
):
    """
    Run N=12 once; post-hoc analysis filters by persona subset for each N.

    Strategy:
      - N=6 results reused from panel_summary.json (no re-generation)
      - Only panels containing at least one N>6 persona are newly run
      - panels_per_paper auto-capped at C(k,3) for the new-panel pool
      - raw AC output stored per panel
    """
    try:
        with open(output_path) as f:
            results = json.load(f)
    except Exception:
        results = {}

    n6_data          = load_baseline_n6(baseline_path)
    base_persona_set = set(N_CONFIGS[6])
    all_new_personas = [p for p in N_CONFIGS[12] if p not in base_persona_set]
    all_n12_panels   = list(itertools.combinations(N_CONFIGS[12], 3))
    new_panels       = [p for p in all_n12_panels
                        if any(x in all_new_personas for x in p)]
    max_new_panels   = len(new_panels)

    print(f"Loaded {len(n6_data)} papers from N=6 baseline: {baseline_path}")
    print(f"N=12 total panels : {len(all_n12_panels)}")
    print(f"New panels to run : {max_new_panels}  "
          f"(panels containing at least one N>6 persona)")
    print(f"panels_per_paper  : min({panels_per_paper}, {max_new_panels}) "
          f"= {min(panels_per_paper, max_new_panels)}")

    effective_k = min(panels_per_paper, max_new_panels)

    for i, paper in enumerate(papers):
        pid = paper["id"]
        if pid in results:
            print(f"  [SKIP] {pid}")
            continue

        n6 = n6_data.get(pid)
        if n6 is None:
            print(f"  [SKIP] {pid} — not in N=6 baseline")
            continue

        label = n6["label"]
        print(f"\n[{i+1}/{len(papers)}] {pid} ({label})")

        # Reuse existing reviews; generate only missing personas
        reviews = dict(n6.get("reviews", {}))
        needed  = {p for panel in new_panels for p in panel}
        for pname in needed:
            if pname not in reviews:
                print(f"  generating review: {pname}")
                reviews[pname] = generate_review(
                    paper["paper_text"], pname, ALL_PERSONAS[pname]
                )
                time.sleep(0.1)

        rng     = random.Random(seed + i)
        sampled = rng.sample(new_panels, effective_k)

        new_panel_results = []
        for panel in sampled:
            bundle       = {p: reviews[p] for p in panel}
            dec, raw_out = ac_decision(bundle)
            new_panel_results.append({
                "panel":    list(panel),
                "decision": dec,
                "raw":      raw_out,
            })
            print(f"  {list(panel)} -> {dec}")

        results[pid] = {
            "label":         label,
            "reviews":       reviews,
            "panel_results": n6["panel_results"] + new_panel_results,
        }

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    return results


def analyze_scaling(results: dict, n_configs: dict = N_CONFIGS):
    """
    Post-hoc analysis: for each N, keep only panels whose members all
    belong to that N's persona set, then compute metrics.
    """
    print(f"\n{'='*65}")
    print("ABLATION 1: Persona Count Scaling")
    print(f"{'N':>4}  {'panels_avg':>10}  {'QualSep':>8}  {'Recov':>7}  "
          f"{'SA_acc':>7}  {'SR_acc':>7}  {'SA_flip':>8}  {'SR_flip':>8}")
    print("-" * 65)

    summary = {}
    for n in sorted(n_configs.keys()):
        persona_set = set(n_configs[n])
        per_paper   = {}

        for pid, data in results.items():
            if not isinstance(data, dict):
                continue
            label         = data.get("label") or data.get("quality_label")
            panel_results = data.get("panel_results")
            if not label or not panel_results:
                continue
            filtered = [
                pr for pr in panel_results
                if all(p in persona_set for p in pr.get("panel", []))
                and pr.get("decision", "UNKNOWN") != "UNKNOWN"
            ]
            if not filtered:
                continue
            decisions            = [pr["decision"] for pr in filtered]
            metrics              = compute_metrics(decisions, label)
            metrics["n_panels"]  = len(filtered)
            per_paper[pid]       = {"label": label, "metrics": metrics}

        agg = aggregate_metrics(per_paper)
        qs  = agg.get("quality_separation", float("nan"))
        rc  = agg.get("recoverability",     float("nan"))
        sa  = agg.get("strong_accept", {})
        sr  = agg.get("strong_reject",  {})
        avg = (sum(per_paper[p]["metrics"]["n_panels"] for p in per_paper) / len(per_paper)
               if per_paper else 0.0)

        print(f"{n:>4}  {avg:>10.1f}  {qs:>8.3f}  {rc:>7.3f}  "
              f"{sa.get('mean_accuracy', float('nan')):>7.3f}  "
              f"{sr.get('mean_accuracy', float('nan')):>7.3f}  "
              f"{sa.get('mean_flip',     float('nan')):>8.3f}  "
              f"{sr.get('mean_flip',     float('nan')):>8.3f}")

        summary[n] = {"quality_separation": qs, "recoverability": rc,
                      "sa": sa, "sr": sr, "avg_panels": avg}
    return summary


# ─────────────────────────────────────────────
# 6. Ablation 2: Axis removal sensitivity
# ─────────────────────────────────────────────

AXIS_CONFIGS = {
    "full_6":           list(PERSONAS_BASE.keys()),                               # C(6,3)=20
    "remove_stance":    [p for p in PERSONAS_BASE if p not in AXES["stance"]],    # C(4,3)=4
    "remove_domain":    [p for p in PERSONAS_BASE if p not in AXES["domain"]],    # C(4,3)=4
    "remove_practical": [p for p in PERSONAS_BASE if p not in AXES["practical"]], # C(5,3)=10
}


def run_ablation2_axis(
    papers: list,
    axis_configs: dict = AXIS_CONFIGS,
    panels_per_paper: int = 20,
    baseline_path: str = "panel_summary.json",
    output_path: str = "ablation2_axis.json",
    seed: int = 42,
):
    """
    For each axis-removal config:
      - full_6: reused directly from panel_summary.json (no re-generation)
      - others: generate reviews for remaining personas, run all C(k,3) panels
      - panels_per_paper auto-capped at C(k,3) per config
      - raw AC output stored per panel result
    """
    try:
        with open(output_path) as f:
            results = json.load(f)
    except Exception:
        results = {}

    # Load N=6 baseline once
    n6_data = load_baseline_n6(baseline_path)
    print(f"Loaded {len(n6_data)} papers from N=6 baseline: {baseline_path}")

    for config_name, persona_names in axis_configs.items():
        if config_name not in results:
            results[config_name] = {}

        all_panels    = list(itertools.combinations(persona_names, 3))
        max_panels    = len(all_panels)
        effective_k   = min(panels_per_paper, max_panels)
        removed       = [p for p in PERSONAS_BASE if p not in persona_names]

        print(f"\n{'='*60}")
        print(f"Ablation 2: {config_name}")
        print(f"  Personas : {persona_names}")
        print(f"  Removed  : {removed if removed else '(none)'}")
        print(f"  C({len(persona_names)},3) = {max_panels} panels  "
              f"| panels_per_paper = min({panels_per_paper}, {max_panels}) = {effective_k}")

        # full_6: reuse baseline entirely, no review generation
        if config_name == "full_6":
            print("  [full_6] Reusing panel_summary.json — skipping review generation")
            for pid, n6 in n6_data.items():
                if pid in results[config_name]:
                    continue
                label         = n6["label"]
                panel_results = n6["panel_results"]   # already filtered UNKNOWN in loader
                decisions     = [pr["decision"] for pr in panel_results]
                metrics       = compute_metrics(decisions, label)
                results[config_name][pid] = {
                    "label":         label,
                    "panel_results": panel_results,
                    "metrics":       metrics,
                }
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            continue

        # Other configs: generate reviews for needed personas, run panels
        for i, paper in enumerate(papers):
            pid = paper["id"]
            if pid in results[config_name]:
                print(f"  [SKIP] {pid}")
                continue

            label = paper.get("quality_label", paper.get("label", "unknown"))
            print(f"  [{i+1}/{len(papers)}] {pid} ({label})")

            # Reuse existing reviews where possible
            existing_reviews = n6_data.get(pid, {}).get("reviews", {})
            reviews = dict(existing_reviews)
            for pname in persona_names:
                if pname not in reviews:
                    print(f"    generating review: {pname}")
                    reviews[pname] = generate_review(
                        paper["paper_text"], pname, PERSONAS_BASE[pname]
                    )
                    time.sleep(0.1)

            rng            = random.Random(seed + i)
            sampled_panels = rng.sample(all_panels, effective_k)

            panel_results = []
            for panel in sampled_panels:
                bundle       = {p: reviews[p] for p in panel}
                dec, raw_out = ac_decision(bundle)
                panel_results.append({
                    "panel":    list(panel),
                    "decision": dec,
                    "raw":      raw_out,     # stored for reproducibility
                })
                print(f"    {list(panel)} -> {dec}")

            decisions = [pr["decision"] for pr in panel_results]
            metrics   = compute_metrics(decisions, label)

            results[config_name][pid] = {
                "label":         label,
                "panel_results": panel_results,
                "metrics":       metrics,
            }

            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)

    # Print summary
    print(f"\n{'='*75}")
    print("ABLATION 2 RESULTS: Axis Removal Sensitivity")
    print(f"{'Config':<22}  {'panels_avg':>10}  {'QualSep':>8}  {'Recov':>7}  "
          f"{'SA_acc':>7}  {'SR_acc':>7}  {'SA_flip':>8}  {'SR_flip':>8}")
    print("-" * 75)

    baseline_agg = None
    for config_name in ["full_6", "remove_stance", "remove_domain", "remove_practical"]:
        if config_name not in results:
            continue
        per_paper = {
            pid: {"label": d["label"], "metrics": d["metrics"]}
            for pid, d in results[config_name].items()
            if "metrics" in d
        }
        agg = aggregate_metrics(per_paper)
        if config_name == "full_6":
            baseline_agg = agg

        qs  = agg.get("quality_separation", float("nan"))
        rc  = agg.get("recoverability",     float("nan"))
        sa  = agg.get("strong_accept", {})
        sr  = agg.get("strong_reject",  {})
        avg = (sum(d["metrics"].get("n", 0) for d in results[config_name].values()
                   if "metrics" in d) / max(len(per_paper), 1))

        if baseline_agg and config_name != "full_6":
            dqs = qs - baseline_agg.get("quality_separation", 0)
            dsa = (sa.get("mean_accuracy", 0)
                   - baseline_agg.get("strong_accept", {}).get("mean_accuracy", 0))
            suffix = f"  dqs={dqs:+.3f}  dsa={dsa:+.3f}"
        else:
            suffix = "  (baseline)"

        print(f"{config_name:<22}  {avg:>10.1f}  {qs:>8.3f}  {rc:>7.3f}  "
              f"{sa.get('mean_accuracy', float('nan')):>7.3f}  "
              f"{sr.get('mean_accuracy', float('nan')):>7.3f}  "
              f"{sa.get('mean_flip',     float('nan')):>8.3f}  "
              f"{sr.get('mean_flip',     float('nan')):>8.3f}"
              f"{suffix}")

    return results


# ─────────────────────────────────────────────
# 7. Paper loader (all papers, no sampling)
# ─────────────────────────────────────────────

def load_all_papers(data_path: str, seed: int = 42) -> list:
    """
    Load all papers from data_path without sampling.
    Shuffled for consistent ordering across runs.
    """
    random.seed(seed)
    with open(data_path) as f:
        all_papers = json.load(f)

    by_label = defaultdict(list)
    for p in all_papers:
        lbl = p.get("quality_label", p.get("label", "unknown"))
        by_label[lbl].append(p)

    print(f"Loaded {len(all_papers)} papers from {data_path}")
    for lbl, ps in sorted(by_label.items()):
        print(f"  {lbl:<20}: {len(ps)}")

    random.shuffle(all_papers)
    return all_papers


# ─────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    DATA_PATH     = "deepreview_clean.json"
    BASELINE_PATH = "panel_summary.json"

    papers = load_all_papers(DATA_PATH)

    print("\n" + "=" * 60)
    print("Running Ablation 1: N=12 single run + post-hoc N scaling analysis")
    print("  N=6 panels reused from panel_summary.json")
    print("  Only new-persona panels added for N=12")
    print("=" * 60)
    abl1_results = run_ablation1_scaling(
        papers,
        panels_per_paper=20,
        baseline_path=BASELINE_PATH,
        output_path="ablation1_scaling.json",
    )
    analyze_scaling(abl1_results, n_configs=N_CONFIGS)

    print("\n" + "=" * 60)
    print("Running Ablation 2: Axis Removal Sensitivity")
    print("  full_6 reused from panel_summary.json")
    print("  panels_per_paper auto-capped at C(k,3) per config")
    print("=" * 60)
    run_ablation2_axis(
        papers,
        axis_configs=AXIS_CONFIGS,
        panels_per_paper=20,
        baseline_path=BASELINE_PATH,
        output_path="ablation2_axis.json",
    )