"""
Paper Domain Classifier + Domain AR Calculator
================================================
Three-stage domain classification:
  Stage 1 : OpenReview API → Keywords field → keyword heuristic
  Stage 2 : OpenReview API → Primary Area field → area heuristic (fallback)
  Stage 3 : Abstract → GPT-4o LLM classifier (fallback when 1+2 fail)

Then computes persona-level domain AR on panel_summary.json.

Usage:
  pip install openai tqdm requests
  python classify_domain_ar.py panel_summary.json
  python classify_domain_ar.py panel_summary.json --checkpoint domain_labels.json
  python classify_domain_ar.py panel_summary.json --skip-classify   # use saved labels only
"""

import json, re, time, sys, argparse, requests
from collections import defaultdict, Counter
import numpy as np
from openai import OpenAI

client = OpenAI()
MODEL  = "gpt-4o"   # Stage-3 LLM classifier

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 & 2 — Keyword / Primary-Area heuristics
# ─────────────────────────────────────────────────────────────────────────────

# theoretical takes precedence when both match
THEORETICAL_KW = [
    "convergence", "regret bound", "generalization bound", "pac learning",
    "sample complexity", "optimization theory", "minimax", "statistical learning",
    "information theory", "lower bound", "upper bound", "complexity analysis",
    "formal analysis", "formal proof", "theoretical analysis", "theorem",
    "learnability", "vc dimension", "rademacher", "approximation theory",
    "differential privacy", "online learning theory",
]

EMPIRICAL_KW = [
    "benchmark", "dataset", "image classification", "object detection",
    "language model", "fine-tuning", "fine tuning", "transfer learning",
    "generation", "large language model", "llm", "pretraining", "pre-training",
    "vision-language", "multimodal", "instruction tuning", "rlhf",
    "reinforcement learning from human feedback", "evaluation", "scaling",
    "nlp", "natural language processing", "computer vision", "speech recognition",
    "text classification", "question answering", "summarization", "retrieval",
]

THEORETICAL_AREA = [
    "theory", "optimization", "learning theory", "statistical",
    "information theory", "differential privacy",
]

EMPIRICAL_AREA = [
    "benchmark", "empirical", "applications", "nlp", "computer vision",
    "speech", "multimodal", "generation", "alignment", "safety",
    "fairness", "societal", "systems",
]


def _match(text: str, patterns: list[str]) -> bool:
    t = text.lower()
    return any(p in t for p in patterns)


def classify_by_keywords(keywords: list[str]) -> str | None:
    """
    Stage 1: keyword list from OpenReview metadata.
    Returns 'theoretical', 'empirical', or None (no match).
    theoretical takes precedence.
    """
    joined = " , ".join(keywords).lower()
    is_theory = _match(joined, THEORETICAL_KW)
    is_empirical = _match(joined, EMPIRICAL_KW)
    if is_theory:
        return "theoretical"
    if is_empirical:
        return "empirical"
    return None


def classify_by_primary_area(area: str) -> str | None:
    """
    Stage 2: Primary Area string from OpenReview.
    Returns 'theoretical', 'empirical', or None.
    """
    if not area:
        return None
    is_theory = _match(area, THEORETICAL_AREA)
    is_empirical = _match(area, EMPIRICAL_AREA)
    if is_theory:
        return "theoretical"
    if is_empirical:
        return "empirical"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# OpenReview API
# ─────────────────────────────────────────────────────────────────────────────

OR_BASE = "https://api2.openreview.net"   # v2 API (ICLR 2024+ / NeurIPS 2024+)
OR_BASE_V1 = "https://api.openreview.net"  # v1 API (older venues)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "domain-classifier/1.0"})


def _or_get(endpoint: str, params: dict, base: str = OR_BASE,
            retries: int = 3) -> dict | None:
    url = base + endpoint
    for i in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=15)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if i == retries - 1:
                print(f"    [OR API error] {url} {params} → {e}")
                return None
            time.sleep(2 ** i)
    return None


def fetch_openreview_meta(paper_id: str) -> dict:
    """
    Fetch OpenReview submission note for paper_id (forum id or submission number).
    Returns dict with keys: keywords (list), primary_area (str), abstract (str).
    Tries v2 API first, then v1.
    """
    result = {"keywords": [], "primary_area": "", "abstract": ""}

    for base in [OR_BASE, OR_BASE_V1]:
        data = _or_get("/notes", {"forum": paper_id, "details": "original"}, base=base)
        if not data:
            continue
        notes = data.get("notes", [])
        if not notes:
            # v2 may wrap differently
            notes = data.get("notes") or []
        for note in notes:
            content = note.get("content", {})
            # content values may be {"value": ...} dicts (v2) or plain strings (v1)
            def _val(x):
                if isinstance(x, dict):
                    return x.get("value", "")
                return x or ""

            kw = _val(content.get("keywords", ""))
            if isinstance(kw, list):
                result["keywords"] = [str(k) for k in kw]
            elif isinstance(kw, str) and kw:
                result["keywords"] = [k.strip() for k in kw.split(",") if k.strip()]

            result["primary_area"] = _val(content.get("primary_area", ""))
            result["abstract"]     = _val(content.get("abstract", ""))[:2000]

            if result["keywords"] or result["primary_area"] or result["abstract"]:
                return result

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — LLM classifier (GPT-4o)
# ─────────────────────────────────────────────────────────────────────────────

CLASSIFY_PROMPT = """\
Classify this ML/AI research paper as one of three types based on its primary contribution:

  empirical   - Main contribution is experimental results, benchmarks, datasets,
                or demonstrating that a method works in practice.
                Includes: new architectures evaluated empirically, NLP/CV systems,
                training improvements, scaling studies.

  theoretical - Main contribution is formal analysis, proofs, convergence guarantees,
                complexity analysis, or theoretical frameworks.
                Includes: papers whose core claims require mathematical proof.

  other       - Survey, position paper, tool/system paper, or unclear.

Paper abstract/summary:
{text}

Respond with ONLY one word: empirical, theoretical, or other."""


def classify_by_llm(text: str, retries: int = 3) -> str:
    """Stage 3: LLM fallback using GPT-4o."""
    if not text.strip():
        return "other"
    prompt = CLASSIFY_PROMPT.format(text=text[:1500])
    for i in range(retries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                max_completion_tokens=10,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            label = (r.choices[0].message.content or "").strip().lower()
            if label in ("empirical", "theoretical", "other"):
                return label
            return "other"
        except Exception as e:
            if i == retries - 1:
                print(f"    [LLM error] {e}")
                return "other"
            time.sleep(2 ** i)
    return "other"


# ─────────────────────────────────────────────────────────────────────────────
# Main classification pipeline
# ─────────────────────────────────────────────────────────────────────────────

def get_paper_id(pid: str, paper: dict) -> str:
    """Best-effort extraction of OpenReview forum/paper ID from panel entry."""
    # 1. explicit field
    for key in ["openreview_id", "forum_id", "paper_id", "id"]:
        if paper.get(key):
            return str(paper[key])
    # 2. pid itself might be the forum id (alphanumeric, ~12 chars)
    if re.match(r'^[A-Za-z0-9_\-]{8,20}$', pid):
        return pid
    return ""


def get_fallback_text(paper: dict) -> str:
    """Extract best text for LLM fallback from panel entry."""
    reviews = paper.get("reviews", {})
    for key in ["neutral", "advocate", "pragmatic"]:
        if key in reviews:
            return reviews[key][:1500]
    if reviews:
        return list(reviews.values())[0][:1500]
    return ""


def classify_paper_full(pid: str, paper: dict,
                         or_cache: dict,
                         debug: bool = False) -> tuple[str, str]:
    """
    Returns (label, stage) where stage in {'keyword','area','llm','cache'}.
    or_cache is updated in-place with fetched OpenReview metadata.
    """
    paper_id = get_paper_id(pid, paper)

    # ── Fetch OpenReview metadata (with cache) ──
    meta = {"keywords": [], "primary_area": "", "abstract": ""}
    if paper_id:
        if paper_id in or_cache:
            meta = or_cache[paper_id]
            stage_prefix = "cache"
        else:
            meta = fetch_openreview_meta(paper_id)
            or_cache[paper_id] = meta
            stage_prefix = "fetch"
            time.sleep(0.25)   # rate-limit courtesy
    else:
        stage_prefix = "no_id"

    if debug:
        kw_preview = ", ".join(meta["keywords"][:4]) or "—"
        area_preview = meta["primary_area"][:60] or "—"
        print(f"    [OR {stage_prefix}] kw=[{kw_preview}]  area=[{area_preview}]")

    # Stage 1: Keywords
    if meta["keywords"]:
        label = classify_by_keywords(meta["keywords"])
        if label:
            return label, "keyword"

    # Stage 2: Primary Area
    if meta["primary_area"]:
        label = classify_by_primary_area(meta["primary_area"])
        if label:
            return label, "area"

    # Stage 3: LLM on abstract (prefer OpenReview abstract, fallback to review text)
    text = meta["abstract"] or get_fallback_text(paper)
    label = classify_by_llm(text)
    return label, "llm"


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


def save_json(data, path: str):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# classify_all
# ─────────────────────────────────────────────────────────────────────────────

def classify_all(panel: dict,
                 checkpoint_path: str,
                 or_cache_path: str = "or_meta_cache.json",
                 debug_n: int = 10) -> dict:
    labels    = load_json(checkpoint_path)
    or_cache  = load_json(or_cache_path)
    pids_todo = [pid for pid in panel if pid not in labels]

    print(f"[Classify] Total={len(panel)}  Done={len(labels)}  Remaining={len(pids_todo)}")
    print(f"  OR cache entries: {len(or_cache)}")

    stage_counts = Counter()

    # ── Debug block ──
    debug_pids   = pids_todo[:debug_n]
    regular_pids = pids_todo[debug_n:]

    if debug_pids:
        print(f"\n[DEBUG] First {len(debug_pids)} papers:")
        print("─" * 75)
        for pid in debug_pids:
            paper = panel[pid]
            gt    = paper.get("original_label") or paper.get("label", "?")
            label, stage = classify_paper_full(pid, paper, or_cache, debug=True)
            labels[pid] = label
            stage_counts[stage] += 1
            preview = get_fallback_text(paper)[:100].replace("\n", " ")
            print(f"  {pid[:8]} GT={gt:<16} stage={stage:<8} → {label:<12} | {preview}…")
        print("─" * 75)
        save_json(labels, checkpoint_path)
        save_json(or_cache, or_cache_path)

    # ── Regular batch ──
    try:
        from tqdm import tqdm
        iterator = tqdm(regular_pids, desc="Classifying")
    except ImportError:
        iterator = regular_pids

    for i, pid in enumerate(iterator):
        paper = panel[pid]
        label, stage = classify_paper_full(pid, paper, or_cache, debug=False)
        labels[pid] = label
        stage_counts[stage] += 1

        if (i + 1) % 50 == 0:
            save_json(labels, checkpoint_path)
            save_json(or_cache, or_cache_path)
            dist = Counter(labels.values())
            print(f"  [Progress {len(labels)}/{len(panel)}] "
                  f"emp={dist['empirical']} "
                  f"theo={dist['theoretical']} "
                  f"other={dist['other']} | "
                  f"stages={dict(stage_counts)}")

    save_json(labels, checkpoint_path)
    save_json(or_cache, or_cache_path)

    # ── Summary ──
    dist  = Counter(labels.values())
    total = len(labels)
    print(f"\n[Classify] Done.  OR cache saved → {or_cache_path}")
    print(f"\n  Label distribution (n={total}):")
    for k in ["empirical", "theoretical", "other"]:
        print(f"    {k:<14}: {dist[k]:>4}  ({dist[k]/total:.1%})")
    print(f"\n  Stage breakdown:")
    for s, c in stage_counts.most_common():
        print(f"    {s:<10}: {c:>4}  ({c/total:.1%})")

    # ── GT × Domain cross-tab ──
    gt_domain = defaultdict(Counter)
    for pid, lbl in labels.items():
        gt = panel.get(pid, {}).get("original_label") or panel.get(pid, {}).get("label", "")
        if gt:
            gt_domain[gt][lbl] += 1
    print(f"\n  GT × Domain cross-tab:")
    print(f"  {'GT':<20} {'emp':>5} {'theo':>5} {'other':>6} {'emp%':>7}")
    for gt in ["strong_accept", "weak_accept", "weak_reject", "strong_reject"]:
        c = gt_domain[gt]
        t = sum(c.values())
        if t == 0:
            continue
        print(f"  {gt:<20} {c['empirical']:>5} {c['theoretical']:>5} "
              f"{c['other']:>6} {c['empirical']/t:.1%}")

    # ── Sanity warnings ──
    emp_pct  = dist["empirical"] / total
    theo_pct = dist["theoretical"] / total
    if emp_pct > 0.85:
        print(f"\n  [WARN] empirical={emp_pct:.1%} — possibly too skewed")
    if theo_pct < 0.10:
        print(f"\n  [WARN] theoretical={theo_pct:.1%} — suspiciously low")

    return labels


# ─────────────────────────────────────────────────────────────────────────────
# Domain AR computation
# ─────────────────────────────────────────────────────────────────────────────

GT_ACCEPT  = {"strong_accept", "weak_accept"}
GT_ORDER   = ["strong_accept", "weak_accept", "weak_reject", "strong_reject"]
GT_SHORT   = {"strong_accept": "SA", "weak_accept": "WA",
              "weak_reject": "WR", "strong_reject": "SR"}
WEAKNESS_IDS = ["W1", "W2", "W3", "W4"]

PERSONAS = [
    "novelty_focused", "neutral", "harsh",
    "advocate", "pragmatic", "theoretical",
    "critical", "optimistic",
]
PERSONA_SHORT = {
    "novelty_focused": "Novelty",
    "neutral":         "Neutral",
    "harsh":           "Harsh",
    "advocate":        "Advocate",
    "pragmatic":       "Pragmatic",
    "theoretical":     "Theory",
    "critical":        "Critical",
    "optimistic":      "Optimistic",
}


def compute_domain_ar(panel: dict, labels: dict) -> dict:
    store = defaultdict(lambda: {
        "empirical":     [],
        "theoretical":   [],
        "emp_gt":        defaultdict(list),
        "tho_gt":        defaultdict(list),
        "strong_accept": [], "weak_accept": [],
        "weak_reject":   [], "strong_reject": [],
    })

    for pid, p in panel.items():
        orig_label = p.get("original_label") or p.get("label", "")
        if not orig_label:
            continue
        domain = labels.get(pid, "other")

        for result in p.get("panel_results", []):
            dec = result.get("decision", "")
            if not dec:
                continue
            acc = 1 if dec == "ACCEPT" else 0
            panel_personas = result.get("panel", [])

            for persona in panel_personas:
                s = store[persona]
                # GT accuracy
                if orig_label in GT_ACCEPT:
                    s[orig_label].append(acc)
                else:
                    s[orig_label].append(1 - acc)   # correct = reject

                # Raw domain accept rate
                if domain in ("empirical", "theoretical"):
                    s[domain].append(acc)
                    if domain == "empirical":
                        s["emp_gt"][orig_label].append(acc)
                    else:
                        s["tho_gt"][orig_label].append(acc)

    return store


def gt_controlled_ar(gt_buckets: dict, gt_weights: dict) -> float:
    weighted_sum = 0.0
    weight_used  = 0.0
    for gt, w in gt_weights.items():
        vals = gt_buckets.get(gt, [])
        if len(vals) < 2:
            continue
        weighted_sum += np.mean(vals) * w
        weight_used  += w
    if weight_used < 0.1:
        return float("nan")
    return weighted_sum / weight_used


# ─────────────────────────────────────────────────────────────────────────────
# Print results
# ─────────────────────────────────────────────────────────────────────────────

def print_results(store: dict, labels: dict, panel: dict):
    label_counts = Counter(labels.values())
    print(f"\nDomain distribution (n={len(labels)}):")
    for k in ["empirical", "theoretical", "other"]:
        print(f"  {k:<12}: {label_counts.get(k, 0)}")

    gt_counts = Counter(
        (p.get("original_label") or p.get("label", ""))
        for p in panel.values()
        if (p.get("original_label") or p.get("label", ""))
    )
    print(f"\nGT distribution:")
    for k in GT_ORDER:
        print(f"  {k:<18}: {gt_counts.get(k, 0)}")

    total = sum(gt_counts.values())
    gt_weights = {k: gt_counts.get(k, 0) / total for k in GT_ORDER}
    print(f"\nGT weights for controlled AR: "
          + ", ".join(f"{GT_SHORT[k]}={v:.2f}" for k, v in gt_weights.items()))

    def m(lst):
        return f"{np.mean(lst)*100:.1f}" if len(lst) >= 3 else "—"

    def mc(val):
        return f"{val*100:.1f}" if val == val else "—"

    # ── Table 1: Raw domain AR ──────────────────────────────────────────────
    print("\n" + "=" * 95)
    print("Persona × GT Accuracy (%) + Raw Domain Accept Rate (%)")
    print("=" * 95)
    print(f"{'Persona':<14} {'SA':>6} {'WA':>6} {'WR':>6} {'SR':>6}  "
          f"{'Emp(raw)':>9} {'Tho(raw)':>9}  n_emp n_tho")
    print("─" * 85)
    for persona in PERSONAS:
        s = store.get(persona)
        if not s:
            continue
        short = PERSONA_SHORT.get(persona, persona)
        print(f"{short:<14} "
              f"{m(s['strong_accept']):>6} {m(s['weak_accept']):>6} "
              f"{m(s['weak_reject']):>6} {m(s['strong_reject']):>6}  "
              f"{m(s['empirical']):>9} {m(s['theoretical']):>9}  "
              f"{len(s['empirical']):>5} {len(s['theoretical']):>5}")

    # ── Table 2: GT-controlled domain AR ───────────────────────────────────
    print("\n" + "=" * 95)
    print("Persona × GT Accuracy (%) + GT-Controlled Domain Accept Rate (%)")
    print("(Controlled: per-GT accept rates reweighted to global GT distribution)")
    print("=" * 95)
    print(f"{'Persona':<14} {'SA':>6} {'WA':>6} {'WR':>6} {'SR':>6}  "
          f"{'Emp(ctrl)':>10} {'Tho(ctrl)':>10}  {'Bias(E-T)':>10}")
    print("─" * 85)

    ctrl_emp_vals, ctrl_tho_vals = [], []
    for persona in PERSONAS:
        s = store.get(persona)
        if not s:
            continue
        short = PERSONA_SHORT.get(persona, persona)
        c_emp  = gt_controlled_ar(s["emp_gt"], gt_weights)
        c_tho  = gt_controlled_ar(s["tho_gt"], gt_weights)
        bias   = (c_emp - c_tho) if (c_emp == c_emp and c_tho == c_tho) else float("nan")
        bias_s = f"{bias*100:+.1f}" if bias == bias else "—"
        if c_emp == c_emp:
            ctrl_emp_vals.append(c_emp)
        if c_tho == c_tho:
            ctrl_tho_vals.append(c_tho)
        print(f"{short:<14} "
              f"{m(s['strong_accept']):>6} {m(s['weak_accept']):>6} "
              f"{m(s['weak_reject']):>6} {m(s['strong_reject']):>6}  "
              f"{mc(c_emp):>10} {mc(c_tho):>10}  {bias_s:>10}")

    print("─" * 85)
    if ctrl_emp_vals and ctrl_tho_vals:
        me = np.mean(ctrl_emp_vals)
        mt = np.mean(ctrl_tho_vals)
        se = np.std(ctrl_emp_vals)
        st = np.std(ctrl_tho_vals)
        print(f"{'Mean':<14} {'':>6} {'':>6} {'':>6} {'':>6}  "
              f"{me*100:>10.1f} {mt*100:>10.1f}  {(me-mt)*100:>+10.1f}")
        print(f"{'Std':<14} {'':>6} {'':>6} {'':>6} {'':>6}  "
              f"{se*100:>10.1f} {st*100:>10.1f}")

    print("\nNote: Controlled AR removes GT distribution bias by reweighting "
          "per-GT accept rates to the global GT distribution.")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", default="panel_summary.json", nargs="?")
    parser.add_argument("--checkpoint",    default="domain_labels.json")
    parser.add_argument("--or-cache",      default="or_meta_cache.json",
                        help="Cache file for OpenReview metadata (avoids re-fetching)")
    parser.add_argument("--skip-classify", action="store_true",
                        help="Skip classification, load existing checkpoint only")
    parser.add_argument("--debug-n",       type=int, default=10,
                        help="Number of papers to classify in verbose debug mode")
    args = parser.parse_args()

    print(f"Loading {args.data_path} ...")
    with open(args.data_path) as f:
        panel = json.load(f)
    print(f"  {len(panel)} papers loaded")

    # ── Step 1: Classify ────────────────────────────────────────────────────
    if args.skip_classify:
        labels = load_json(args.checkpoint)
        print(f"[Skip classify] Loaded {len(labels)} labels from {args.checkpoint}")
    else:
        labels = classify_all(
            panel,
            checkpoint_path=args.checkpoint,
            or_cache_path=args.or_cache,
            debug_n=args.debug_n,
        )

    if not labels:
        print("[ERROR] No labels available. Run without --skip-classify first.")
        sys.exit(1)

    # ── Step 2: Domain AR ───────────────────────────────────────────────────
    print("\n[Computing domain AR ...]")
    store = compute_domain_ar(panel, labels)

    # ── Step 3: Print ───────────────────────────────────────────────────────
    print_results(store, labels, panel)

    # ── Save ────────────────────────────────────────────────────────────────
    save_json(
        {k: dict(v) for k, v in store.items()},
        "domain_ar_results.json",
    )
    print("\nResults saved → domain_ar_results.json")


if __name__ == "__main__":
    main()