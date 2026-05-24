"""
SAGE Pipeline
=============
Pipeline:
  Evidence Extraction  -> extract claim-evidence pairs from reviews
  Module 1             -> Evidence-Framing Calibration
  Module 2             -> Evaluation Policy Generation
  Aggregation          -> Fj + pi -> ACCEPT/REJECT
"""

import json, re, time, sys, random, itertools
from dataclasses import dataclass, field

from openai import OpenAI

client = OpenAI()

MODEL_MINI = "gpt-4o-mini"
MODEL_AC   = "gpt-5.4"

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def call(prompt: str, system: str = "", max_tokens: int = 1500,
         model: str = MODEL_MINI) -> str:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    r = client.chat.completions.create(
        model=model,
        max_completion_tokens=max_tokens,
        temperature=0.0,
        messages=msgs,
    )
    return (r.choices[0].message.content or "").strip()

def parse_json(raw: str) -> dict:
    raw = re.sub(r"```(?:json)?\s*", "", raw, flags=re.DOTALL).strip().strip("`")
    try:
        return json.loads(raw)
    except:
        m = re.search(r'\{[\s\S]*\}', raw)
        if m:
            try:
                return json.loads(m.group())
            except:
                pass
    return {}

# ─────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────

@dataclass
class Review:
    persona: str
    text: str

@dataclass
class Claim:
    claim_id: str
    claim_type: str          # positive / negative / neutral
    content: str
    evidence: str
    evidence_status: str     # supported / unsupported
    reviewer_id: str

@dataclass
class CalibratedClaim:
    content: str
    claim_type: str
    raw_severity: int
    calibrated_severity: int
    calibration_reason: str
    evidence_supported: bool
    supporting_reviewers: list
    contesting_reviewers: list
    # filled by aggregation
    is_criterion_relevant: bool = True
    neg_contribution: float = 0.0

@dataclass
class ExtractionOutput:
    claims_by_reviewer: dict     # {reviewer_id: [Claim]}

@dataclass
class Module1Output:
    reviewer_tendencies: dict
    calibrated_claims: list      # [CalibratedClaim]

@dataclass
class Module2Output:
    contribution_type: str
    primary_value_proposition: str
    required_criteria: list

@dataclass
class AggregationOutput:
    criterion_relevant_claims: list
    criterion_irrelevant_claims: list
    aggregate_pressure: str
    decision: str
    decision_rationale: str
    meta_review: str = ""


# ─────────────────────────────────────────────
# Evidence Extraction Prompt
# ─────────────────────────────────────────────

EXTRACTION_PROMPT = """\
You are extracting claims and their supporting evidence from peer reviews
of a research paper.

Reviews:
{reviews_text}

For each reviewer, extract all distinct claims they make about the paper.
For each claim, identify the supporting text the reviewer provides as evidence.

Rules:
- A claim is any assertion about the paper's quality, contribution, or limitations.
- Evidence is the specific text, result, or observation the reviewer cites
  to support the claim.
- If no evidence is provided, mark as unsupported.
- Do not interpret or evaluate claims. Extract only what is explicitly stated.
- Keep claims atomic: one concern per claim.

Output ONLY this JSON:
{{
  "reviewers": [
    {{
      "reviewer_id": "<persona>",
      "claims": [
        {{
          "claim_id": "<persona>_<index>",
          "claim_type": "positive|negative|neutral",
          "content": "<exact claim text>",
          "evidence": "<supporting text from review, or 'none'>",
          "evidence_status": "supported|unsupported"
        }}
      ]
    }}
  ]
}}"""

def run_extraction(reviews: list) -> ExtractionOutput:
    reviews_text = "\n\n".join(
        f"[{r.persona}]:\n{r.text[:3000]}" for r in reviews
    )
    raw = call(
        EXTRACTION_PROMPT.replace("{reviews_text}", reviews_text),
        max_tokens=3000, model=MODEL_MINI
    )
    d = parse_json(raw)

    claims_by_reviewer = {}
    for rev in d.get("reviewers", []):
        rid = rev.get("reviewer_id", "unknown")
        claims = []
        for item in rev.get("claims", []):
            claims.append(Claim(
                claim_id        = item.get("claim_id", ""),
                claim_type      = item.get("claim_type", "neutral"),
                content         = item.get("content", ""),
                evidence        = item.get("evidence", "none"),
                evidence_status = item.get("evidence_status", "unsupported"),
                reviewer_id     = rid,
            ))
        claims_by_reviewer[rid] = claims

    return ExtractionOutput(claims_by_reviewer=claims_by_reviewer)


# ─────────────────────────────────────────────
# Module 1: Evidence-Framing Calibration
# ─────────────────────────────────────────────

MODULE1_PROMPT = """\
You are calibrating claim severity in peer reviews for a research paper.

Extracted claims by reviewer:
{claims_text}

Work in two steps.

STEP 1: Infer each reviewer's evaluative tendency from their writing style only.
  Look for:
  (a) Escalation: uses "fatal", "critical", "fundamentally flawed" for weak evidence
  (b) Underplaying: uses "minor", "addressable" for significant issues

STEP 2: For each distinct claim (merge duplicates across reviewers),
assign a calibrated severity.

Severity scale: 0=minor, 1=addressable, 2=moderate, 3=significant, 4=fundamental

Calibration rules:
  - Reduce severity only when framing intensity substantially exceeds cited evidence.
  - If a reviewer cites specific evidence, severity is justified—do NOT reduce.
  - Increase severity when a concern is mentioned casually but the underlying
    issue is clearly significant given the cited evidence.
  - For claims raised by multiple reviewers, apply evidence-weighted consensus.

Output ONLY this JSON:
{{
  "reviewer_tendencies": {{
    "<reviewer_id>": {{
      "severity_bias": "escalates|neutral|underplays",
      "reasoning": "<one sentence>"
    }}
  }},
  "calibrated_claims": [
    {{
      "content": "<claim, neutral description>",
      "claim_type": "positive|negative|neutral",
      "raw_severity": <0-4>,
      "calibrated_severity": <0-4>,
      "calibration_reason": "<why adjusted, or 'justified: specific evidence cited'>",
      "evidence_supported": <true|false>,
      "supporting_reviewers": ["<reviewer_id>"],
      "contesting_reviewers": ["<reviewer_id>"]
    }}
  ]
}}"""

def run_module1(extraction: ExtractionOutput) -> Module1Output:
    lines = []
    for rid, claims in extraction.claims_by_reviewer.items():
        lines.append(f"[{rid}]")
        for c in claims:
            ev = f"evidence: {c.evidence}" if c.evidence_status == "supported" else "evidence: none"
            lines.append(f"  - [{c.claim_type}] {c.content} ({ev})")
    claims_text = "\n".join(lines)

    raw = call(
        MODULE1_PROMPT.replace("{claims_text}", claims_text),
        max_tokens=3000, model=MODEL_MINI
    )
    d = parse_json(raw)

    calibrated = []
    for item in d.get("calibrated_claims", []):
        calibrated.append(CalibratedClaim(
            content              = item.get("content", ""),
            claim_type           = item.get("claim_type", "negative"),
            raw_severity         = item.get("raw_severity", 2),
            calibrated_severity  = item.get("calibrated_severity", 2),
            calibration_reason   = item.get("calibration_reason", "no adjustment"),
            evidence_supported   = item.get("evidence_supported", False),
            supporting_reviewers = item.get("supporting_reviewers", []),
            contesting_reviewers = item.get("contesting_reviewers", []),
        ))

    return Module1Output(
        reviewer_tendencies = d.get("reviewer_tendencies", {}),
        calibrated_claims   = calibrated,
    )


# ─────────────────────────────────────────────
# Module 2: Evaluation Policy Generation
# ─────────────────────────────────────────────

MODULE2_PROMPT = """\
You are determining the evaluation standard appropriate for this paper.

Paper summary:
{paper_summary}

From the paper's abstract and introduction, determine:
  (1) contribution type: empirical / theoretical / methodological / algorithmic / mixed
  (2) primary value proposition
  (3) required evaluation criteria for this contribution type

Output ONLY this JSON:
{{
  "contribution_type": "<type>",
  "primary_value_proposition": "<one sentence>",
  "required_criteria": [
    {{
      "criterion": "<criterion name>",
      "why_required": "<why this matters for this contribution type>"
    }}
  ]
}}"""

def run_module2(paper_summary: str) -> Module2Output:
    raw = call(
        MODULE2_PROMPT.replace("{paper_summary}", paper_summary[:1200]),
        max_tokens=1000, model=MODEL_AC
    )
    d = parse_json(raw)

    return Module2Output(
        contribution_type         = d.get("contribution_type", "mixed"),
        primary_value_proposition = d.get("primary_value_proposition", ""),
        required_criteria         = d.get("required_criteria", []),
    )


# ─────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────

AGGREGATION_PROMPT = """\
You are an Area Chair making a final accept/reject decision.

You are given calibrated claims (Fj) from Module 1
and evaluation policy (pi) from Module 2.

Contribution type: {contribution_type}
Primary value proposition: {primary_value_proposition}
Required criteria (pi): {required_criteria}

Calibrated claims (Fj):
{claims_text}

For each calibrated claim:
  - Classify as criterion_relevant or criterion_irrelevant with respect to pi.
  - Criterion-irrelevant claims carry zero weight regardless of calibrated severity.

Based on criterion-relevant claims only, judge overall negative pressure:
high / medium / low.

Produce a final binary decision.

Output ONLY this JSON:
{{
  "criterion_relevant_claims": ["<claim content>"],
  "criterion_irrelevant_claims": ["<claim content>"],
  "aggregate_pressure": "high|medium|low",
  "decision": "ACCEPT|REJECT",
  "decision_rationale": "<3-5 sentences>"
}}"""

def run_aggregation(
    module1: Module1Output,
    module2: Module2Output,
) -> AggregationOutput:

    def fmt_claims(claims):
        lines = []
        for c in claims:
            adj = (f" (raw={c.raw_severity}→{c.calibrated_severity})"
                   if c.raw_severity != c.calibrated_severity else "")
            ev  = "ev:YES" if c.evidence_supported else "ev:NO"
            lines.append(
                f"- [{c.claim_type}][sev={c.calibrated_severity}/4][{ev}]{adj} {c.content}"
            )
        return "\n".join(lines) if lines else "(none)"

    criteria_str = ", ".join(
        c.get("criterion", "") if isinstance(c, dict) else str(c)
        for c in module2.required_criteria
    )

    prompt = (AGGREGATION_PROMPT
              .replace("{contribution_type}",         module2.contribution_type)
              .replace("{primary_value_proposition}", module2.primary_value_proposition)
              .replace("{required_criteria}",         criteria_str)
              .replace("{claims_text}",               fmt_claims(module1.calibrated_claims)))

    raw = call(prompt, max_tokens=1000, model=MODEL_AC)
    d   = parse_json(raw)

    relevant_set   = set(d.get("criterion_relevant_claims", []))
    irrelevant_set = set(d.get("criterion_irrelevant_claims", []))

    for c in module1.calibrated_claims:
        if c.content in irrelevant_set:
            c.is_criterion_relevant = False
        else:
            c.is_criterion_relevant = True
        ev_w = 1.0 if c.evidence_supported else 0.5
        c.neg_contribution = (
            c.calibrated_severity * ev_w
            if c.is_criterion_relevant and c.claim_type == "negative"
            else 0.0
        )

    return AggregationOutput(
        criterion_relevant_claims   = d.get("criterion_relevant_claims", []),
        criterion_irrelevant_claims = d.get("criterion_irrelevant_claims", []),
        aggregate_pressure          = d.get("aggregate_pressure", "medium"),
        decision                    = d.get("decision", "REJECT"),
        decision_rationale          = d.get("decision_rationale", ""),
        meta_review                 = d.get("decision_rationale", ""),
    )


# ─────────────────────────────────────────────
# Full SAGE Pipeline
# ─────────────────────────────────────────────

def run_sage(paper_summary: str, reviews: list) -> dict:
    extraction  = run_extraction(reviews)
    module1     = run_module1(extraction)
    module2     = run_module2(paper_summary)
    aggregation = run_aggregation(module1, module2)

    return {
        "decision":                    aggregation.decision,
        "aggregate_pressure":          aggregation.aggregate_pressure,
        "decision_rationale":          aggregation.decision_rationale,
        "meta_review":                 aggregation.meta_review,
        "contribution_type":           module2.contribution_type,
        "required_criteria":           module2.required_criteria,
        "criterion_relevant_claims":   aggregation.criterion_relevant_claims,
        "criterion_irrelevant_claims": aggregation.criterion_irrelevant_claims,
        "reviewer_tendencies":         module1.reviewer_tendencies,
        "n_claims_total":              len(module1.calibrated_claims),
        "n_relevant":                  len(aggregation.criterion_relevant_claims),
        "n_irrelevant":                len(aggregation.criterion_irrelevant_claims),
    }


# ─────────────────────────────────────────────
# Experiment Runner
# ─────────────────────────────────────────────

PERSONA_NAMES = [
    "novelty_focused", "neutral", "critical",
    "optimistic", "pragmatic", "theoretical",
]
ALL_PANELS = list(itertools.combinations(PERSONA_NAMES, 3))  # C(6,3) = 20


def extract_paper_summary(reviews: dict) -> str:
    for text in reviews.values():
        m = re.search(
            r'(?:##\s*)?Summary\s*(.*?)(?=##|\Z)',
            text, re.DOTALL | re.IGNORECASE
        )
        if m:
            return m.group(1).strip()[:1200]
    return list(reviews.values())[0][:1200]


def flip_rate(decisions: list) -> float:
    """
    Binary paper-level flip indicator.
    Returns 1.0 if any panel decision differs from the others,
    0.0 if all panels agree.
    """
    if len(decisions) < 2:
        return 0.0
    return 1.0 if len(set(decisions)) > 1 else 0.0


def load_checkpoint(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except:
        return {}


def save_checkpoint(data: dict, path: str):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def run_experiment(
    data_path:        str = "reviews.json",
    output_path:      str = "sage_output.json",
    panels_per_paper: int = 10,
) -> dict:
    with open(data_path) as f:
        raw_data = json.load(f)

    # Load all papers from reviews.json
    data = {}
    for pid, entry in raw_data.items():
        data[pid] = entry

    pids        = list(data.keys())
    all_results = load_checkpoint(output_path)

    print(f"\nSAGE Pipeline")
    print(f"  Papers : {len(pids)}  Panels/paper: {panels_per_paper}\n")

    for i, pid in enumerate(pids):
        entry     = data[pid]
        label     = entry.get("original_label", entry.get("label", "unknown"))
        reviews   = entry["reviews"]
        available = [p for p in PERSONA_NAMES if p in reviews]
        if len(available) < 3:
            print(f"[SKIP] {pid[:8]} — only {len(available)} personas available")
            continue

        paper_summary = extract_paper_summary(reviews)
        avail_panels  = [
            p for p in ALL_PANELS
            if all(pe in available for pe in p)
        ]
        rng    = random.Random(i)
        panels = rng.sample(avail_panels, min(panels_per_paper, len(avail_panels)))

        print(f"\n[{i+1}/{len(pids)}] {pid[:8]}  label={label}")

        if pid not in all_results:
            all_results[pid] = {"label": label, "panels": []}

        done_panels = {
            "+".join(r.get("panel", []))
            for r in all_results[pid].get("panels", [])
        }

        for panel in panels:
            panel_key = "+".join(panel)
            if panel_key in done_panels:
                continue

            rev_list = [Review(p, reviews[p]) for p in panel]
            print(f"  {list(panel)}", end=" ", flush=True)

            try:
                rec          = run_sage(paper_summary, rev_list)
                rec["panel"] = list(panel)
                print(
                    f"-> {rec['decision']} "
                    f"pressure={rec.get('aggregate_pressure', '?')} "
                    f"type={rec.get('contribution_type', '?')}"
                )
            except Exception as e:
                print(f"-> ERROR: {e}")
                rec = {"panel": list(panel), "decision": "UNKNOWN"}

            all_results[pid]["panels"].append(rec)
            time.sleep(0.3)

        save_checkpoint(all_results, output_path)

    return all_results


# ─────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# Convert SAGE output to compute_metrics format
# ─────────────────────────────────────────────

def to_metrics_format(sage_results: dict) -> dict:
    """
    Convert sage_output.json to the same format as panel_summary.json
    so it can be passed directly to compute_metrics.py.

    compute_metrics.py expects:
      {
        "<pid>": {
          "label": "...",
          "original_label": "...",
          "panel_results": [
            {"decision": "ACCEPT|REJECT|UNKNOWN", ...},
            ...
          ]
        }
      }
    """
    converted = {}
    for pid, data in sage_results.items():
        converted[pid] = {
            "label":          data.get("label", "unknown"),
            "original_label": data.get("original_label", data.get("label", "unknown")),
            "panel_results":  [
                {"panel": p.get("panel", []), "decision": p.get("decision", "UNKNOWN")}
                for p in data.get("panels", [])
            ],
        }
    return converted


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    data_path        = sys.argv[1] if len(sys.argv) > 1 else "reviews.json"
    output_path      = sys.argv[2] if len(sys.argv) > 2 else "sage_output.json"
    panels_per_paper = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    print("=" * 65)
    print("SAGE: Structured Adjudication with Grounded Evidence")
    print("  Evidence Extraction -> Module 1 -> Module 2 -> Aggregation")
    print("=" * 65)

    run_experiment(
        data_path=data_path,
        output_path=output_path,
        panels_per_paper=panels_per_paper,
    )
    print(f"\nDone. Results saved to {output_path}")
    print(f"Run metrics: python compute_metrics.py {output_path}")