# SAGE: Structured Adjudication with Grounded Evidence

Code for the paper **SAGE: Structured Adjudication with Grounded Evidence**.
SAGE is a structured AC pipeline that mitigates two failure modes in LLM-based peer review:
- **FM1 (Severity Amplification)**: Uncalibrated framing inflates claim severity.
- **FM2 (Evaluation Standard Delegation)**: Reviewer persona composition shifts AC evaluation criteria.

---

## Requirements

```bash
pip install -r requirements.txt
```

**Environment variables:**
```bash
export OPENAI_API_KEY=<your-key>
export GEMINI_API_KEY=<your-key>   # only for Gemini replication (Appendix F)
```

---

## Directory Structure

```
SAGE/
├── src/
│   ├── generate_reviews.py          # Step 1: Synthetic review generation
│   ├── generate_metareview_gpt.py   # Step 2: Baseline AC (GPT)
│   ├── generate_metareview_gemini.py# Step 2: Baseline AC (Gemini, Appendix F)
│   ├── sage_pipeline.py             # SAGE pipeline (Extraction → M1 → M2 → Aggregation)
│   ├── sage_mitigation_fm.py        # SAGE FM1+FM2 mitigation experiment
│   └── metrics.py                   # Flip Rate / MAE computation
├── experiment/
│   ├── domain_classify.py           # Paper domain classification + domain AR
│   ├── exp1_base.py                 # Exp 1: Framing Bias (baseline)
│   ├── exp1_sage.py                 # Exp 1: Framing Bias (SAGE)
│   ├── exp2_base.py                 # Exp 2: Evaluation Standard Drift (baseline)
│   └── exp2_sage.py                 # Exp 2: Evaluation Standard Drift (SAGE)
├── ablation/
│   ├── ablt_exp2.py                 # Content ablation (Appendix G)
│   └── ablt_persona_scaling.py      # Persona count / axis removal ablation
├── compute_ci.py                    # Bootstrap CI computation (Appendix A.2)
├── utils.py                         # Shared LLM helpers
└── data/
    └── reviews_sampled.json         # Sample data
```

---

## Pipeline

### Step 1 — Generate synthetic reviews

```bash
python src/generate_reviews.py deepreview_clean.json reviews.json
```

Generates 6-persona reviews for each paper (novelty\_focused, neutral, critical, optimistic, pragmatic, theoretical). Output: `reviews.json`.

### Step 2 — Generate baseline meta-reviews (AC decisions)

```bash
# GPT (primary)
python src/generate_metareview_gpt.py reviews.json panel_summary.json

# Gemini (Appendix F replication)
python src/generate_metareview_gemini.py reviews.json panel_summary_gemini.json
```

Samples 10 panels per paper from C(6,3)=20 combinations. Output: `panel_summary.json`.

### Step 3 — Compute baseline metrics

```bash
python src/metrics.py panel_summary.json
```

Outputs Flip Rate and MAE per GT category.

### Step 4 — Bootstrap confidence intervals

```bash
# Overall CIs only
python experiment/compute_ci.py panel_summary.json

# With domain-stratified CIs
python experiment/compute_ci.py panel_summary.json --domain domain_labels.json --B 1000 --out ci_results.json
```

### Step 5 — Domain classification

```bash
python experiment/domain_classify.py panel_summary.json \
    --checkpoint domain_labels.json \
    --or-cache or_meta_cache.json
```

Classifies papers as empirical / theoretical / other using OpenReview keyword metadata (Stage 1), Primary Area (Stage 2), or GPT-4o LLM classifier (Stage 3). Outputs `domain_labels.json`.

### Step 6 — Run SAGE pipeline

```bash
# SAGE on full dataset (same input format as generate_metareview_gpt.py)
python src/sage_pipeline.py reviews.json sage_output.json 10

# SAGE metrics
python src/metrics.py sage_output.json
```

### Step 7 — FM1 / FM2 mitigation experiments

```bash
python src/sage_mitigation_fm.py reviews.json sage_fm_results.json
# FM1 only: add --fm1-only
# FM2 only: add --fm2-only
```

### Step 8 — Experiment 1: Framing Bias

```bash
# Baseline
python experiment/exp1_base.py panel_summary.json exp1_base_results.json 25

# SAGE
python experiment/exp1_sage.py panel_summary.json exp1_sage_results.json 25
```

### Step 9 — Experiment 2: Evaluation Standard Drift

```bash
# Baseline
python experiment/exp2_base.py panel_summary.json domain_labels.json exp2_base_results.json both

# SAGE
python experiment/exp2_sage.py panel_summary.json domain_labels.json exp2_sage_results.json both
```

### Step 10 — Ablation studies

```bash
# Content ablation (Appendix G)
python ablation/ablt_exp2.py panel_summary.json exp2_ablation_results.json

# Persona count scaling + axis removal (Appendix F)
python ablation/ablt_persona_scaling.py
```

---

## Reproducibility Notes

- All LLM calls use `temperature=0.0`.
- Panel sampling uses a fixed random seed (default: paper index as seed).
- Bootstrap CIs use B=1,000 iterations with `seed=42`.
- GPT-5.4 is used for all primary experiments; Gemini-3-Flash results are in Appendix F.
