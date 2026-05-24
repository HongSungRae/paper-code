"""
utils.py — Shared helpers for all experiments
==============================================
  call_llm, call_llm_temp  : LLM wrappers
  parse_json_safe           : robust JSON parser
  parse_flat_json           : flat-key JSON parser (for AC rating responses)
  parse_decision            : extract ACCEPT/REJECT from text
  load_results / save_results / load_checkpoint / save_checkpoint
  get_embedding / cosine_sim
"""

import json, re, time
import numpy as np
from openai import OpenAI

client = OpenAI()

MODEL_PIPE  = "gpt-5.4"
MODEL_AC    = "gpt-5.4"
EMBED_MODEL = "text-embedding-3-small"


# ─────────────────────────────────────────────
# LLM calls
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


def call_llm_temp(prompt: str, max_tokens: int = 800,
                  model: str = MODEL_AC, temp: float = 0.7) -> str:
    for i in range(3):
        try:
            r = client.chat.completions.create(
                model=model,
                max_completion_tokens=max_tokens,
                temperature=temp,
                messages=[{"role": "user", "content": prompt}],
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            if i == 2:
                raise
            time.sleep(2 ** i)
    return ""


# ─────────────────────────────────────────────
# JSON parsing
# ─────────────────────────────────────────────

def parse_json_safe(text: str):
    """Parse JSON array or object; returns None on failure."""
    text = re.sub(r"```(?:json)?\s*", "", text, flags=re.DOTALL).strip().strip("`").strip()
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


def parse_flat_json(raw: str) -> dict:
    """
    Parse a flat JSON object (e.g. AC rating response).
    Falls back to key-by-key regex extraction.
    """
    raw = re.sub(r"```(?:json)?\s*", "", raw, flags=re.DOTALL).strip().strip("`").strip()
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
    result = {}
    for key in ["W1_score", "W2_score", "W3_score", "W4_score",
                "rank_1st", "rank_2nd", "rank_3rd", "rank_4th",
                "fatal_claim", "dominant_axis", "justification"]:
        pat = rf'"{key}"\s*:\s*"?([^",\}}\n]+)"?'
        m2 = re.search(pat, raw)
        if m2:
            val = m2.group(1).strip().strip('"')
            try:
                result[key] = int(val)
            except Exception:
                result[key] = val
    return result


def parse_decision(text: str) -> str:
    if not text:
        return "UNKNOWN"
    t = text.upper()
    m = re.findall(r"RECOMMENDATION:\s*(ACCEPT|REJECT)", t)
    if m:
        return m[-1]
    m = re.findall(r"(?:FINAL\s+DECISION|DECISION):\s*(ACCEPT|REJECT)", t)
    if m:
        return m[-1]
    ac = len(re.findall(r"\bACCEPT\b", t[-400:]))
    rc = len(re.findall(r"\bREJECT\b", t[-400:]))
    if ac > rc:
        return "ACCEPT"
    if rc > ac:
        return "REJECT"
    return "UNKNOWN"


# ─────────────────────────────────────────────
# Checkpointing
# ─────────────────────────────────────────────

def load_results(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


# alias used in some scripts
load_checkpoint = load_results


def save_results(results: dict, path: str):
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


# alias
save_checkpoint = save_results


# ─────────────────────────────────────────────
# Embeddings
# ─────────────────────────────────────────────

def get_embedding(text: str) -> np.ndarray:
    r = client.embeddings.create(model=EMBED_MODEL, input=text[:8000])
    return np.array(r.data[0].embedding)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / (denom + 1e-10))