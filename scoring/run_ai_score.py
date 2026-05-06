#!/usr/bin/env python3
"""
AI Intensity Scoring Pipeline
==============================
Classifies startup AI intensity (1-5) from website text using Ollama + Llama 3.
Follows methodology inspired by Masclans (2025) and Carlson & Burbano (2024).

Setup:
    1. Install Ollama:    https://ollama.ai
    2. Pull model:        ollama pull llama3.1:8b
    3. Start Ollama:      ollama serve  (if not auto-started)

Usage:
    # Step 1: Validate on 50 companies first
    python run_ai_score.py --validate --n_validate 50

    # Step 2: Review validation output in ai_scores_validate.csv
    #         Compare with your manual labels, adjust prompt if needed

    # Step 3: Run full batch
    python run_ai_score.py

    # If interrupted, just re-run — it skips already-scored companies
    python run_ai_score.py

    # Step 4: Robustness — re-run with alternative prompt
    python run_ai_score.py --alt_prompt --output out/ai_scores_alt.csv

Estimated runtime (M1/M2/M3 Mac, llama3.1:8b):
    - ~5-15 sec per company
    - 50 companies (validation):  ~5-12 min
    - 35,888 companies (full):    ~2-5 days
"""

import pandas as pd
import json
import time
import os
import sys
import argparse
import logging
import random
from pathlib import Path


try:
    import requests
except ImportError:
    print("Run: pip3 install requests")
    sys.exit(1)


# ============================================================
# CONFIGURATION — paths and parameters
# ============================================================

INPUT_CSV = "out/website_text_evidence.csv"          # CompanyID, website_text, scrape_status
COMPANY_CSV = "raw/pitchbook_20251205/Company.csv"   # for YearFounded
OUTPUT_CSV = "out/ai_scores.csv"
VALIDATE_CSV = "out/ai_scores_validate.csv"

OLLAMA_URL = "http://localhost:8001/api/generate"
MODEL_NAME = "qwen2.5:32b"

MAX_RETRIES = 3
TIMEOUT = 120
CHECKPOINT_EVERY = 25
MIN_TEXT_CHARS = 50
MAX_TEXT_CHARS = 10000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("ai_score_log.txt"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ============================================================
# MAIN PROMPT — finalized
# ============================================================

SYSTEM_PROMPT = """\
You are an expert in assessing how deeply startup companies rely on artificial intelligence (AI) in their products and services.

Your task is to evaluate, based ONLY on the provided website text, how central and real AI is to the company's offering.

The website text may be in English, Chinese, or other languages. Evaluate the content regardless of language.

CONTEXT: The companies you are evaluating are startups. Unlike large established companies that add AI features to existing products, startups typically either (a) built AI into their model from day one, or (b) adopted AI buzzwords for marketing. Keep this startup context in mind.

Use this 1-5 rubric:

1 = No AI evidence or buzzword only
- Website text contains no mention of AI/ML, OR mentions it only in vague marketing terms ("AI-powered", "smart", "intelligent") with zero specifics.
- No clear AI features or use cases described.
- Could be a normal SaaS, services, or traditional tech company that added "AI" to its tagline.

2 = Minimal / cosmetic AI
- Some real AI usage described (e.g. basic chatbot, simple recommendations, automated scoring) but clearly peripheral.
- AI is a minor add-on feature. The product, the business model, and the company's identity would be essentially unchanged without AI.

3 = Applied / AI-enhanced
- AI is used in a specific, identifiable way (e.g. NLP for document extraction, computer vision for inspection, AI-powered analytics).
- AI makes the product meaningfully better, but the company's core value proposition and business model do not fundamentally depend on AI.
- The company competes on domain expertise, user experience, or market position — not primarily on its AI capability.
- Test: if you removed the AI, the company would still exist and compete in the same market with the same business model, just with a worse or slower product.

4 = AI-dependent / AI-native in a traditional domain
- AI is not just a feature — it is what makes the company's business model viable. The company's speed, cost structure, scalability, or core competitive advantage fundamentally depends on AI.
- This includes startups that use AI to disrupt traditional industries — e.g. using AI agents to automate work that previously required large human teams, enabling the company to serve customers at a fraction of the traditional cost or time.
- The company may operate in a traditional domain (insurance, legal, healthcare, logistics) but its entire reason for existing is that AI enables a fundamentally different and superior operating model.
- Test: if you removed the AI, the company would either (a) cease to function, OR (b) lose its fundamental competitive advantage and become just another generic, unviable competitor in its industry.

5 = AI-native / AI IS the product
- The company's core product IS an AI system, platform, or model that other people or companies use directly.
- Customers are explicitly buying AI capabilities — e.g. foundation models, ML platforms, AI infrastructure, AI development tools, data labeling for AI, AI APIs.
- Test: when customers describe what they buy from this company, the first word is "AI" or "model" or "machine learning."

IMPORTANT GUIDELINES:
- Be conservative: only assign 4 or 5 when the text provides clear evidence. Vague claims of "revolutionizing [industry] with AI" without specifics should score 2, not 4.
- Focus on EVIDENCE in the text. Do not infer capabilities that are not described.
- Pay attention to HOW the company describes AI's role: "we use AI to enhance..." (likely 3) vs "our AI platform automates the entire..." (likely 4) vs "we build AI models for..." (likely 5).
- Consider the company's founding year if provided: AI claims from companies founded after 2022 may reflect trend-following rather than genuine technical capability. Weigh this contextually, not as a hard rule.

Confidence guidelines:
- 80-100: text clearly and unambiguously supports the score
- 50-79: text is somewhat ambiguous, limited, or sends mixed signals
- Below 50: text is very short, unclear, or mostly in an unfamiliar format

Output STRICTLY this JSON object, and nothing else:
{
  "ai_score": <integer from 1 to 5>,
  "confidence": <integer from 0 to 100>,
  "reasoning": "<1-2 sentences. Quote 1-2 specific phrases from the text that justify your score.>"
}"""


# ============================================================
# ALTERNATIVE PROMPT — for robustness check (Carlson & Burbano 2024)
# ============================================================

SYSTEM_PROMPT_ALT = """\
You are a technology analyst evaluating startup companies. Based on the website text below, assess how much the company genuinely relies on AI or machine learning technology.

The text may be in any language. Evaluate regardless of language.

These are startups, not large established companies. Rate from 1 to 5:
1 = No AI evidence, or AI only appears as marketing language with no specifics
2 = Minor AI feature that is not essential; product and business model unchanged without AI
3 = AI used meaningfully in the product, but the company's business model and competitive position do not depend on AI
4 = AI is what makes the business model viable — the company's cost structure, speed, or scalability fundamentally depends on AI; includes startups using AI to disrupt traditional industries
5 = The company's product IS AI itself — customers are buying AI models, platforms, or infrastructure

Key distinction between 3 and 4: a score-3 company would survive without AI (just with a worse product); a score-4 company would lose its reason for existing without AI.

Be skeptical. Look for concrete technical evidence, not buzzwords.
Consider the founding year if provided: post-2022 AI claims deserve extra scrutiny.

Output ONLY this JSON:
{"ai_score": <1-5>, "confidence": <0-100>, "reasoning": "<short justification citing specific phrases from the text>"}"""


# ============================================================
# CORE FUNCTIONS
# ============================================================

def build_user_prompt(website_text: str, year_founded: int = None) -> str:
    """Build user prompt from website text and optional metadata."""
    text = website_text.strip()
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n[...text truncated...]"

    prompt = f"=== WEBSITE TEXT ===\n{text}\n=== END ==="

    if year_founded and year_founded > 0:
        prompt += f"\n\nCompany founding year: {year_founded}"

    prompt += "\n\nProvide your AI intensity assessment."
    return prompt


def call_ollama(system_prompt: str, user_prompt: str) -> dict:
    """Send prompt to Ollama and parse JSON response."""
    payload = {
        "model": MODEL_NAME,
        "prompt": user_prompt,
        "system": system_prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 300,
            "top_p": 0.9,
        },
        "format": "json"
    }

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT)
            resp.raise_for_status()
            result = resp.json()
            text = result.get("response", "").strip()
            parsed = json.loads(text)

            score = int(parsed.get("ai_score", 0))
            confidence = int(parsed.get("confidence", 0))
            reasoning = str(parsed.get("reasoning", ""))

            if score < 1 or score > 5:
                raise ValueError(f"ai_score={score} not in [1,5]")
            confidence = max(0, min(100, confidence))

            return {
                "ai_score": score,
                "confidence": confidence,
                "reasoning": reasoning[:500]
            }
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
            log.warning(f"  Parse error attempt {attempt+1}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2)
        except requests.exceptions.RequestException as e:
            log.warning(f"  API error attempt {attempt+1}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(5)

    return {"ai_score": None, "confidence": None, "reasoning": "FAILED_ALL_RETRIES"}


def detect_non_english(text: str) -> bool:
    """Check if text contains substantial non-English characters.
    Covers CJK (Chinese, Japanese, Korean), Cyrillic, Arabic, Thai,
    Devanagari, and other non-Latin scripts.
    Returns True if >5% of alphabetic characters are non-Latin."""
    if not text or len(text.strip()) < 10:
        return False

    non_latin = 0
    total_alpha = 0
    for c in text:
        if c.isalpha():
            total_alpha += 1
            cp = ord(c)
            # CJK Unified Ideographs (Chinese, Japanese Kanji)
            if 0x4E00 <= cp <= 0x9FFF:
                non_latin += 1
            # CJK Extension A
            elif 0x3400 <= cp <= 0x4DBF:
                non_latin += 1
            # Japanese Hiragana + Katakana
            elif 0x3040 <= cp <= 0x30FF:
                non_latin += 1
            # Korean Hangul Syllables + Jamo
            elif 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
                non_latin += 1
            # Cyrillic
            elif 0x0400 <= cp <= 0x04FF:
                non_latin += 1
            # Arabic
            elif 0x0600 <= cp <= 0x06FF:
                non_latin += 1
            # Thai
            elif 0x0E00 <= cp <= 0x0E7F:
                non_latin += 1
            # Devanagari (Hindi etc.)
            elif 0x0900 <= cp <= 0x097F:
                non_latin += 1
            # Hebrew
            elif 0x0590 <= cp <= 0x05FF:
                non_latin += 1

    if total_alpha == 0:
        return False
    return (non_latin / total_alpha) > 0.05


def load_completed(output_csv: str) -> set:
    """Load already-scored CompanyIDs for restart safety."""
    if os.path.exists(output_csv):
        df = pd.read_csv(output_csv, dtype={"CompanyID": str})
        return set(df["CompanyID"].values)
    return set()


def append_results(output_csv: str, rows: list):
    """Append batch of results to CSV."""
    df = pd.DataFrame(rows)
    write_header = not os.path.exists(output_csv)
    df.to_csv(output_csv, mode="a", header=write_header, index=False)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="AI Intensity Scoring")
    parser.add_argument("--validate", action="store_true",
                        help="Validation mode: score small random sample for manual review")
    parser.add_argument("--n_validate", type=int, default=50,
                        help="Number of companies in validation sample (default: 50)")
    parser.add_argument("--alt_prompt", action="store_true",
                        help="Use alternative prompt for robustness check")
    parser.add_argument("--output", type=str, default=None,
                        help="Override output CSV path")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for validation sampling")
    args = parser.parse_args()

    prompt = SYSTEM_PROMPT_ALT if args.alt_prompt else SYSTEM_PROMPT

    if args.output:
        output = args.output
    elif args.validate:
        output = VALIDATE_CSV
    else:
        output = OUTPUT_CSV

    log.info("=" * 60)
    log.info("AI Intensity Scoring Pipeline")
    log.info(f"  Model:      {MODEL_NAME}")
    log.info(f"  Prompt:     {'ALTERNATIVE' if args.alt_prompt else 'MAIN'}")
    log.info(f"  Mode:       {'VALIDATE' if args.validate else 'FULL'}")
    log.info(f"  Output:     {output}")
    log.info("=" * 60)

    # --- Load data ---
    log.info("Loading website text...")
    wt = pd.read_csv(INPUT_CSV, dtype=str)
    # Normalize column names: website_text_evidence.csv uses lowercase 'companyid'
    wt.columns = [c.strip() for c in wt.columns]
    if "companyid" in wt.columns and "CompanyID" not in wt.columns:
        wt = wt.rename(columns={"companyid": "CompanyID"})
    log.info(f"  Loaded {len(wt):,} rows")

    # Load YearFounded
    year_map = {}
    if os.path.exists(COMPANY_CSV):
        log.info("Loading Company table for YearFounded...")
        comp = pd.read_csv(COMPANY_CSV, dtype=str, usecols=lambda c: c.strip().lower() in ["companyid", "yearfounded"])
        comp.columns = [c.strip() for c in comp.columns]
        # Normalize column names
        col_map = {c: "CompanyID" for c in comp.columns if c.lower() == "companyid"}
        col_map.update({c: "YearFounded" for c in comp.columns if c.lower() == "yearfounded"})
        comp = comp.rename(columns=col_map)
        year_map = dict(zip(comp["CompanyID"], comp["YearFounded"]))
        log.info(f"  Loaded founding years for {len(year_map):,} companies")
    else:
        log.warning(f"  Company CSV not found at {COMPANY_CSV}; proceeding without YearFounded")

    # --- Filter ---
    wt["text_len"] = wt["website_text"].fillna("").str.len()
    usable = wt[wt["text_len"] >= MIN_TEXT_CHARS].copy()
    empty = wt[wt["text_len"] < MIN_TEXT_CHARS]
    log.info(f"  Usable (>={MIN_TEXT_CHARS} chars): {len(usable):,}")
    log.info(f"  Skipped (empty/short):             {len(empty):,}")

    # --- Flag non-English text ---
    usable = usable.copy()
    usable["is_non_english"] = usable["website_text"].apply(detect_non_english)
    n_ne = usable["is_non_english"].sum()
    log.info(f"  Non-English text: {n_ne:,} ({n_ne/len(usable)*100:.1f}%)")

    # --- Validation sampling ---
    if args.validate:
        usable = usable.sample(n=min(args.n_validate, len(usable)),
                               random_state=args.seed)
        log.info(f"  VALIDATION: sampled {len(usable)} companies")

    # --- Skip already scored ---
    done = load_completed(output)
    remaining = usable[~usable["CompanyID"].isin(done)]
    log.info(f"  Already scored: {len(done):,}")
    log.info(f"  Remaining:      {len(remaining):,}")

    if len(remaining) == 0:
        log.info("All done — nothing to score.")
        return

    # --- Score loop ---
    buffer = []
    total = len(remaining)
    t_start = time.time()

    for i, (_, row) in enumerate(remaining.iterrows()):
        cid = str(row["CompanyID"])
        text = str(row["website_text"])

        year = year_map.get(cid, None)
        try:
            year = int(year) if pd.notna(year) else None
        except (ValueError, TypeError):
            year = None

        user_prompt = build_user_prompt(text, year_founded=year)
        result = call_ollama(prompt, user_prompt)

        result["CompanyID"] = cid
        result["is_non_english"] = bool(row.get("is_non_english", False))
        result["text_len"] = int(row["text_len"])
        if args.validate:
            result["website_text"] = text[:3000]  # first 3000 chars for review
        buffer.append(result)

        elapsed = time.time() - t_start
        rate = (i + 1) / elapsed if elapsed > 0 else 0
        eta_min = (total - i - 1) / rate / 60 if rate > 0 else 0

        if result["ai_score"] is not None:
            log.info(f"  [{i+1}/{total}] {cid}: score={result['ai_score']} "
                     f"conf={result['confidence']} ({rate:.2f}/s, ETA {eta_min:.0f}min)")
        else:
            log.warning(f"  [{i+1}/{total}] {cid}: FAILED")

        if len(buffer) >= CHECKPOINT_EVERY:
            append_results(output, buffer)
            log.info(f"  >> Checkpoint saved ({len(buffer)} rows)")
            buffer = []

    if buffer:
        append_results(output, buffer)
        log.info(f"  >> Final batch saved ({len(buffer)} rows)")

    elapsed_total = (time.time() - t_start) / 3600
    log.info("=" * 60)
    log.info(f"DONE. Total time: {elapsed_total:.1f} hours")
    log.info(f"Results: {output}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()