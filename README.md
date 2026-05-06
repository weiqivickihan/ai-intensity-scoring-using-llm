# AI Intensity Scoring Pipeline

A research pipeline for measuring AI capability scores of startup companies at scale, combining large-scale web scraping with LLM-based classification. Built for a master's thesis at Cornell University studying AI signaling and its effect on startup valuations across ~35,000 startups.

## Overview

This project addresses a core measurement challenge in economics research: **how do you quantify how "AI-intensive" a company actually is, at scale, when self-reported data is sparse and potentially biased?**

The pipeline:
1. **Scrapes** company websites (up to 3 layers deep, with JS-rendering fallback via Playwright)
2. **Classifies** the scraped text using a local LLM (Ollama + Qwen 2.5 / Llama 3) with a carefully designed 1–5 rubric
3. **Validates** LLM scores against manual human labels for reliability checks

The scoring rubric distinguishes between companies that use AI as a marketing buzzword (score 1–2), companies where AI is a meaningful but non-essential feature (score 3), companies whose business model fundamentally depends on AI (score 4), and companies whose product *is* AI itself (score 5).

Methodology follows Masclans (2025) and Carlson & Burbano (2024), with robustness checks via an alternative prompt.

---

## Pipeline Architecture

```
PitchBook company list (ai_kw_sample.dta)
            │
            ▼
┌─────────────────────────────┐
│   scraping/                 │
│   scrape_ai_score.py        │  ── HTTP scraper (requests + BeautifulSoup)
└──────────────┬──────────────┘
               │  website_text_evidence.csv
               ▼
┌─────────────────────────────┐
│   scoring/                  │
│   run_ai_score.py           │  ── Ollama API  →  ai_scores.csv
│   review_validation.py      │  ── Interactive human-in-the-loop validation
└─────────────────────────────┘
               │
               ▼
        ai_scores.csv
        (CompanyID, ai_score 1–5, confidence, reasoning)
```

---

## Repository Structure

```
classification_score/
├── README.md
├── requirements.txt
├── .gitignore
│
├── scraping/                              # Stage 1: website scraping
│   ├── scrape_ai_score.py                 # Main scraper (multi-layer, resumable, parallel)
│   ├── run_first1000.sh                   # Shell script for tmux/caffeinate runs
│   └── README.md                          # Scraping quick-start
│
└── scoring/                               # Stage 2: LLM classification
    ├── run_ai_score.py                    # Main scoring pipeline (Ollama API, checkpointing)
    ├── review_validation.py               # Interactive validation review CLI
    └── README.md                          # Scoring quick-start
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Web scraping | `requests`, `BeautifulSoup4`, `lxml` |
| LLM inference | [Ollama](https://ollama.ai) (local, no API cost) |
| Model | `qwen2.5:32b` (primary); `llama3.1:8b` supported |
| Data | `pandas`, Stata `.dta` via `pandas.read_stata` |
| Encoding | Handles UTF-8, CJK, Cyrillic, Arabic, and other scripts |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Ollama and pull a model

```bash
# Install Ollama: https://ollama.ai
ollama pull qwen2.5:32b      # ~20GB, higher quality
# or
ollama pull llama3.1:8b      # ~4.7GB, faster
```

### 3. Scrape websites

```bash
# Test run: first 100 companies
python scraping/scrape_ai_score.py --limit 100 --no-dta

# Full run (resumable — safe to interrupt and restart with --resume)
python scraping/scrape_ai_score.py --resume
```

Output: `out/website_text_evidence.csv`

### 4. Validate on a small sample first

```bash
python scoring/run_ai_score.py --validate --n_validate 50
python scoring/review_validation.py   # interactive CLI review
```

### 5. Score the full dataset

```bash
# Main prompt
python scoring/run_ai_score.py

# Robustness check with alternative prompt
python scoring/run_ai_score.py --alt_prompt --output out/ai_scores_alt.csv
```

Output: `out/ai_scores.csv`

---

## Scoring Rubric (1–5)

| Score | Label | Meaning |
|-------|-------|---------|
| 1 | No AI / buzzword only | No real AI evidence; vague marketing claims only |
| 2 | Cosmetic AI | Minor AI add-on; product unchanged without it |
| 3 | AI-enhanced | AI used in a specific, identifiable way; not core to business model |
| 4 | AI-dependent | Business model *requires* AI to be viable; AI enables fundamentally different economics |
| 5 | AI is the product | Customers are explicitly buying AI models, platforms, or infrastructure |

**Key distinction (3 vs 4):** A score-3 company survives without AI (just with a worse product). A score-4 company loses its reason for existing without AI.

---

## Key Design Decisions

**Why local LLM instead of API?**
Running ~35,000 companies through a cloud API would cost hundreds of dollars. Ollama runs models locally with zero per-query cost, enabling full dataset coverage.

**Why multi-layer scraping?**
Homepages alone are often vague marketing pages. Product, About, and Solutions subpages contain the concrete technical descriptions that distinguish score-3 from score-4.

**Why two prompts?**
Robustness check: if the main and alternative prompts assign the same score to a company, confidence in that score is higher. Large disagreements flag borderline cases for inspection.

**Why conservative scoring?**
The rubric explicitly warns against assigning 4 or 5 based on vague claims. Post-2022 AI buzzwords receive extra skepticism. This guards against inflating AI-intensity scores for the research conclusions.

---

## Scale

- Input: ~35,000 startup companies (PitchBook dataset)
- Scraping: ~1.5 companies/min
- Scoring: ~1–3 sec/company on an A100 GPU server with `qwen2.5:32b`
- Non-English support: CJK, Cyrillic, Arabic, Thai, Devanagari, Hebrew detected and passed to LLM as-is

---

## Academic Context

This pipeline was developed as part of a master's thesis at Cornell University, studying the relationship between AI intensity and startup economic outcomes (funding, valuation). 

---

## Output Schema

`out/ai_scores.csv`:

| Column | Type | Description |
|--------|------|-------------|
| `CompanyID` | str | PitchBook company identifier |
| `ai_score` | int (1–5) | AI intensity score |
| `confidence` | int (0–100) | LLM self-reported confidence |
| `reasoning` | str | 1–2 sentence justification with text quotes |
| `is_non_english` | bool | Whether website text is primarily non-English |
| `text_len` | int | Character count of scraped text |
