# AI Intensity Scoring — Quick Start Guide

## Setup (one time)

The full dataset (~35K companies) takes too long for local CPU inference. I ran this on an A100 GPU server with `qwen2.5:32b`. Any machine running Ollama works; just expect slower throughput on smaller hardware.

```bash
# 1. Install Ollama (Linux server)
curl -fsSL https://ollama.ai/install.sh | sh

# 2. Pull the model (~20GB)
ollama pull qwen2.5:32b
# Lighter alternative if VRAM is limited:
# ollama pull llama3.1:8b

# 3. Check it's running
ollama list

# 4. Python dependencies
pip3 install pandas requests
```

## Step 1: Validate First (IMPORTANT)

**Do NOT run full batch before validating.** Score 50 companies, review manually.

```bash
python run_ai_score.py --validate --n_validate 50
```

This creates `out/ai_scores_validate.csv`. Open it, read the reasoning column, 
and check if scores make sense. Use `review_validation.py` for a structured review.

```bash
python review_validation.py
```

### What to check:
- Are score=1 companies genuinely not doing AI?
- Are score=4-5 companies genuinely AI-core?
- Is the model being conservative enough (not giving 4-5 too easily)?
- Do the "reasoning" fields cite real phrases from the text?
- How do non-English-text companies score? Any obvious errors?

### If scores look off:
- Edit the SYSTEM_PROMPT in `run_ai_score.py`
- Delete `out/ai_scores_validate.csv`
- Re-run validation
- Repeat until satisfied

## Step 2: Run Full Batch

```bash
python run_ai_score.py
```

On an A100 with `qwen2.5:32b`, the full 35K batch finishes in roughly 24–36 hours. On a MacBook with `llama3.1:8b` expect several days.

- Safe to Ctrl+C and re-run — already-scored companies are skipped automatically
- Progress checkpoint every 25 companies (`ai_score_log.txt` for detailed logs)

## Step 3: Robustness — Alternative Prompt

After main run completes, re-score with a different prompt:

```bash
python run_ai_score.py --alt_prompt --output out/ai_scores_alt.csv
```

Then compare main vs alt scores to check prompt sensitivity.

## Output Files

| File | Description |
|------|-------------|
| `out/ai_scores_validate.csv` | 50-company validation sample |
| `out/ai_scores.csv` | Full results (main prompt) |
| `out/ai_scores_alt.csv` | Full results (alt prompt, robustness) |
| `ai_score_log.txt` | Detailed processing log |

Each CSV contains: CompanyID, ai_score, confidence, reasoning, is_non_english, text_len

## Merging Back to Analysis Dataset

```python
import pandas as pd

scores = pd.read_csv("out/ai_scores.csv", dtype={"CompanyID": str})
company = pd.read_csv("raw/pitchbook_20251205/Company.csv", dtype={"CompanyID": str})

# Merge
df = company.merge(scores[["CompanyID", "ai_score", "confidence", "is_non_english"]],
                   on="CompanyID", how="left")

# Binary indicator (for main regressions)
df["ai_intense"] = (df["ai_score"] >= 4).astype(int)

# Primary sample: English-text only
df_main = df[df["is_non_english"] == False].copy()

# Check distribution
print(df_main["ai_score"].value_counts().sort_index())
```
