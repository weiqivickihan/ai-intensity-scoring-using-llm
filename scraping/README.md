# Website scraper (AI-flagged companies)

Scrapes company websites from `out/ai_kw_sample.dta` and builds `website_text` for later LLM scoring.

## Resumable runs

The script **writes one row to the CSV after each company** and keeps a **progress file** (`out/website_text_evidence_progress.txt`). If the run is interrupted (computer sleep, disconnect, crash):

1. **Resume** without re-scraping the same companies:
   ```bash
   python3 scraping/scrape_ai_score.py --limit 1000 --no-dta --resume
   ```
   This skips any `companyid` already in the progress file and appends only new rows to `out/website_text_evidence.csv`.

2. **First 1,000 (fresh run):**
   ```bash
   python3 scraping/scrape_ai_score.py --limit 1000 --no-dta
   ```

3. **Rest of the sample (after first 1,000 are done):**  
   Run without `--limit` but with `--resume` so it only processes companies not yet in the progress file. That will scrape from 1001 to the end (order preserved from the .dta).

## Run in background so it survives disconnect

Use **tmux** (or **screen**) so closing the laptop or losing the Cursor connection does not stop the job.

### Option A: tmux (recommended)

```bash
# 1. Start a new tmux session named "scrape"
tmux new -s scrape

# 2. Inside tmux, go to the project and run the scraper
cd /path/to/your/project
./scraping/run_first1000.sh
# Or: python3 scraping/scrape_ai_score.py --limit 1000 --no-dta

# 3. Detach from tmux (job keeps running): press Ctrl+B, then D

# 4. Later, reattach to see progress or logs
tmux attach -t scrape
```

### Option B: screen

```bash
screen -S scrape
cd /path/to/your/project
python3 scrape_ai_score.py --limit 1000 --no-dta
# Detach: Ctrl+A, then D
# Reattach: screen -r scrape
```

### Optional: prevent Mac from sleeping

On macOS, `caffeinate -i` keeps the system awake while the command runs. The script `run_first1000.sh` uses it if available.

```bash
caffeinate -i python3 scraping/scrape_ai_score.py --limit 1000 --no-dta
```

If you prefer the Mac to sleep (e.g. on battery), don’t use `caffeinate`; the job will pause when the system sleeps. After wake-up, run again with `--resume` to continue.

