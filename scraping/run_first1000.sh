#!/usr/bin/env bash
# Run the scraper for the first 1,000 companies. Survives terminal disconnect if run inside tmux/screen.
# On macOS, caffeinate helps prevent sleep so the job can finish.
# Usage: run this script inside a tmux/screen session (see README in this folder).

set -e
cd "$(dirname "$0")/.."
LOG="out/scrape_first1000_$(date +%Y%m%d_%H%M%S).log"
mkdir -p out
echo "Logging to $LOG"
if command -v caffeinate &>/dev/null; then
  exec caffeinate -i python3 scraping/scrape_ai_score.py --limit 1000 --no-dta 2>&1 | tee "$LOG"
else
  exec python3 scraping/scrape_ai_score.py --limit 1000 --no-dta 2>&1 | tee "$LOG"
fi
