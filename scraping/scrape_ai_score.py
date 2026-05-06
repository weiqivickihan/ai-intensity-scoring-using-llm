"""
Scrape company websites from the AI-flagged subset (out/ai_kw_sample.dta).
Build a consolidated text evidence variable (website_text) per company for
later LLM-based classification (e.g. Ollama). No scoring or classification logic.

Scraping depth:
  - Default: 2 layers (homepage + 1–2 high-info internal pages).
  - Conditional 3rd layer if content is insufficient (e.g. careers, docs, blog).
"""

import csv
import concurrent.futures
import re
import threading
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "out"
AI_KW_DTA = OUT_DIR / "ai_kw_sample.dta"
SCRAPE_OUT_CSV = OUT_DIR / "website_text_evidence.csv"
SCRAPE_OUT_DTA = OUT_DIR / "website_text_evidence.dta"

# Scraping (defaults; overridable via CLI)
REQUEST_TIMEOUT = 15
DELAY_BETWEEN_REQUESTS = 1.5
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Page selection (Layer 2: prefer these path segments)
LAYER2_PRIORITY_PATHS = (
    "product",
    "platform",
    "solutions",
    "how-it-works",
    "about",
    "company",
    "mission",
)
# Layer 3: use only if content still insufficient
LAYER3_PATHS = ("careers", "jobs", "docs", "blog", "engineering")

MAX_LAYER2_PAGES = 2
INSUFFICIENT_CONTENT_CHARS = 2000  # trigger layer 3 if total text below this
MAX_WEBSITE_TEXT_LEN = 50_000  # cap per company for LLM
TEXT_SEP = "\n\n---\n\n"

_thread_local = threading.local()


def _get_session() -> requests.Session:
    """
    Per-thread requests.Session for connection pooling.
    (Sessions are not guaranteed to be thread-safe across threads.)
    """
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        _thread_local.session = sess
    return sess


def load_ai_flagged_companies() -> pd.DataFrame:
    """Load only the AI-flagged subset from out/ai_kw_sample.dta."""
    if not AI_KW_DTA.exists():
        raise FileNotFoundError(
            f"AI-flagged subset not found: {AI_KW_DTA}. "
            "Run cleaning_step1_company_list.do first."
        )
    return pd.read_stata(AI_KW_DTA)


def normalize_url(website: str) -> str | None:
    """Return a fetchable URL (https). Return None if not usable."""
    if pd.isna(website) or not str(website).strip():
        return None
    url = str(website).strip().lower()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    parsed = urlparse(url)
    if not parsed.netloc:
        return None
    return url


def _decode_response(r: requests.Response) -> str:
    """
    Decode response body using correct encoding to avoid mojibake (e.g. UTF-8
    content wrongly decoded as Latin-1). Uses Content-Type, then HTML meta
    charset, then UTF-8.
    """
    if not r.content:
        return ""
    enc = None
    # (1) Content-Type header
    ct = r.headers.get("Content-Type", "")
    if "charset=" in ct:
        for part in ct.split(";"):
            part = part.strip().lower()
            if part.startswith("charset="):
                enc = part.split("=", 1)[1].strip().strip('"')
                break
    # (2) HTML meta charset (first ~16k)
    if not enc:
        head = r.content[:16384].decode("utf-8", errors="ignore")
        m = re.search(r'<meta[^>]+charset\s*=\s*["\']?([a-zA-Z0-9_-]+)', head, re.I)
        if not m:
            m = re.search(r'content=["\'][^"\']*charset\s*=\s*([a-zA-Z0-9_-]+)', head, re.I)
        if m:
            enc = m.group(1)
    if not enc:
        enc = "utf-8"
    try:
        return r.content.decode(enc, errors="replace")
    except (LookupError, ValueError):
        return r.content.decode("utf-8", errors="replace")


def fetch_soup(url: str, *, timeout: float) -> tuple[BeautifulSoup | None, str]:
    """
    Fetch URL and return (soup, status).
    status: 'ok' | 'timeout' | 'error' | 'no_content'
    Uses proper encoding so non-English and UTF-8 pages don't become mojibake.
    """
    try:
        r = _get_session().get(
            url,
            timeout=timeout,
            allow_redirects=True,
        )
        r.raise_for_status()
    except requests.exceptions.Timeout:
        return None, "timeout"
    except requests.exceptions.RequestException:
        return None, "error"
    html = _decode_response(r)
    if not html or len(html.strip()) < 100:
        return None, "no_content"
    try:
        soup = BeautifulSoup(html, "lxml")
    except (ValueError, Exception) as e:
        # Malformed HTML can cause parsing errors; skip this page
        return None, "parse_error"
    return soup, "ok"


def extract_clean_text(soup: BeautifulSoup) -> str:
    """Remove boilerplate (nav, scripts, footers, headers) and return plain text."""
    s = soup.__copy__()
    for tag in s(["script", "style", "nav", "footer", "header", "form", "iframe"]):
        tag.decompose()
    text = s.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def same_origin(url: str, base: str) -> bool:
    """True if url has the same netloc as base (same site)."""
    p_url = urlparse(url)
    p_base = urlparse(base)
    return (p_url.netloc or p_base.netloc).lower() == p_base.netloc.lower()


def get_internal_links(soup: BeautifulSoup, base_url: str) -> list[str]:
    """Collect same-origin absolute links from soup. Dedupe and normalize. Skips invalid URLs (e.g. bogus bracketed hosts)."""
    base = base_url.rstrip("/")
    seen = set()
    out = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#") or href.startswith("mailto:"):
            continue
        try:
            full = urljoin(base_url, href)
            full = full.split("#")[0].rstrip("/") or full
            if not same_origin(full, base_url):
                continue
        except (ValueError, Exception):
            continue
        if full in seen:
            continue
        seen.add(full)
        out.append(full)
    return out


def path_priority(url: str, priority_paths: tuple[str, ...]) -> int:
    """Lower = better. First matching path segment wins; else 999."""
    path = urlparse(url).path.lower().strip("/")
    for i, seg in enumerate(priority_paths):
        if seg in path:
            return i
    return 999


def select_layer2_links(links: list[str], base_url: str, max_n: int) -> list[str]:
    """Pick up to max_n internal links, prioritizing LAYER2_PRIORITY_PATHS."""
    scored = [(path_priority(u, LAYER2_PRIORITY_PATHS), u) for u in links]
    scored.sort(key=lambda x: (x[0], x[1]))
    chosen = [u for _, u in scored[:max_n]]
    return chosen


def select_layer3_links(links: list[str], already_used: set[str], max_n: int = 1) -> list[str]:
    """Pick up to max_n links from LAYER3_PATHS not already used."""
    scored = [(path_priority(u, LAYER3_PATHS), u) for u in links if u not in already_used]
    scored.sort(key=lambda x: (x[0], x[1]))
    return [u for _, u in scored[:max_n]]


def scrape_company_evidence(
    base_url: str,
    *,
    timeout: float,
    max_layer2_pages: int,
    insufficient_chars: int,
    max_text_len: int,
    page_delay: float,
    homepage_sufficient_chars: int,
    enable_layer3: bool,
) -> tuple[str, str, int]:
    """
    Scrape homepage + 1–2 high-info internal pages; optionally one layer-3 page.
    Returns (website_text, scrape_status, n_pages).
    """
    texts: list[str] = []
    status = "ok"
    n_pages = 0

    # Layer 1: Homepage
    soup1, st = fetch_soup(base_url, timeout=timeout)
    if st != "ok":
        return "", st, 0
    t1 = extract_clean_text(soup1)
    if not t1 or len(t1) < 30:
        return "", "no_content", 0
    texts.append(t1)
    n_pages += 1
    used_urls: set[str] = {base_url.rstrip("/"), base_url}

    # If homepage already has substantial content, skip extra pages (saves time)
    if homepage_sufficient_chars and len(t1) >= homepage_sufficient_chars:
        combined = t1
        if len(combined) > max_text_len:
            combined = combined[:max_text_len].rsplit(" ", 1)[0]
        combined = re.sub(r"[\r\n\u2028\u2029]+", " ", combined)
        return combined, status, n_pages

    # Layer 2: 1–2 internal pages
    internal = get_internal_links(soup1, base_url)
    layer2_urls = select_layer2_links(internal, base_url, max_layer2_pages)
    for url in layer2_urls:
        soup2, st2 = fetch_soup(url, timeout=timeout)
        if st2 != "ok":
            continue
        t2 = extract_clean_text(soup2)
        if len(t2) < 50:
            continue
        texts.append(t2)
        n_pages += 1
        used_urls.add(url)
        if page_delay > 0:
            time.sleep(page_delay)

    # Concatenate
    combined = TEXT_SEP.join(texts)

    # Conditional Layer 3: if still insufficient, add one page from careers/docs/blog/engineering
    if enable_layer3 and len(combined) < insufficient_chars and internal:
        layer3_urls = select_layer3_links(internal, used_urls, max_n=1)
        for url in layer3_urls:
            soup3, st3 = fetch_soup(url, timeout=timeout)
            if st3 != "ok":
                continue
            t3 = extract_clean_text(soup3)
            if len(t3) < 50:
                continue
            texts.append(t3)
            n_pages += 1
            combined = TEXT_SEP.join(texts)
            if page_delay > 0:
                time.sleep(page_delay)
            break

    # Cap length for LLM
    if len(combined) > max_text_len:
        combined = combined[:max_text_len].rsplit(" ", 1)[0]

    # One line per company for CSV: no newlines or line-sep chars so Excel shows one row
    combined = re.sub(r"[\r\n\u2028\u2029]+", " ", combined)

    return combined, status, n_pages


def _sanitize_text(t: str) -> str:
    """One-line, no double-quotes, for CSV/Excel."""
    if not isinstance(t, str):
        t = str(t) if t is not None else ""
    t = re.sub(r"[\r\n\u2028\u2029]+", " ", t)
    return t.replace('"', "'")


def main(
    limit: int | None = None,
    delay: float = DELAY_BETWEEN_REQUESTS,
    out_csv: Path = SCRAPE_OUT_CSV,
    out_dta: Path | None = SCRAPE_OUT_DTA,
    random_sample: bool = False,
    random_seed: int = 42,
    resume: bool = False,
    workers: int = 1,
    timeout: float = REQUEST_TIMEOUT,
    page_delay: float = 0.0,
    max_layer2_pages: int = MAX_LAYER2_PAGES,
    insufficient_chars: int = INSUFFICIENT_CONTENT_CHARS,
    max_text_len: int = MAX_WEBSITE_TEXT_LEN,
    homepage_sufficient_chars: int = 6000,
    enable_layer3: bool = True,
) -> None:
    """
    Load AI-flagged companies from out/ai_kw_sample.dta, scrape their websites,
    build website_text per company, and save. No scoring logic.
    With resume=True, skips companies already in progress file and appends to CSV.
    Writes one row after each company so runs can be resumed after interrupt.
    """
    progress_file = out_csv.parent / (out_csv.stem + "_progress.txt")

    df = load_ai_flagged_companies()
    df = df.copy()
    df["_url"] = df["website"].map(normalize_url)
    df = df[df["_url"].notna()].drop_duplicates(subset=["_url"], keep="first")

    if limit is not None:
        if random_sample:
            df = df.sample(n=min(limit, len(df)), random_state=random_seed)
        else:
            df = df.head(limit)

    # Resume: skip companies already in progress file
    done_ids = set()
    if resume and progress_file.exists():
        done_ids = {
            line.strip() for line in progress_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        df = df[~df["companyid"].astype(str).isin(done_ids)]
        print(f"Resuming: skipping {len(done_ids)} already done, {len(df)} remaining.")
    elif resume and out_csv.exists():
        # No progress file but CSV exists: infer done from CSV
        try:
            existing = pd.read_csv(out_csv, encoding="utf-8-sig")
            done_ids = set(existing["companyid"].astype(str))
            df = df[~df["companyid"].astype(str).isin(done_ids)]
            print(f"Resuming: skipping {len(done_ids)} from CSV, {len(df)} remaining.")
        except Exception:
            pass

    n = len(df)
    if n == 0:
        print("Nothing left to scrape.")
        return
    if not resume and progress_file.exists():
        progress_file.unlink()
    print(f"Scraping {n} companies from AI-flagged subset (out/ai_kw_sample.dta).")
    print("Building consolidated website_text only (no AI scoring).")
    t0 = time.perf_counter()

    # Open CSV: new file = BOM + header; resume = append only
    write_header = not (resume and out_csv.exists())
    with open(out_csv, "w" if write_header else "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
        if write_header:
            writer.writerow(["companyid", "companyname", "website", "website_text", "scrape_status", "n_pages"])

        count_this_run = 0
        tasks = [
            (
                row.get("companyid", None),
                row.get("companyname", ""),
                row.get("website", ""),
                row["_url"],
            )
            for _, row in df.iterrows()
        ]

        def _work(tup: tuple) -> tuple:
            companyid, companyname, website, url = tup
            website_text, scrape_status, n_pages = scrape_company_evidence(
                url,
                timeout=timeout,
                max_layer2_pages=max_layer2_pages,
                insufficient_chars=insufficient_chars,
                max_text_len=max_text_len,
                page_delay=page_delay,
                homepage_sufficient_chars=homepage_sufficient_chars,
                enable_layer3=enable_layer3,
            )
            return companyid, companyname, website, website_text, scrape_status, n_pages

        if workers <= 1:
            iterator = map(_work, tasks)
        else:
            ex = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
            iterator = ex.map(_work, tasks, chunksize=1)  # yields results in input order

        try:
            for companyid, companyname, website, website_text, scrape_status, n_pages in iterator:
                text_clean = _sanitize_text(website_text)
                writer.writerow([companyid, companyname, website, text_clean, scrape_status, n_pages])
                f.flush()

                with open(progress_file, "a", encoding="utf-8") as pf:
                    pf.write(str(companyid) + "\n")
                    pf.flush()

                count_this_run += 1
                if count_this_run % 100 == 0:
                    elapsed = time.perf_counter() - t0
                    rate = (count_this_run / elapsed) * 60 if elapsed > 0 else 0.0  # companies/min
                    print(f"  Processed {count_this_run} / {n} this run ... ({rate:.1f} companies/min, {elapsed/60:.1f} min elapsed)")

                if delay > 0:
                    time.sleep(delay)
        finally:
            if workers > 1:
                ex.shutdown(wait=False, cancel_futures=False)

    print(f"Saved: {out_csv}")
    t1 = time.perf_counter()
    elapsed_total = t1 - t0
    rate_total = (count_this_run / elapsed_total) * 60 if elapsed_total > 0 else 0.0
    print(f"Run time: {elapsed_total/60:.2f} minutes for {count_this_run} companies ({rate_total:.1f} companies/min).")

    if out_dta is not None:
        out_df = pd.read_csv(out_csv, encoding="utf-8-sig")
        out_meta = out_df[["companyid", "companyname", "website", "scrape_status", "n_pages"]].copy()
        out_meta.to_stata(out_dta, write_index=False)
        print(f"Saved (metadata only): {out_dta}")

    print("Done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Scrape AI-flagged company websites and build website_text evidence (no scoring)."
    )
    parser.add_argument("--limit", type=int, default=None, help="Max companies (for testing)")
    parser.add_argument("--delay", type=float, default=DELAY_BETWEEN_REQUESTS, help="Seconds between requests")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers (keeps output order via ordered map)")
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT, help="Per-request timeout seconds")
    parser.add_argument("--page-delay", type=float, default=0.0, help="Delay between pages within a site (seconds)")
    parser.add_argument("--homepage-sufficient-chars", type=int, default=6000, help="If homepage text >= this, skip extra pages (0 disables)")
    parser.add_argument("--max-layer2-pages", type=int, default=MAX_LAYER2_PAGES, help="Max internal pages to fetch from homepage links")
    parser.add_argument("--no-layer3", action="store_true", help="Disable conditional 3rd page fetch")
    parser.add_argument("--random", action="store_true", help="When used with --limit, sample randomly instead of first N")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --random (default 42)")
    parser.add_argument("--no-dta", action="store_true", help="Do not write .dta metadata file")
    parser.add_argument("--resume", action="store_true", help="Skip already-scraped companies (from progress file) and append to CSV")
    args = parser.parse_args()
    sample_csv = OUT_DIR / "website_text_evidence_sample.csv" if args.random and args.limit else SCRAPE_OUT_CSV
    main(
        limit=args.limit,
        delay=args.delay,
        out_csv=sample_csv,
        out_dta=None if args.no_dta else SCRAPE_OUT_DTA,
        random_sample=args.random,
        random_seed=args.seed,
        resume=args.resume,
        workers=args.workers,
        timeout=args.timeout,
        page_delay=args.page_delay,
        max_layer2_pages=args.max_layer2_pages,
        homepage_sufficient_chars=args.homepage_sufficient_chars,
        enable_layer3=not args.no_layer3,
    )
