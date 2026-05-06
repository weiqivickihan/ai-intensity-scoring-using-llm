#!/usr/bin/env python3
"""
Validation Review Helper
========================
After running:  python run_ai_score.py --validate --n_validate 50

Run this script to interactively review LLM scores and record your manual labels.
Output: validation_comparison.csv (LLM score vs your score, for agreement analysis)
"""

import pandas as pd
import os
import sys

VALIDATE_CSV = "out/ai_scores_validate.csv"
WEBSITE_CSV = "out/website_text_evidence.csv"
OUTPUT_CSV = "out/validation_comparison.csv"


def main():
    if not os.path.exists(VALIDATE_CSV):
        print(f"ERROR: {VALIDATE_CSV} not found.")
        print("Run:  python run_ai_score.py --validate --n_validate 50")
        sys.exit(1)

    scores = pd.read_csv(VALIDATE_CSV, dtype={"CompanyID": str})
    website = pd.read_csv(WEBSITE_CSV, dtype={"CompanyID": str})
    merged = scores.merge(website[["CompanyID", "website_text"]], on="CompanyID", how="left")

    # Load existing progress if any
    if os.path.exists(OUTPUT_CSV):
        existing = pd.read_csv(OUTPUT_CSV, dtype={"CompanyID": str})
        done_ids = set(existing["CompanyID"].values)
        print(f"Resuming: {len(done_ids)} already reviewed")
    else:
        existing = pd.DataFrame()
        done_ids = set()

    remaining = merged[~merged["CompanyID"].isin(done_ids)]
    print(f"\n{'='*60}")
    print(f"Validation Review: {len(remaining)} companies to review")
    print(f"{'='*60}")
    print("For each company, you'll see the website text and LLM's score.")
    print("Enter YOUR score (1-5), or 's' to skip, or 'q' to quit.\n")

    results = []
    for i, (_, row) in enumerate(remaining.iterrows()):
        cid = row["CompanyID"]
        text = str(row.get("website_text", ""))[:2000]  # show first 2000 chars
        llm_score = row["ai_score"]
        llm_conf = row["confidence"]
        llm_reason = row["reasoning"]

        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(remaining)}] CompanyID: {cid}")
        print(f"  LLM score: {llm_score}  |  Confidence: {llm_conf}")
        print(f"  LLM reasoning: {llm_reason}")
        print(f"  Non-English: {row.get('is_non_english', False)}")
        print(f"  Text length: {row.get('text_len', 0)} chars")
        print(f"{'~'*60}")
        print(f"WEBSITE TEXT (first 2000 chars):\n")
        print(text)
        print(f"\n{'~'*60}")

        while True:
            inp = input("Your score (1-5), 's' to skip, 'q' to quit: ").strip().lower()
            if inp == 'q':
                # Save and exit
                if results:
                    new_df = pd.DataFrame(results)
                    combined = pd.concat([existing, new_df], ignore_index=True)
                    combined.to_csv(OUTPUT_CSV, index=False)
                    print(f"\nSaved {len(combined)} reviews to {OUTPUT_CSV}")
                print("Quitting.")
                return
            elif inp == 's':
                break
            elif inp in ['1', '2', '3', '4', '5']:
                human_score = int(inp)
                results.append({
                    "CompanyID": cid,
                    "llm_score": llm_score,
                    "llm_confidence": llm_conf,
                    "human_score": human_score,
                    "agree": int(llm_score == human_score),
                    "diff": abs(llm_score - human_score) if pd.notna(llm_score) else None,
                })
                match = "MATCH" if llm_score == human_score else f"DIFF (LLM={llm_score}, You={human_score})"
                print(f"  >> Recorded: {match}")
                break
            else:
                print("  Invalid input. Enter 1-5, 's', or 'q'.")

    # Save all
    if results:
        new_df = pd.DataFrame(results)
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined.to_csv(OUTPUT_CSV, index=False)
        n = len(combined)
        agree = combined["agree"].mean()
        avg_diff = combined["diff"].mean()
        print(f"\n{'='*60}")
        print(f"DONE. Reviewed {n} companies.")
        print(f"  Agreement rate:     {agree:.1%}")
        print(f"  Avg score diff:     {avg_diff:.2f}")
        print(f"  Saved to: {OUTPUT_CSV}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
