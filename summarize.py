import argparse
import pandas as pd
from transformers import pipeline

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_NAME   = "facebook/bart-large-cnn"
SAVE_EVERY   = 50          # Save progress every N rows
MAX_LENGTH   = 1000        # Max tokens in generated summary
MIN_LENGTH   = 30          # Min tokens in generated summary


# ── Summarization ──────────────────────────────────────────────────────────────
def load_summarizer():
    """Load the Hugging Face BART summarization pipeline."""
    print(f"Loading model: {MODEL_NAME} ...")
    return pipeline("summarization", model=MODEL_NAME)


def summarize_text(summarizer, text):
    """
    Summarize a single text string.

    Args:
        summarizer: Hugging Face summarization pipeline.
        text: Input string (may be NaN or whitespace).

    Returns:
        Summary string, or empty string if input is empty / not a string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    result = summarizer(
        text,
        max_length=MAX_LENGTH,
        min_length=MIN_LENGTH,
        truncation=True,
    )
    return result[0]["summary_text"]


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Summarize the DETAILED_DESCRIPTION_EN column of a translated CSV."
    )
    parser.add_argument(
        "--input",  "-i",
        default="data_translated.csv",
        help="Path to the input CSV file (default: data_translated.csv)",
    )
    parser.add_argument(
        "--output", "-o",
        default="data_summarized.csv",
        help="Path for the summarized output CSV (default: data_summarized.csv)",
    )
    args = parser.parse_args()

    # Load data
    print(f"Reading: {args.input}")
    df = pd.read_csv(args.input)

    if "DETAILED_DESCRIPTION_EN" not in df.columns:
        raise ValueError(
            "Column 'DETAILED_DESCRIPTION_EN' not found. "
            "Run translate.py first to generate this column."
        )

    # Load model
    summarizer = load_summarizer()

    df["SUMMARY"] = ""
    summarized_count = 0

    for index, row in df.iterrows():
        description = row["DETAILED_DESCRIPTION_EN"]

        if pd.isna(description) or not str(description).strip():
            continue

        summary = summarize_text(summarizer, str(description))
        df.loc[index, "SUMMARY"] = summary
        summarized_count += 1

        print(
            f"Row {index + 1} summarized — "
            f"input: {len(str(description))} chars, "
            f"summary: {len(summary)} chars."
        )

        # Save checkpoint every SAVE_EVERY rows
        if summarized_count % SAVE_EVERY == 0:
            df.to_csv(args.output, index=False)
            print(f"  ↳ Checkpoint saved ({summarized_count} rows done).")

    # Final save
    df.to_csv(args.output, index=False)
    print(f"\nDone! {summarized_count} rows summarized.")
    print(f"Output saved to: {args.output}")


if __name__ == "__main__":
    main()
