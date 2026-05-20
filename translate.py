import argparse
import pandas as pd
from transformers import pipeline

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_NAME   = "Helsinki-NLP/opus-mt-de-en"
SAVE_EVERY   = 50          # Save progress every N rows


# ── Translation ────────────────────────────────────────────────────────────────
def load_translator():
    """Load the Hugging Face German-to-English translation pipeline."""
    print(f"Loading model: {MODEL_NAME} ...")
    return pipeline("translation", model=MODEL_NAME)


def translate_text(translator, text):
    """
    Translate a single text string from German to English.

    Args:
        translator: Hugging Face translation pipeline.
        text: Input string (may be NaN or whitespace).

    Returns:
        Translated string, or the original value if empty / not a string.
    """
    if not isinstance(text, str) or not text.strip():
        return text
    return translator(text, truncation=True)[0]["translation_text"]


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Translate German description columns in a CSV file to English."
    )
    parser.add_argument(
        "--input",  "-i",
        default="input.csv",
        help="Path to the input CSV file (default: input.csv)",
    )
    parser.add_argument(
        "--output", "-o",
        default="data_translated.csv",
        help="Path for the translated output CSV (default: data_translated.csv)",
    )
    args = parser.parse_args()

    # Load data
    print(f"Reading: {args.input}")
    df = pd.read_csv(args.input)

    # Load model
    translator = load_translator()

    translated_count = 0

    for index, row in df.iterrows():
        desc_de     = row.get("DESCRIPTION")
        det_desc_de = row.get("DETAILED_DESCRIPTION")

        # Skip rows where both columns are missing
        if pd.isna(desc_de) and pd.isna(det_desc_de):
            continue

        df.loc[index, "DESCRIPTION_EN"]          = translate_text(translator, desc_de)
        df.loc[index, "DETAILED_DESCRIPTION_EN"] = translate_text(translator, det_desc_de)

        translated_count += 1
        print(f"Row {index + 1} translated.")

        # Save checkpoint every SAVE_EVERY rows
        if translated_count % SAVE_EVERY == 0:
            df.to_csv(args.output, index=False)
            print(f"  ↳ Checkpoint saved ({translated_count} rows done).")

    # Final save
    df.to_csv(args.output, index=False)
    print(f"\nDone! {translated_count} rows translated.")
    print(f"Output saved to: {args.output}")


if __name__ == "__main__":
    main()
