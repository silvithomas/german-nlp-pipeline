import argparse
import pandas as pd

# ── Constants ──────────────────────────────────────────────────────────────────
DEFAULT_INPUT  = "input.csv"
DEFAULT_OUTPUT = "filtered_data.csv"
DEFAULT_PHRASE = "your_phrase_here"


# ── Filtering ──────────────────────────────────────────────────────────────────
def remove_rows_with_phrase(df, phrase):
    """
    Remove rows where any cell contains the given phrase (case-insensitive).

    Args:
        df:     Input DataFrame.
        phrase: Phrase to search for across all columns.

    Returns:
        Filtered DataFrame with matching rows removed.
    """
    phrase_lower = phrase.lower()
    mask = df.apply(
        lambda row: row.astype(str).str.lower().str.contains(phrase_lower).any(),
        axis=1,
    )
    removed = mask.sum()
    print(f"Rows removed: {removed}  |  Rows kept: {len(df) - removed}")
    return df[~mask].reset_index(drop=True)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Remove rows containing a specific phrase from a CSV file."
    )
    parser.add_argument(
        "--input",  "-i",
        default=DEFAULT_INPUT,
        help=f"Path to the input CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output", "-o",
        default=DEFAULT_OUTPUT,
        help=f"Path for the filtered output CSV (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--phrase", "-p",
        default=DEFAULT_PHRASE,
        help=f'Phrase to filter out, case-insensitive (default: "{DEFAULT_PHRASE}")',
    )
    args = parser.parse_args()

    print(f"Reading:  {args.input}")
    df = pd.read_csv(args.input)
    print(f"Total rows loaded: {len(df)}")

    df_filtered = remove_rows_with_phrase(df, args.phrase)

    df_filtered.to_csv(args.output, index=False)
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
