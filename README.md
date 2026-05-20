# German CSV Translator & Summarizer

An end-to-end NLP pipeline that filters, translates, and summarizes German enterprise data — built with open-source Hugging Face models.

---

## Pipeline overview

```
Raw CSV (German)
      │
      ▼
  filter.py      →   filtered_data.csv       (removes noise rows by phrase)
      │
      ▼
  translate.py   →   data_translated.csv     (adds DESCRIPTION_EN, DETAILED_DESCRIPTION_EN)
      │
      ▼
  summarize.py   →   data_summarized.csv     (adds SUMMARY column)
```

---

## Models used

| Script | Model | Purpose |
|--------|-------|---------|
| `translate.py` | [Helsinki-NLP/opus-mt-de-en](https://huggingface.co/Helsinki-NLP/opus-mt-de-en) | German → English translation |
| `summarize.py` | [facebook/bart-large-cnn](https://huggingface.co/facebook/bart-large-cnn) | English text summarization |

---

## Input CSV format

Your input CSV must have at least these columns:

| DESCRIPTION | DETAILED_DESCRIPTION |
|-------------|----------------------|
| Deutscher Text... | Weiterer deutscher Text... |

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/silvithomas/german-nlp-pipeline.git
cd german-nlp-pipeline
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

> Both models download automatically on first run (~1.6 GB total).

---

## Usage

Run the scripts in order:

### Step 1 — Filter noise rows

```bash
python filter.py --input your_file.csv --output filtered_data.csv --phrase "your phrase"
```

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--input` | `-i` | `input.csv` | Path to the input CSV |
| `--output` | `-o` | `filtered_data.csv` | Path for the filtered CSV |
| `--phrase` | `-p` | `your_phrase_here` | Phrase to filter out (case-insensitive) |

### Step 2 — Translate (German → English)

```bash
python translate.py --input filtered_data.csv --output data_translated.csv
```

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--input` | `-i` | `input.csv` | Path to the input CSV |
| `--output` | `-o` | `data_translated.csv` | Path for the translated CSV |

### Step 3 — Summarize

```bash
python summarize.py --input data_translated.csv --output data_summarized.csv
```

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--input` | `-i` | `data_translated.csv` | Path to the translated CSV |
| `--output` | `-o` | `data_summarized.csv` | Path for the summarized CSV |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `pandas` | CSV reading, writing, and filtering |
| `transformers` | Hugging Face pipelines |
| `sentencepiece` | Tokeniser for the Helsinki model |
| `torch` | Backend for both models |

---

## Notes

- All scripts handle `NaN` and empty values safely — those rows are skipped.
- `translate.py` and `summarize.py` save a checkpoint every 50 rows so progress isn't lost if interrupted.
- `summarize.py` requires the `DETAILED_DESCRIPTION_EN` column produced by `translate.py`.
- Summary length is controlled by `MAX_LENGTH` and `MIN_LENGTH` constants at the top of `summarize.py`.
- The `--phrase` filter in `filter.py` is case-insensitive and checks across all columns.
