"""Measure how common AI tokenizers split Telugu idioms.

Reads data/idioms.csv and writes:
  results/audit.csv   one row per idiom per tokenizer, with the actual pieces
  results/summary.md  tables you can paste into the README

Usage:  .venv/bin/python audit.py
"""
import csv
import statistics
from pathlib import Path

import tiktoken
from transformers import AutoTokenizer

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "idioms.csv"
OUT = ROOT / "results"

# name shown in tables -> how to load it
TOKENIZERS = {
    "GPT-4 (cl100k)": ("tiktoken", "cl100k_base"),
    "GPT-4o (o200k)": ("tiktoken", "o200k_base"),
    "mBERT": ("hf", "google-bert/bert-base-multilingual-cased"),
    "XLM-R": ("hf", "FacebookAI/xlm-roberta-base"),
    "NLLB-200": ("hf", "facebook/nllb-200-distilled-600M"),
    "mT5": ("hf", "google/mt5-small"),
}


def load(kind, name):
    if kind == "tiktoken":
        enc = tiktoken.get_encoding(name)

        def tok(text):
            ids = enc.encode(text)
            return [enc.decode_single_token_bytes(i).decode("utf-8", "replace") for i in ids]

        return tok
    hf = AutoTokenizer.from_pretrained(name)
    return lambda text: hf.tokenize(text)


def main():
    rows = [r for r in csv.DictReader(DATA.open(encoding="utf-8")) if r["telugu"].strip()]
    if not rows:
        raise SystemExit("data/idioms.csv has no idioms yet")

    tokenizers = {}
    for label, (kind, name) in TOKENIZERS.items():
        try:
            tokenizers[label] = load(kind, name)
        except Exception as e:  # network or gated model: skip, keep going
            print(f"skipping {label}: {e}")

    OUT.mkdir(exist_ok=True)
    records = []
    for r in rows:
        te, en = r["telugu"].strip(), r["literal_english"].strip()
        n_words = len(te.split())
        for label, tok in tokenizers.items():
            te_pieces = tok(te)
            en_pieces = tok(en) if en else []
            records.append({
                "id": r["id"],
                "transliteration": r["transliteration"],
                "tokenizer": label,
                "telugu_words": n_words,
                "telugu_tokens": len(te_pieces),
                "tokens_per_word": round(len(te_pieces) / n_words, 2),
                "english_literal_tokens": len(en_pieces),
                "telugu_pieces": " | ".join(te_pieces),
            })

    with (OUT / "audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

    labels = list(tokenizers)
    lines = [f"# Results ({len(rows)} idioms)", ""]
    lines += ["## Average per tokenizer", "",
              "| Tokenizer | Tokens per Telugu word | Telugu tokens per idiom | Tokens for the same idea in English |",
              "|---|---|---|---|"]
    for label in labels:
        sub = [x for x in records if x["tokenizer"] == label]
        lines.append(
            f"| {label} | {statistics.mean(x['tokens_per_word'] for x in sub):.2f} "
            f"| {statistics.mean(x['telugu_tokens'] for x in sub):.1f} "
            f"| {statistics.mean(x['english_literal_tokens'] for x in sub):.1f} |"
        )
    lines += ["", "## Tokens per idiom", "",
              "| # | Idiom | Words | " + " | ".join(labels) + " |",
              "|---|---|---|" + "---|" * len(labels)]
    for r in rows:
        counts = [str(next(x["telugu_tokens"] for x in records if x["id"] == r["id"] and x["tokenizer"] == l)) for l in labels]
        lines.append(f"| {r['id']} | {r['transliteration']} | {len(r['telugu'].split())} | " + " | ".join(counts) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
