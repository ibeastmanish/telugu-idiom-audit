# Telugu Idiom & Tokenizer Audit

An empirical dataset of 105 everyday Telugu idioms and an automated tokenization audit measuring how standard AI tokenizers split Telugu script into raw bytes and isolated subwords.

**Author:** Manish Tula ([github.com/ibeastmanish](https://github.com/ibeastmanish))  
**Origin:** Warangal, Telangana, India

***

## Why I Built This

In a single screen cinema hall in Warangal, an on screen character shouted a common Telugu idiom after walking into a trap:

> **పప్పులో కాలు వేయడం** (*Pappulo kaalu veyadam*)  
> Meaning: making an embarrassing or costly mistake

The English subtitle read: *"stepping into lentil soup."*

Neural machine translation systems and language models assume meaning is compositional, building phrase meaning out of smaller token pieces. Idioms break that rule. Before attention layers even see the phrase, the tokenizer splits Telugu words into disconnected subwords or raw UTF-8 byte fragments, nudging models toward literal word for word translations.

This repository collects 105 Telugu idioms in `data/idioms.csv` and runs `audit.py` across six widely used open source and commercial tokenizers to measure the exact token overhead and subword splits.

***

## How the Idioms Were Collected

I gathered these 105 phrases from everyday speech in Warangal, family conversations, my grandmother, school Telugu classes, and Telugu cinema dialogues and subtitles. Each entry includes the Telugu script, phonetic transliteration, literal English gloss, idiomatic meaning, and source context.

An AI assistant helped draft and standardize the English glosses; I reviewed every meaning and removed entries that did not fit.

***

## Measured Results (105 Idioms)

Running `.venv/bin/python audit.py` across all 105 idioms in `data/idioms.csv` produces the following averages (stored in `results/summary.md` and `results/audit.csv`):

| Tokenizer | Tokens per Telugu word | Telugu tokens per idiom | Tokens for the same literal idea in English |
|---|---|---|---|
| GPT-4 (`cl100k_base`) | 12.65 | 48.1 | 9.5 |
| GPT-4o (`o200k_base`) | 3.28 | 12.4 | 9.3 |
| mBERT | 3.86 | 14.6 | 10.6 |
| XLM-R | 2.56 | 9.6 | 10.9 |
| NLLB-200 | 2.71 | 10.2 | 10.6 |
| mT5 | 2.67 | 10.1 | 12.2 |

### What Actually Happens Inside the Tokenizers

For **ID 1: `పప్పులో కాలు వేయడం`** (3 Telugu words):

* **GPT-4 (`cl100k_base`, 32 tokens):** Splits the 3 words into 32 raw UTF-8 byte fragments, because Telugu characters fall outside its merged byte pair vocabulary.
* **GPT-4o (`o200k_base`, 8 tokens):** `ప | ప్ప | ులో |  క | ాలు |  వే |  | డం` (still breaks a single Telugu syllable across a UTF-8 byte boundary in `వేయడం`).
* **mBERT (10 tokens):** `ప | ##ప్ | ##పు | ##లో | క | ##ాలు | వ | ##ే | ##య | ##డం`
* **XLM-R (7 subwords):** `▁ప | ప్పు | లో | ▁ | కాలు | ▁వేయ | డం`
* **NLLB-200 (7 subwords):** `▁ప | ప్పు | లో | ▁క | ాలు | ▁వేయ | డం`
* **mT5 (7 subwords):** `▁ప | ప్పు | లో | ▁ | కాలు | ▁వే | యడం`

Across all 105 idioms, `cl100k_base` requires **5.06x more tokens** for Telugu than for the English literal equivalent (48.1 vs 9.5 tokens per idiom). Even in multilingual SentencePiece models (`XLM-R`, `NLLB-200`, `mT5`), the root noun `పప్పు` itself gets split (`▁ప | ప్పు | లో`), while `cl100k_base` turns the 3 words into 32 raw UTF-8 byte fragments.

***

## Repository Structure

```text
telugu-idiom-audit/
├── audit.py            # Runs 6 real tokenizers (tiktoken + HuggingFace transformers)
├── data/
│   └── idioms.csv      # 105 Telugu idioms with transliteration, literal English, and meaning
└── results/
    ├── audit.csv       # 630 rows (105 idioms x 6 tokenizers) with exact subword pieces
    └── summary.md      # Generated summary tables
```

### Dataset Columns (`data/idioms.csv`)
`id`, `telugu`, `transliteration`, `literal_english`, `meaning`, `example_sentence`, `source`, `mt_system`, `mt_output`, `mt_date`, `mt_correct`

***

## Reproducing the Audit

```bash
git clone https://github.com/ibeastmanish/telugu-idiom-audit.git
cd telugu-idiom-audit
python3 -m venv .venv
.venv/bin/pip install tiktoken transformers sentencepiece protobuf
.venv/bin/python audit.py
```

`audit.py` writes per idiom subword splits to `results/audit.csv` and updates `results/summary.md`.

***

## License

The dataset and results are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code (`audit.py`) is under the MIT License. See `LICENSE`.

## Citation

```bibtex
@dataset{tula_2026_telugu_idioms,
  author    = {Tula, Manish},
  title     = {Telugu Idiom and Tokenizer Audit: 105 everyday Telugu idioms and how six AI tokenizers split them},
  year      = {2026},
  version   = {1.0.0},
  url       = {https://github.com/ibeastmanish/telugu-idiom-audit}
}
```
