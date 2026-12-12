# Content-matched, graded-involvement experiment

## Why this exists

The main pipeline's own corpus confounds AI-authorship with corpus era and topic: human emails
are Enron employees writing in 2001, AI emails are generated in 2026 from the subject line alone
with one prompt, and the two generators are split by subject block. `tables/top_features.csv`
shows the base detector's top weights are `enron`, `gas`, `2001` (→ human) and `team`, `hi`,
`please review` (→ AI) — i.e. partly a corpus/era classifier, not purely an AI-authorship
classifier. This experiment is additive and does **not** modify anything under the repo root's
`data/`, `tables/`, `figures/` or `src/` — it only reads `data/clean/own_corpus.csv` and
`tables/top_features.csv` from there.

The approach: for every human email, generate three graded-involvement AI versions —
light polish, full rewrite, and from-scratch (the existing approach) — across several generators
and prompt styles, so the detector can be evaluated with topic/content held much closer to
constant, and generator identity is no longer confounded with subject block.

## Layout

```
cache/            resumable JSONL cache of raw generation calls (gitignored)
data/raw/         assembled per-sample records before cleaning (gitignored)
data/clean/       cleaned, grouped corpus CSV (text_id, text, label, generator, involvement,
                  prompt_id, source_id, split)
src/
  00_mask_sanity_check.py    Phase 1: NER + domain-term masking of the EXISTING own_corpus,
                             rerun of the base TF-IDF model, before/after report. No API calls.
  01_generate_variants.py   Phase 2: polish/rewrite/scratch generation via the Groq API.
  02_build_corpus.py        Phase 2: assemble the cache into data/clean, grouped split.
  03_detect_tfidf.py        Phase 3: base/extended TF-IDF+LR (reuses ../../src/features.py).
  04_detect_fastdetectgpt.py Phase 3: Fast-DetectGPT zero-shot scoring.
  05_detect_deberta.py      Phase 3: DeBERTa-v3-small fine-tune (GPU required).
  06_analysis.py            Phase 3: involvement-level curves, scratch->polish transfer, LOGO/LOPO.
  07_plots.py               Phase 3: figures styled to match the main pipeline.
tables/, figures/  outputs of this experiment only
```

## Setup

```bash
pip install -r ../../requirements.txt -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env     # fill in LLM_API_KEY; .env is gitignored, never commit it
```

## Run order

```bash
python src/00_mask_sanity_check.py      # Phase 1 — no API calls, run anytime
python src/01_generate_variants.py ...  # Phase 2 — costs API credits, see script --help
python src/02_build_corpus.py
python src/03_detect_tfidf.py
python src/04_detect_fastdetectgpt.py   # CPU-feasible but slow; GPU recommended at full scale
python src/05_detect_deberta.py         # GPU required — run on Colab if none available locally
python src/06_analysis.py
python src/07_plots.py
```

Every script imports `config_exp.py`, which in turn imports the root `config.py` so seeds
(`SEED=42`), bootstrap resample count, figure DPI and style stay identical to the main pipeline.
