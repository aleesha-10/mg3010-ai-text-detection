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
  00b_mask_sanity_report.py  Phase 1: paper-ready summary table + top-features bar chart from
                             00_mask_sanity_check.py's output. No API calls.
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
python src/00b_mask_sanity_report.py     # Phase 1 — paper-ready table + figure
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

## Phase 1 result (masking sanity check)

Masking named entities and Enron/energy-trading-specific terms out of `own_corpus.csv` (NER +
gazetteer + year regex, see `00_mask_sanity_check.py`) does **not** lower the base model's
ROC-AUC/F1 — it stays at 1.000 even when the masked spans are deleted outright (no placeholder
token of any kind). The AI-leaning top features are essentially unchanged from the unmasked run
(`team`, `hi`, `hi team`, `review`, `please`, `ensure`, `by`): the near-perfect separation is
driven by the AI generator's formulaic business-email register (greeting/sign-off/"please review
by Friday" phrasing), not by corpus-era vocabulary or named entities. This is why Phase 2's prompt
styles vary *register* (neutral / casual-internal-note / style-matched-to-a-human-example) rather
than just stripping greetings — see `01_generate_variants.py`.

**Caveat on `mask_sanity.csv`'s 5 "seeds":** unlike `09_repeated_splits.py`, those 5 runs reuse
the exact same fixed train/test split from `01_clean_data.py` and only vary the
`LogisticRegression` `random_state`. They are not independent resamples of the data, so the SD
across them is ~0 and is **not** a meaningful uncertainty estimate — treat the numbers in
`tables/mask_sanity.csv`/`mask_sanity_summary.csv` as point estimates on one fixed split, not as
mean ± SD in the sense Table VI of the paper uses that phrase.

## Phase 2 generators

Checked live via `GET https://api.groq.com/openai/v1/models` with the configured key
(2026-12-12): no Meta Llama chat model is reachable (only `meta-llama/llama-prompt-guard-2-*`,
512-token safety classifiers, unusable for generation) — the "Llama 70B" in the original plan
isn't available on this key/tier, despite being listed in Groq's general docs. Usable generation
models on this key: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `allam-2-7b`
(SDAIA). `01_generate_variants.py` defaults to 3 generators from 3 distinct families —
`gpt_oss_120b`, `qwen3_27b`, `allam_7b` — with `gpt_oss_20b` available as an opt-in 4th (same
family as `gpt_oss_120b`, so it adds a size contrast rather than family diversity).
