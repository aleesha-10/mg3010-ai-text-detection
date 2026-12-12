# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An MG3010 course empirical research project: does an AI-vs-human text detector (TF-IDF + logistic
regression, optionally extended with stylometric and emotion-lexicon features) survive generator
changes, text perturbations, and domain shift? Own corpus = AESLC/Enron human emails + AI emails
generated for the same subjects by two LLMs (`gpt-oss-120b`, `qwen3-27b`). Second corpus = HC3
(human vs ChatGPT Q&A). The deliverable is the paper in `paper/` plus the tables/figures the
scripts in `src/` regenerate from data.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the pipeline

Scripts in `src/` are numbered and must run in order from the project root (each reads files
earlier steps wrote under `data/clean/` or `tables/`). There is no test suite, linter, or build —
correctness is judged by re-running the pipeline and inspecting `tables/*.csv` and `figures/*.png`.

```bash
python src/01_clean_data.py       # dedupe/clean, stratified train/val/test split (own corpus only)
python src/02_base_model.py       # TF-IDF + LogReg, 5 seeds, writes results_base.csv / preds_base.csv
python src/03_extended_model.py   # + stylometric(+emotion) features; bootstrap CIs + McNemar vs base
python src/04_robustness.py       # perturbations, leave-one-generator-out, optional paraphrase col
python src/08_top_features.py     # explainability / corpus-artefact check (top TF-IDF weights)
python src/09_repeated_splits.py  # 5 grouped random splits (topic-grouped) + cross-corpus transfer
python src/05_plots.py            # figures 4-8, 400 dpi PNG + vector PDF; run LAST, after the above
```

`./run_all.sh` (or `./run_all.sh --demo`) runs only 01→02→03→04→05 — it skips 08/09, so run those
two manually before `05_plots.py` if you need the figures that depend on them (repeated-splits,
transfer, top-features plots).

`python src/make_demo_data.py` overwrites `data/raw/own_corpus.csv` / `external_corpus.csv` with
**synthetic** toy data for smoke-testing the pipeline shape. Never report numbers produced from
demo data — treat any results that trace back to a demo-data run as invalid for the paper.

### Rebuilding the raw datasets (not part of the normal analysis loop)

```bash
python src/06_build_corpus.py prepare --n 300                                    # -> human_sampled.csv (AESLC)
python src/06_build_corpus.py generate --provider groq --model M --name N --start 0 --end 150  # LLM_API_KEY env var
python src/06_build_corpus.py assemble                                            # -> data/raw/own_corpus.csv
python src/07_build_external.py --per-class 150                                   # HC3 -> external_corpus.csv
python src/10_make_emotion_lexicon.py                                             # needs `pip install nrclex`
```
`06_build_corpus.py generate` requires `LLM_API_KEY` in the environment, never in code or a commit.
Without API access, use `06_build_corpus.py ingest --file replies.csv --name llmA` with manually
pasted chat-LLM replies.

## Architecture

- `config.py` — single source of truth for `SEED` (42), `N_BOOTSTRAP`, `DPI`, and all paths
  (`DATA_RAW`, `DATA_CLEAN`, `FIG_DIR`, `TAB_DIR`). Every script under `src/` does
  `sys.path.insert(0, parent)` then `import config`; new scripts must follow the same pattern since
  they're invoked directly (`python src/0N_name.py`), not as a package.
- `src/features.py` — `Featurizer` builds the base model's TF-IDF features and, when
  `extended=True`, concatenates `stylometric()` (length/TTR/punctuation/caps ratios) and, if
  `data/raw/emotion_lexicon.csv` exists, `emotion_features()` (NRC EmoLex per-emotion word share).
  This is the one shared piece of modeling logic imported by `02`, `04`, `08`, `09`.
- `src/stats_utils.py` — shared `metrics()` (accuracy/precision/recall/f1/roc_auc/tpr@5%fpr),
  `bootstrap_ci()` (percentile bootstrap, `N_BOOTSTRAP` resamples), `mcnemar()` (paired test for
  base-vs-extended). Imported by `02`, `03`, `04`, `09`.
- `02_base_model.py` exposes `run(extended, tag, lexicon)`; `03_extended_model.py` imports that
  module directly (`importlib.import_module("02_base_model")`, since the filename starts with a
  digit) and calls `run(True, "extended", lex)` to produce the extended model's results — it does
  not duplicate the training code.
- Data flow: `data/raw/*.csv` (one row per text: `text_id,text,label,generator,domain`) →
  `01_clean_data.py` → `data/clean/*.csv` (same schema + `split` column for `own_corpus`) → every
  later script reads from `data/clean/`, never `data/raw/`, except the corpus/lexicon builders.
  `own_corpus` carries a fixed train/val/test split from step 01; `09_repeated_splits.py`
  deliberately ignores that split and draws its own grouped splits for honest variance estimates
  (comment in that file explains why: the fixed split makes "5 seeds" in 02/03 not a true variance
  estimate, since only the model seed changes, not the split).
- Grouping/leakage control: `text_id` embeds a numeric subject/topic id; `09_repeated_splits.py`
  extracts it into a `group` column and uses `GroupShuffleSplit` so a human email and the AI
  emails written for the same subject never land on opposite sides of a split.
- All scripts are side-effecting by design: they read `data/clean/` or `tables/*.csv` and
  overwrite specific files in `tables/` or `figures/`. There's no orchestration beyond run order —
  check `tables/*.csv` column names in the script that writes them if unsure what a later script expects.

## Conventions to preserve

- Reproducibility: always seed from `config.SEED`, never hardcode a different seed in a new script.
- Figures: use `config.FIG_STYLE` / `config.DPI` and the palette already defined at the top of
  `05_plots.py` (olive/ochre/teal, colour-blind-safe by luminance) rather than introducing new colors.
- Honesty about limitations is part of the deliverable (see README's "Honest limitations" section
  and the comments in `08_top_features.py` / `09_repeated_splits.py`) — don't quietly drop caveats
  (corpus artefacts, demo-data warnings, split-overlap caveats) when touching these files.
