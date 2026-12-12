<div align="center">

# Content-Matched AI-Text Detection
### A graded-involvement stress test on workplace email

![Study](https://img.shields.io/badge/study-content--matched-56622B?style=for-the-badge)
![Status](https://img.shields.io/badge/status-preliminary%20results-D18B26?style=for-the-badge)
![Corpus](https://img.shields.io/badge/human%20sources-296-2C5A5E?style=for-the-badge)

**Core question:** Can AI-text detectors distinguish authorship when the email content is held
close to constant and only the degree of AI involvement changes?

[Revised paper draft](<AI-Text Detector Paper Revised Draft (1).docx>) ·
[Results summary](RESULTS_SUMMARY.txt) ·
[Progress log](PROGRESS_LOG.txt)

</div>

---

## What this experiment tests

The original email corpus pairs 296 AESLC/Enron human emails with AI emails generated from the
same subject lines. Its near-perfect detector scores could reflect a writing-template shortcut:
the human messages are historical Enron emails, while the AI messages share the register of a
single generation prompt.

This add-on keeps the human email as the source and creates three AI versions:

| Level | What the model is asked to do |
|---|---|
| **Polish** | Lightly improve grammar and clarity while preserving the original wording and voice |
| **Rewrite** | Rewrite the email while retaining its facts and content |
| **Scratch** | Write a new email from the subject line, as in the original setup |

Prompt styles vary for rewrite and scratch. Analyses are kept separate from the main pipeline:
the experiment reads selected root-corpus files but writes its data, tables, cache and figures
under this folder.

## Main findings so far

> **Preliminary snapshot — 12 December 2026.** The current test-split evaluation is available,
> but generation for the full training corpus and the planned cross-family analysis are not
> complete. Treat these figures as the current experiment results, not as the final completed
> generator study.

The pooled main test comparison includes **108 AI texts per involvement level**, from **58 source
emails**, and **60 human test emails**. Intervals below are 95% cluster-bootstrap intervals over
source emails (5,000 resamples); the point-estimate sample is not 108 independent topics.

### Trained lexical detector

This detector was trained on the original paper corpus, not on the content-matched corpus.

| AI involvement | AUROC (95% CI) | AI texts flagged | Human false positives |
|---|---:|---:|---:|
| Scratch | **0.990** (0.975–0.999) | 73.1% (62.6–83.0%) | 0 / 60 |
| Rewrite | **0.781** (0.729–0.839) | 3.7% (0.9–7.5%) | 0 / 60 |
| Polish | **0.512** (0.488–0.542) | 0.0% (one-sided upper bound 5.0%) | 0 / 60 |

The original detector's near-perfect separation is therefore not a general signal of AI
authorship: it performs well on the from-scratch template, but almost all fully AI-written
rewrites and all polished emails pass its operating threshold as human.

### Zero-shot Fast-DetectGPT

| Scoring model | Scratch AUROC | Rewrite AUROC | Polish AUROC | Human FPR |
|---|---:|---:|---:|---:|
| Phi-3-mini-4k | 0.562 (0.46–0.66) | 0.528 (0.45–0.61) | 0.685 (0.62–0.75) | 6.7% (4 / 60) |
| GPT-Neo-2.7B | 0.558 (0.47–0.65) | 0.465 (0.39–0.55) | 0.621 (0.57–0.68) | 10.0% (6 / 60) |

Fast-DetectGPT is close to chance on scratch and rewrite text at the main sampling settings.
Plain log-likelihood under Phi-3 separates scratch more strongly (AUROC 0.832), but is weak on
rewrites and polish; it is an exploratory baseline, added after the initial Fast-DetectGPT
results.

### Pre-registered sampling ablation

For **50 paired source emails**, lowering gpt-oss-20b sampling from temperature/top-p **1.0/1.0**
to **0.7/0.9** increased Fast-DetectGPT (Phi-3) scratch AUROC from **0.553 to 0.718**. The paired
difference was **+0.165** (95% CI **+0.077 to +0.247**), meeting the pre-registered criterion.
Rewrite and polish did not show a clear change. Because temperature and top-p changed together,
their individual effects cannot be separated; this is one generator and one sampling contrast.

See the detailed methods, sensitivity analyses and contamination test in
[RESULTS_SUMMARY.txt](RESULTS_SUMMARY.txt), and the full chronology in
[PROGRESS_LOG.txt](PROGRESS_LOG.txt).

## Results figures

The first figure is the experiment-generated masking plot. The other two are the corresponding
result figures from the revised paper; all are included locally so the README works in a clone.

### 1. Masking sanity check

<p align="center">
  <img src="figures/fig_mask_sanity_top_features.png" width="760" alt="Top TF-IDF features after masking named entities and domain terms">
</p>

Masking named entities and Enron/energy-specific terms leaves the original detector's AUROC at
1.000. Its strongest AI-side features remain prompt-register cues such as “hi team” and “review”.
The five reported model seeds reuse one fixed split, so they are not independent resamples.

### 2. Detection by level of AI involvement

<p align="center">
  <img src="figures/fig_detection_by_involvement.png" width="760" alt="AUROC by AI-involvement level for trained and zero-shot detectors">
</p>

AUROC against the 60 human test emails; error bars show 95% cluster-bootstrap intervals. The
dashed horizontal line marks chance (AUROC 0.5). The asterisk denotes an exploratory baseline.

### 3. Temperature/top-p ablation

<p align="center">
  <img src="figures/fig_temperature_ablation.png" width="760" alt="Paired AUROC changes after lowering temperature and top-p">
</p>

Paired AUROC change (0.7/0.9 minus 1.0/1.0) for gpt-oss-20b, scored with Phi-3. The dotted
vertical line marks the pre-registered +0.10 effect-size criterion.

## Current generation status

Status at **21:30 PKT, 12 December 2026**, from the latest progress-log entry:

| Generator | Role | Test | Validation | Train |
|---|---|---:|---:|---:|
| gpt-oss-120b | Main | 180 / 180 | 32 / 90 | 0 / 618 |
| Qwen3-27B | Main | 180 / 180 | 90 / 90 | 505 / 618 |
| gpt-oss-20b | Held-out model, same family | 180 / 180 | — | — |
| gpt-oss-20b, 0.7 / 0.9 | Sampling ablation | 180 / 180 | — | — |
| Gemma-4-31B | Planned held-out family | 1 / 180 | — | — |
| ALLaM-2-7B | Excluded after quality checks | 180 / 180 | 15 / 90 | 0 / 618 |

ALLaM outputs remain available for reporting but are excluded from pooled results because they
failed the pre-set quality filter, including non-English output. The Gemma endpoint returned only
one record. Resume generation from **Git Bash**, in this folder, with `bash run_overnight.sh`;
the script skips cached records. Generation is quota-limited and requires the API key in the
ignored `.env` file.

## Reproduce the analysis

Create/activate the repository environment and install both requirement files from the repository
root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r experiments\content_matched\requirements.txt
python -m spacy download en_core_web_sm
```

For API generation, copy `experiments/content_matched/.env.example` to `.env` in that folder and
set `LLM_API_KEY` there. Do not commit the real `.env`.

The scripts below run from `experiments/content_matched`. Generation uses **Git Bash**; the Python
analysis commands can run in the activated environment:

```bash
# Phase 1: original-corpus masking check (no API calls)
python src/00_mask_sanity_check.py
python src/00b_mask_sanity_report.py

# Phase 2: resume content-matched generation when API quotas allow
bash run_overnight.sh
python src/02_build_corpus.py

# Phase 3: fit/evaluate, export zero-shot inputs, then analyze
python src/03_detect_original.py
python src/08_export_fdg_input.py
# Run the versioned Fast-DetectGPT notebooks in colab/ and place their score CSVs back in colab/.
python src/05_glitch_check.py
python src/07_contamination.py
python src/06_analysis.py
```

`06_analysis.py` regenerates [RESULTS_SUMMARY.txt](RESULTS_SUMMARY.txt). The Fast-DetectGPT
notebooks require a GPU runtime; their input/output files and version notes are in [colab/](colab/).
The shared configuration reuses the repository seed, bootstrap count and figure style, while all
experiment outputs stay local to this folder.

## Key files

| Path | Purpose |
|---|---|
| [`src/`](src/) | Generation, cleaning, detector evaluation and analysis scripts |
| [`colab/`](colab/) | Fast-DetectGPT scoring notebooks and score inputs/outputs |
| [`data/clean/`](data/clean/) | Assembled content-matched corpus |
| [`tables/`](tables/) | Results, quality checks and sensitivity tables |
| [`figures/`](figures/) | Masking plot and paper result figures |
| [`cache/`](cache/) | Resumable raw-generation cache; ignored by Git |
| [`RESULTS_SUMMARY.txt`](RESULTS_SUMMARY.txt) | Current generated result summary |
| [`PROGRESS_LOG.txt`](PROGRESS_LOG.txt) | Append-only decisions, run status and chronology |
| [`AI-Text Detector Paper Revised Draft (1).docx`](<AI-Text Detector Paper Revised Draft (1).docx>) | Revised manuscript draft |

## Interpretation and limitations

- The test comparison is content-matched, but all human emails still come from one company and
  historical period.
- Current results pool gpt-oss-120b and Qwen3; the main generator training corpus and planned
  cross-family analysis were incomplete at the recorded checkpoint.
- The held-out gpt-oss-20b model is a new model from the **same** family, not a held-out family.
- The temperature ablation changes temperature and top-p together and covers 50 paired emails.
- Zero-shot baselines, including log-likelihood and log-rank, are explicitly exploratory where
  noted in the results.
- See the paper draft and result summary for the scoring-model contamination test, typography
  normalisation, operating thresholds and confidence-interval details.
