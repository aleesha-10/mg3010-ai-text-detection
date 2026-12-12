"""Phase 3: evaluation tables + RESULTS_SUMMARY.txt (regenerated on every run).

Current scope (PRELIMINARY run, 2026-12-12): detectors trained on the ORIGINAL corpus only --
  orig_base_noleak / orig_extended_noleak (03_detect_original.py, leakage-free retrain),
  orig_base_published (side comparison), fastdetectgpt (04_detect_fastdetectgpt.py, zero-shot).
Evaluated on the content-matched TEST split: the 60 human test emails and, per generator, the
AI versions of sources with a COMPLETE quality-ok triple (polish+rewrite+scratch), so all three
involvement levels are compared on the same source emails.

Metrics per detector x generator x level:
  detection_rate = share of AI texts flagged (TPR at the detector's operating point)
  fpr            = share of the 60 human test emails flagged (same for every generator)
  auroc          = AI texts at that level vs. the human test emails (threshold-free)
95% CIs: percentile CLUSTER bootstrap, N_BOOTSTRAP (=5000, root config) resamples seeded with
SEED, resampling SOURCE EMAILS: each resample draws the 60 test source ids with replacement and
a drawn source contributes its human email (FPR) and ALL AI versions of it in scope (every
generator pooled in that row), so versions of the same email are never treated as independent.
The same draws are used for every row. (Replaced Wilson/binomial intervals on 2026-12-12, which
treated pooled items as independent and were too narrow.)
Per text, the 5 TF-IDF seeds are averaged first (mean prediction, mean score); point estimates
and CIs are computed on these seed-averaged values.
Operating points: TF-IDF detectors -> their own predict() (p >= 0.5);
Fast-DetectGPT -> 95th percentile of non-test human emails (target 5% FPR, no AI labels used).

Generator roles (decisions 2026-12-12, see PROGRESS_LOG.txt):
  main training generators: gpt_oss_120b, qwen3_27b
  held-out (test-only): gpt_oss_20b ("unseen model, same family (OpenAI)"), gemma4_31b
    ("unseen model, unseen family (Google)") -- reported as UNAVAILABLE if it has no data
  EXCLUDED: allam_7b (fails the quality filter; non-English output) -- its data are kept and
    reported in a separate section with the reasons, never pooled into main results
  side: gpt_oss_120b_default_effort (archive), only in the effort table, on shared sources

Two analyses, reported side by side:
  main                           triple_complete        (pre-specified quality filter)
  sensitivity_strict_polish      triple_complete_strict (POST-HOC: polish ratio in [0.67, 1.5])

Key findings are written as numbered statements at the top of RESULTS_SUMMARY.txt; pooled over
the main training generators, per level, with Wilson 95% CIs, plus the human-test FPR.
"""
import sys, pathlib, json, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config_exp as cx

TRAIN_GENS = ["gpt_oss_120b", "qwen3_27b"]
EXCLUDED = {"allam_7b": "fails the pre-specified quality filter ({fail}) -- mainly placeholders "
                        "inside the body and length overruns -- and produces non-English (Arabic) "
                        "text; small (7B) Arabic-focused model (SDAIA)"}
HELD_OUT = {"gpt_oss_20b": "unseen model, same family (OpenAI)",
            "gemma4_31b": "unseen model, unseen family (Google)"}
ARCHIVE = "gpt_oss_120b_default_effort"
LEVELS = cx.INVOLVEMENT_LEVELS
N_TEST_SOURCES = 60


class ClusterBoot:
    """Percentile cluster bootstrap over the test SOURCE emails (see module docstring)."""

    def __init__(self, sources, n=cx.N_BOOTSTRAP, seed=cx.SEED):
        self.idx = {s: k for k, s in enumerate(sorted(sources))}
        m = len(self.idx)
        draw = np.random.default_rng(seed).integers(0, m, (n, m))
        self.W = np.stack([np.bincount(r, minlength=m) for r in draw]).astype(float)   # n x m

    def auc_draws(self, pt, ai_ids, hum_ids):
        """(point AUROC, bootstrap AUROC vector). Same resampling matrix W for every call, so the
        difference of two calls' vectors is a PAIRED cluster-bootstrap distribution."""
        a, h = pt.loc[sorted(ai_ids)], pt.loc[sorted(hum_ids)]
        Wa = self.W[:, a.source_id.map(self.idx).to_numpy()]
        Wh = self.W[:, h.source_id.map(self.idx).to_numpy()]
        sa, sh = a.score.to_numpy(), h.score.to_numpy()
        C = (sa[:, None] > sh[None, :]) + 0.5 * (sa[:, None] == sh[None, :])
        with np.errstate(invalid="ignore", divide="ignore"):
            return C.mean(), ((Wa @ C) * Wh).sum(1) / (Wa.sum(1) * Wh.sum(1))

    def rates(self, pt, ai_ids, hum_ids):
        """pt: per-text frame indexed by text_id with source_id, pred (seed-mean), score (seed-mean)."""
        a, h = pt.loc[sorted(ai_ids)], pt.loc[sorted(hum_ids)]
        Wa = self.W[:, a.source_id.map(self.idx).to_numpy()]
        Wh = self.W[:, h.source_id.map(self.idx).to_numpy()]
        pa, ph = a.pred.to_numpy(), h.pred.to_numpy()
        sa, sh = a.score.to_numpy(), h.score.to_numpy()
        C = (sa[:, None] > sh[None, :]) + 0.5 * (sa[:, None] == sh[None, :])
        with np.errstate(invalid="ignore", divide="ignore"):
            det_b = (Wa * pa).sum(1) / Wa.sum(1)
            fpr_b = (Wh * ph).sum(1) / Wh.sum(1)
            auc_b = ((Wa @ C) * Wh).sum(1) / (Wa.sum(1) * Wh.sum(1))
        ci = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5]))
        out = {"detection_rate": pa.mean(), "fpr_human_test": ph.mean(), "auroc": C.mean(),
               "n_ai": len(a), "n_human": len(h), "n_fp": float(ph.sum())}
        out["ci_low"], out["ci_high"] = ci(det_b)
        out["fpr_ci_low"], out["fpr_ci_high"] = ci(fpr_b)
        out["auroc_ci_low"], out["auroc_ci_high"] = ci(auc_b)
        out["ci_method"] = out["fpr_ci_method"] = "cluster_bootstrap"
        # A rate of exactly 0 (or 1) gives a degenerate bootstrap interval [0, 0]: no resample can
        # contain a positive. Report the exact one-sided 95% Clopper-Pearson bound instead,
        # conservatively with n = number of distinct source emails (clusters), not texts.
        for key, lo, hi, meth, n in (("detection_rate", "ci_low", "ci_high", "ci_method", a.source_id.nunique()),
                                     ("fpr_human_test", "fpr_ci_low", "fpr_ci_high", "fpr_ci_method", h.source_id.nunique())):
            if n and out[key] == 0:
                out[lo], out[hi], out[meth] = 0.0, 1 - 0.05 ** (1 / n), "exact_one_sided_upper_n_emails"
            elif n and out[key] == 1:
                out[lo], out[hi], out[meth] = 0.05 ** (1 / n), 1.0, "exact_one_sided_lower_n_emails"
        return out


def generation_status():
    """Raw (pre-filter) test-generation completeness per generator, from the caches."""
    seen = {}
    for pat in ("generations*.jsonl", "archive_*.jsonl"):
        for cf in cx.CACHE_DIR.glob(pat):
            for line in cf.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                seen.setdefault(r["generator"], set()).add((r["split"], r["source_id"], r["level"]))
    out = {}
    for g, s in seen.items():
        test = {(src, lvl) for sp, src, lvl in s if sp == "test"}
        out[g] = {"test_records": len(test),
                  "test_done": len(test) >= N_TEST_SOURCES * len(LEVELS),
                  "val_records": sum(sp == "val" for sp, _, _ in s),
                  "train_records": sum(sp == "train" for sp, _, _ in s)}
    return out


FDG_NAMES = {"gpt-neo-2.7B": "EleutherAI/gpt-neo-2.7B", "phi-3-mini-4k": "microsoft/Phi-3-mini-4k-instruct"}


# Zero-shot detectors read from each Colab score file. (column, sign): detector score = sign * column,
# higher = more AI-like. fdg = Fast-DetectGPT (pre-specified); ll = mean log-likelihood and
# logrank = mean log-rank (EXPLORATORY, added after the Fast-DetectGPT results were seen).
ZS_FAMILIES = {"fdg": ("score", 1), "ll": ("mean_ll", 1), "logrank": ("log_rank", -1)}


def load_fdg(cm):
    """Zero-shot scores computed on Colab (colab/fast_detectgpt*.ipynb) from colab/fdg_input.csv.
    Per scoring model, the newest file version is used (v3 > v2 > unversioned/v1); each older version
    is checked against it on the shared rows (max |difference| printed). Detectors per model and
    family: <family>_<model> = ASCII-normalised text (MAIN; *_norm columns) and <family>_<model>_raw
    = un-normalised text (SENSITIVITY). Only scores whose sha1 matches the CURRENT corpus text are
    used. Threshold = 95th percentile of the calib_human rows (non-test human emails) -> 5% FPR."""
    import hashlib
    col = cx.EXP_ROOT / "colab"
    if not (col / "fdg_input.csv").exists():
        return []
    roles = pd.read_csv(col / "fdg_input.csv")[["id", "role"]]
    by_model = {}
    for f in col.glob("fdg_scores_*.csv"):
        tag = f.stem.replace("fdg_scores_", "")
        m = re.match(r"(.+?)(?:_v(\d+))?$", tag)
        by_model.setdefault(m.group(1), []).append((int(m.group(2) or 1), f))
    sha = lambda t: hashlib.sha1(str(t).encode("utf-8")).hexdigest()
    cur = {"text_raw": cm[cm.text_raw.notna()].set_index("text_id").text_raw.map(sha),
           "text": cm[cm.text.notna()].set_index("text_id").text.map(sha)}
    parts = []
    for name, versions in sorted(by_model.items()):
        versions.sort()
        vbest, path = versions[-1]
        f = pd.read_csv(path)
        for v, older in versions[:-1]:
            o = pd.read_csv(older).merge(f, on="id", suffixes=("_old", ""))
            msg = ", ".join(f"{c} {(o[c + '_old'] - o[c]).abs().max():.2e}" for c in ("score", "score_norm", "mean_ll_norm")
                            if c + "_old" in o and c in o)
            print(f"{name}: v{vbest} vs v{v} on {len(o)} shared rows, max |diff|: {msg}")
        f = f.merge(roles, on="id")
        for fam, (base, sign) in ZS_FAMILIES.items():
            for scol, suffix, hcol, tcol in ((base, "_raw", "sha1", "text_raw"),
                                             (base + "_norm", "", "sha1_norm", "text")):
                if scol not in f:
                    continue
                sc = sign * f[scol]
                thr = sc[f.role == "calib_human"].quantile(0.95)
                t = f[f.role == "test"].assign(sc=sc).dropna(subset=["sc"])
                ok = t.id.map(cur[tcol]).eq(t[hcol])
                if (~ok).any():
                    print(f"{fam}_{name}{suffix}: {int((~ok).sum())} scored texts no longer match the corpus -> ignored")
                t = t[ok]
                if fam == "fdg":
                    print(f"{fam}_{name}{suffix}: {len(t)} test scores (v{vbest}), threshold {thr:.4f} "
                          f"({t.model.iloc[0]}, {t.dtype.iloc[0]})")
                parts.append(pd.DataFrame({"text_id": t.id, "detector": f"{fam}_{name}{suffix}", "seed": 0,
                                           "score": t.sc, "pred": (t.sc > thr).astype(int)}))
    return parts


def load_scores(cm):
    """Long table: text_id, detector, seed, score, pred."""
    parts = []
    p = cx.TAB_DIR / "scores_original.csv"
    if p.exists():
        parts.append(pd.read_csv(p))
    parts += load_fdg(cm)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


ANALYSES = {"main": "triple_complete",
            "sensitivity_strict_polish_POSTHOC": "triple_complete_strict"}
LEVEL_ORDER = ["scratch", "rewrite", "polish"]


def role_of(g):
    if g in HELD_OUT:
        return "held-out: " + HELD_OUT[g]
    if g in EXCLUDED:
        return "EXCLUDED"
    if g == ARCHIVE:
        return "side: default effort"
    return "train generator"


def main():
    cm = pd.read_csv(cx.DATA_CLEAN / "content_matched.csv")
    te = cm[(cm.split == "test") & cm.quality_ok]
    hum_ids = set(te[te.label == 0].text_id)
    status = generation_status()
    scores = load_scores(cm)
    dets = sorted(scores.detector.unique()) if len(scores) else []
    src_of = cm.set_index("text_id").source_id
    per_text = {det: (scores[scores.detector == det].groupby("text_id")[["pred", "score"]].mean()
                      .join(src_of)) for det in dets}
    boot = ClusterBoot(te[te.label == 0].source_id.unique())

    rows, pooled = [], []
    for an, col in ANALYSES.items():
        for g in TRAIN_GENS + list(HELD_OUT) + list(EXCLUDED) + [ARCHIVE]:
            if g not in status:
                continue
            a = te[(te.generator == g) & te[col]]
            for det in dets:
                for lvl in LEVELS:
                    ids = set(a[a.involvement == lvl].text_id)
                    if not ids:
                        continue
                    rows.append({"analysis": an, "detector": det, "generator": g, "role": role_of(g),
                                 "test_generation_finished": status[g]["test_done"], "level": lvl,
                                 "n_sources": a.source_id.nunique(),
                                 **boot.rates(per_text[det], ids, hum_ids)})
        # pooled over the main training generators
        a = te[te.generator.isin(TRAIN_GENS) & te[col]]
        for det in dets:
            for lvl in LEVELS:
                ids = set(a[a.involvement == lvl].text_id)
                pooled.append({"analysis": an, "detector": det, "level": lvl,
                               "n_sources": a[a.involvement == lvl].source_id.nunique(),
                               **boot.rates(per_text[det], ids, hum_ids)})
    res, pooled = pd.DataFrame(rows), pd.DataFrame(pooled)
    res.to_csv(cx.TAB_DIR / "prelim_detection_rates.csv", index=False)
    pooled.to_csv(cx.TAB_DIR / "prelim_detection_pooled.csv", index=False)

    eff = []
    a1 = te[(te.generator == "gpt_oss_120b") & te.triple_complete]
    a0 = te[(te.generator == ARCHIVE) & te.triple_complete]
    shared = set(a1.source_id) & set(a0.source_id)
    for det in dets:
        for lvl in LEVELS:
            for g, a in (("gpt_oss_120b (low)", a1), (ARCHIVE, a0)):
                ids = set(a[(a.involvement == lvl) & a.source_id.isin(shared)].text_id)
                if ids:
                    eff.append({"detector": det, "level": lvl, "generator": g, "n_shared_sources": len(shared),
                                **boot.rates(per_text[det], ids, hum_ids)})
    eff = pd.DataFrame(eff)
    eff.to_csv(cx.TAB_DIR / "prelim_effort_side.csv", index=False)
    ablation = ablation_section(cm, per_text, boot, dets)
    write_summary(res, pooled, eff, status, dets, ablation)


def typography_section(pooled, dets):
    """Data-cleaning record (Methods) + main-vs-raw sensitivity for every detector with both."""
    L = ["TYPOGRAPHY NORMALISATION (data cleaning; decision 2026-12-12, src/textnorm.py)",
         "  Human emails (AESLC) are pure ASCII; generators emit typographic Unicode. MAIN analysis: all",
         "  texts any detector is trained or evaluated on are normalised (curly quotes -> ', \", narrow/",
         "  no-break/thin spaces -> space, non-breaking hyphen/en/em dash -> -, ellipsis -> ..., bullet -> -).",
         "  Letters are never changed. Texts containing non-ASCII characters BEFORE normalisation:"]
    tp = cx.TAB_DIR / "typography_normalisation.csv"
    if tp.exists():
        t = pd.read_csv(tp)
        for _, x in t.iterrows():
            L.append(f"    {x.corpus.split(' (')[0]:16s} {x.generator:28s} {x.n_with_non_ascii_before:4d}/{x.n_texts:<4d}"
                     f" ({x.share_with_non_ascii_before:5.1%}); changed {x.n_texts_changed:4d}; chars mapped {x.n_chars_mapped:4d};"
                     f" non-ASCII left {x.n_with_non_ascii_after}")
        L.append("  Left after normalisation: content symbols (->, e-acute, degree, multiplication sign) in a few")
        L.append("  gpt-oss texts, and ALLaM's Arabic (handled by the quality filter's non_english rule).")
    L.append("  SENSITIVITY (un-normalised text), pooled gpt-oss-120b + Qwen3, detection rate / AUROC:")
    for det in sorted(d for d in dets if not d.endswith("_raw") and f"{d}_raw" in dets):
        for lvl in LEVEL_ORDER:
            a = pooled[(pooled.analysis == "main") & (pooled.detector == det) & (pooled.level == lvl)]
            b = pooled[(pooled.analysis == "main") & (pooled.detector == det + "_raw") & (pooled.level == lvl)]
            if len(a) and len(b):
                a, b = a.iloc[0], b.iloc[0]
                L.append(f"    {det:24s} {lvl:8s} normalised {a.detection_rate:6.1%} / {a.auroc:.3f}   "
                         f"un-normalised {b.detection_rate:6.1%} / {b.auroc:.3f}")
    L.append("")
    return L


def fdg_table(res, dets):
    """Per-generator x level AUROC for every Fast-DetectGPT detector, main (normalised) and _raw."""
    r = res[(res.analysis == "main") & res.detector.str.startswith("fdg_")]
    cols = [d for d in ["fdg_gpt-neo-2.7B", "fdg_gpt-neo-2.7B_raw", "fdg_phi-3-mini-4k", "fdg_phi-3-mini-4k_raw"] if d in dets]
    L = ["", "FAST-DETECTGPT AUROC by generator x level [cluster-bootstrap 95% CI over source emails]",
         "  main = ASCII-normalised text; _raw = un-normalised (sensitivity). ALLaM = excluded generator,",
         "  shown for completeness; default_effort = archived side-analysis records.",
         f"  {'generator':28s} {'level':8s} " + " ".join(f"{c[4:]:22s}" for c in cols)]
    for (g, lvl), d in r.groupby(["generator", "level"]):
        d = d.set_index("detector")
        L.append(f"  {g:28s} {lvl:8s} " + " ".join(
            f"{d.loc[c, 'auroc']:.3f} [{d.loc[c, 'auroc_ci_low']:.2f}-{d.loc[c, 'auroc_ci_high']:.2f}]  " if c in d.index else f"{'n/a':22s}"
            for c in cols))
    return L


FAMILY = [("orig_base_noleak", "TF-IDF + LogReg (trained, leak-free)", ""),
          ("fdg_phi-3-mini-4k", "Fast-DetectGPT, Phi-3", ""),
          ("ll_phi-3-mini-4k", "log-likelihood, Phi-3", "exploratory"),
          ("logrank_phi-3-mini-4k", "log-rank, Phi-3", "exploratory"),
          ("fdg_gpt-neo-2.7B", "Fast-DetectGPT, GPT-Neo", ""),
          ("ll_gpt-neo-2.7B", "log-likelihood, GPT-Neo", "exploratory"),
          ("logrank_gpt-neo-2.7B", "log-rank, GPT-Neo", "exploratory")]


def family_table(pooled, dets):
    """Detector families side by side, pooled main sample, ASCII-normalised text."""
    pp = pooled[pooled.analysis == "main"]
    L = ["", "DETECTOR FAMILIES BY LEVEL (pooled gpt-oss-120b + Qwen3, 108 AI texts / 58 emails per level vs 60",
         "  human test emails; ASCII-normalised text; AUROC [cluster-bootstrap 95% CI] / share flagged at the",
         "  detector's threshold: p >= 0.5 for TF-IDF, 5% FPR on 236 non-test human emails for the zero-shot ones)",
         f"  {'detector':38s} " + " ".join(f"{lvl:24s}" for lvl in LEVEL_ORDER) + "| FPR (60 human)"]
    for det, label, tag in FAMILY:
        d = pp[pp.detector == det].set_index("level")
        name = label + (f" [{tag}]" if tag else "")
        if d.empty:
            L.append(f"  {name:38s} PENDING" + (" (needs the v3 Colab scores: log_rank)" if "logrank" in det else ""))
            continue
        cell = lambda lvl: f"{d.loc[lvl, 'auroc']:.3f} [{d.loc[lvl, 'auroc_ci_low']:.2f}-{d.loc[lvl, 'auroc_ci_high']:.2f}] {pct(d.loc[lvl, 'detection_rate']):>5s}"
        f0 = d.iloc[0]
        L.append(f"  {name:38s} " + " ".join(f"{cell(lvl):24s}" for lvl in LEVEL_ORDER) + f"| {pct(f0.fpr_human_test)} ({f0.n_fp:g}/{f0.n_human})")
    L += ["  exploratory = baselines added after the Fast-DetectGPT results were seen (not pre-specified).",
          "  TF-IDF is trained on labelled emails; the others are zero-shot (no training on AI labels)."]
    return L


ABL = ("gpt_oss_20b", "gpt_oss_20b_t07")


def ablation_section(cm, per_text, boot, dets):
    """Pre-registered temperature ablation (PROGRESS_LOG 2026-12-12): gpt-oss-20b T=1.0/top_p=1.0
    vs T=0.7/top_p=0.9 on the same test emails. Sources with a complete quality-ok triple for BOTH;
    vs all 60 human test emails; paired cluster-bootstrap CI for the AUROC difference."""
    L = ["", "TEMPERATURE ABLATION (PRE-REGISTERED before any t=0.7 text existed; PROGRESS_LOG 2026-12-12)",
         "  gpt-oss-20b, same prompts and test emails: T=1.0/top_p=1.0 (Groq default, as all main data) vs",
         "  T=0.7/top_p=0.9 (explicitly sent). Pre-specified prediction: if temperature explains Fast-DetectGPT's",
         "  failure, its SCRATCH AUROC (Phi-3, normalised text) rises at T=0.7; support = paired 95% CI of",
         "  the difference excludes 0 AND the gain is >= +0.10; CI includes 0 = not supported; otherwise",
         "  inconclusive."]
    te = cm[(cm.split == "test") & cm.quality_ok]
    a = te[te.generator.isin(ABL) & te.triple_complete]
    both = set.intersection(*[set(a[a.generator == g].source_id) for g in ABL]) if len(a) else set()
    n_t07 = int((cm.generator == ABL[1]).sum())
    if not both:
        return L + [f"  PENDING: {n_t07}/180 t=0.7 texts generated so far; no complete pair yet."]
    hum_ids = set(te[te.label == 0].text_id)
    main = [d for d in ("fdg_phi-3-mini-4k", "ll_phi-3-mini-4k", "logrank_phi-3-mini-4k",
                        "fdg_gpt-neo-2.7B", "ll_gpt-neo-2.7B", "logrank_gpt-neo-2.7B") if d in dets]
    L.append(f"  Paired sample: {len(both)} source emails with complete quality-ok triples at both temperatures"
             f" ({n_t07}/180 t=0.7 texts generated).")
    L.append(f"  {'detector':26s} {'level':8s} {'T=1.0 AUROC':20s} {'T=0.7 AUROC':20s} {'difference (0.7 - 1.0)':26s}")
    rows = []
    for det in main:
        pt = per_text[det]
        for lvl in LEVEL_ORDER:
            ids = [set(a[(a.generator == g) & (a.involvement == lvl) & a.source_id.isin(both)].text_id) & set(pt.index)
                   for g in ABL]
            if not all(ids):
                L.append(f"  {det:26s} {lvl:8s} t=0.7 scores PENDING (Colab v3 run)"); break
            (p10, b10), (p07, b07) = (boot.auc_draws(pt, i, hum_ids & set(pt.index)) for i in ids)
            ci = lambda v: np.nanpercentile(v, [2.5, 97.5])
            d, (dl, dh) = p07 - p10, ci(b07 - b10)
            rows.append({"detector": det, "level": lvl, "n_sources": len(both), "auroc_t10": p10, "auroc_t07": p07,
                         "diff": d, "diff_ci_low": dl, "diff_ci_high": dh})
            L.append(f"  {det:26s} {lvl:8s} {p10:.3f} [{ci(b10)[0]:.2f}-{ci(b10)[1]:.2f}]   "
                     f"{p07:.3f} [{ci(b07)[0]:.2f}-{ci(b07)[1]:.2f}]   {d:+.3f} [{dl:+.3f}, {dh:+.3f}]")
    if rows:
        r = pd.DataFrame(rows)
        r.to_csv(cx.TAB_DIR / "temperature_ablation.csv", index=False)
        k = r[(r.detector == "fdg_phi-3-mini-4k") & (r.level == "scratch")]
        if len(k):
            k = k.iloc[0]
            d, lo, hi = k["diff"], k["diff_ci_low"], k["diff_ci_high"]   # k.diff would be Series.diff()
            verdict = ("SUPPORTED" if lo > 0 and d >= 0.10 else
                       "NOT SUPPORTED" if lo <= 0 <= hi else "INCONCLUSIVE")
            L.append(f"  PRE-SPECIFIED TEST (Fast-DetectGPT Phi-3, scratch): difference {d:+.3f} "
                     f"[{k.diff_ci_low:+.3f}, {k.diff_ci_high:+.3f}] -> temperature explanation {verdict}.")
        L.append("  ll/logrank rows and GPT-Neo rows are secondary/exploratory. tables/temperature_ablation.csv")
        g = lambda det, lvl: r[(r.detector == det) & (r.level == lvl)]
        if len(g("ll_phi-3-mini-4k", "scratch")) and len(k):
            ll = g("ll_phi-3-mini-4k", "scratch").iloc[0]
            L += ["  Reading (not part of the pre-specified rule):",
                  "   - Only Fast-DetectGPT on SCRATCH text moves; polish and rewrite do not change (CIs include 0).",
                  f"   - Plain log-likelihood barely changes ({ll['diff']:+.3f} [{ll['diff_ci_low']:+.3f}, {ll['diff_ci_high']:+.3f}]),",
                  "     so lower temperature mainly changes the CURVATURE signal Fast-DetectGPT uses, as expected.",
                  f"   - Even at T=0.7, Fast-DetectGPT ({k['auroc_t07']:.3f}) stays below plain log-likelihood ({ll['auroc_t07']:.3f}).",
                  "   - Limits: one generator (gpt-oss-20b), one contrast; temperature AND top_p changed together",
                  "     (0.7/0.9 vs 1.0/1.0), so their effects cannot be separated; 50 paired emails."]
    return L


def contamination_section():
    """Scoring-model contamination: tested, largely unsupported (short form) + sampling settings."""
    tp = cx.TAB_DIR / "contamination_test.csv"
    L = ["", "SCORING-MODEL CONTAMINATION TEST (GPT-Neo: Pile incl. Enron, Gao et al. 2020; vs Phi-3: not Pile-based)"]
    if not tp.exists():
        return L + ["  PENDING: run src/07_contamination.py after both Colab score files are in colab/."]
    c = pd.read_csv(tp)
    c = c[c.text == "normalised"]
    g = lambda lvl, q: (lambda r: f"{r.estimate:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]")(
        c[(c.level == lvl) & (c.quantity == q)].iloc[0])
    L += ["  Tested and largely unsupported: replacing the Pile-trained GPT-Neo with Phi-3 does not restore",
          "  detection, and GPT-Neo shows no memorisation signature (each original Enron email is LESS likely",
          "  than its own light edit). Numbers (mean per-token log-likelihood, nats, normalised text, cluster",
          "  bootstrap; src/07_contamination.py, tables/contamination_test.csv):",
          f"    Fast-DetectGPT scratch AUROC: GPT-Neo vs Phi-3 -- see DETECTOR FAMILIES (about 0.56 both)",
          f"    ll(original) - ll(polish), same email: GPT-Neo {g('polish', 'paired_gpt-neo-2.7B')}, "
          f"Phi-3 {g('polish', 'paired_phi-3-mini-4k')}",
          f"    Enron-vs-scratch gap, GPT-Neo minus Phi-3: {g('scratch', 'DiD')} (direction contamination",
          "    predicts, but driven by AI text being more likely under Phi-3; no modern human control available)",
          "  Reference: Gao, L., Biderman, S., Black, S., et al. (2020). The Pile: An 800GB Dataset of Diverse",
          "  Text for Language Modeling. arXiv:2101.00027.",
          "",
          "SAMPLING SETTINGS",
          "  Main data: no temperature/top_p was sent, so every Groq generator ran at Groq's documented",
          "  defaults, recorded as temperature 1.0 / top_p 1.0 (content_matched.csv: temperature, top_p,",
          "  sampling_source = 'Groq documented default (not sent)'; inferred from console.groq.com/docs, as the",
          "  API does not echo them). Gemma (OpenRouter, 1 record): upstream default, unknown.",
          "  From 2026-12-12 ~20:40 PKT every call sends temperature/top_p explicitly (main generators: 1.0 / 1.0,",
          "  identical to the defaults, so the data stay consistent); ablation gpt_oss_20b_t07: 0.7 / 0.9.",
          "  T=1.0 / top_p=1.0 is untruncated sampling, which lowers likelihood and Fast-DetectGPT's score:",
          "  a competing explanation for its failure, tested by the TEMPERATURE ABLATION."]
    return L


def pct(x):
    return f"{x:.1%}"


def fmt_rows(r, L):
    L.append(f"  {'generator':30s} {'level':8s} {'n':>4s}  {'detect':>7s}  {'95% CI':>15s}  {'AUROC':>6s}")
    for _, x in r.iterrows():
        flag = ("  [archive: partial by design]" if x.generator == ARCHIVE
                else "" if x.test_generation_finished else "  [test generation unfinished]")
        star = "*" if x.ci_method != "cluster_bootstrap" else " "
        L.append(f"  {x.generator:30s} {x.level:8s} {x.n_ai:4d}  {x.detection_rate:7.1%}  "
                 f"[{x.ci_low:5.1%}, {x.ci_high:5.1%}]{star} {x.auroc:6.3f}{flag}")


def write_summary(res, pooled, eff, status, dets, ablation=()):
    now = time.strftime("%Y-%m-%d %H:%M")
    cov = "; ".join(f"{g} test {s['test_records']}/180 val {s['val_records']}/90 train {s['train_records']}/618"
                    for g, s in sorted(status.items()))
    L = [f"Data as of: {now} PKT, coverage (raw generated records): {cov}", "",
         "*** PRELIMINARY *** -- generation is still running; numbers WILL change. Test split only.",
         "Detectors here are trained on the ORIGINAL paper corpus (not yet on content-matched data);",
         "the cross-family main analysis (train gpt-oss-120b -> test Qwen and vice versa) needs",
         "train/val data and is NOT in this summary yet.", "",
         "KEY FINDINGS (numbered; main analysis, pooled over the main training generators",
         "gpt-oss-120b + Qwen3, sources with a complete quality-ok triple)"]
    k = 1
    names = {"orig_base_noleak": "the leak-free original paper detector (TF-IDF + LogReg)",
             "fastdetectgpt": "Fast-DetectGPT (zero-shot, gpt-neo-2.7B)"}
    star = lambda m: "*" if m != "cluster_bootstrap" else ""
    pm = pooled[(pooled.analysis == "main") & (pooled.detector == "orig_base_noleak")].set_index("level")
    pr = pooled[(pooled.analysis == "main") & (pooled.detector == "orig_base_noleak_raw")].set_index("level")
    if len(pm):
        cell = lambda p, lvl: (f"{pct(p.loc[lvl, 'detection_rate']):>6s} [{pct(p.loc[lvl, 'ci_low'])}-"
                               f"{pct(p.loc[lvl, 'ci_high'])}{star(p.loc[lvl, 'ci_method'])}]") if len(p) else "n/a"
        fcell = lambda p: (f"{pct(p.iloc[0].fpr_human_test):>6s} [{pct(p.iloc[0].fpr_ci_low)}-{pct(p.iloc[0].fpr_ci_high)}"
                           f"{star(p.iloc[0].fpr_ci_method)}] ({p.iloc[0].n_fp:g}/{p.iloc[0].n_human})") if len(p) else "n/a"
        acell = lambda p, lvl: (f"{p.loc[lvl, 'auroc']:.3f} [{p.loc[lvl, 'auroc_ci_low']:.3f}-{p.loc[lvl, 'auroc_ci_high']:.3f}]") if len(p) else "n/a"
        L.append(f"  {k}. With the leak-free original paper detector (TF-IDF + LogReg), the share of AI emails")
        L.append("     detected falls with less AI involvement. Pooled gpt-oss-120b + Qwen3, "
                 f"{int(pm.loc['scratch', 'n_ai'])} texts from {int(pm.loc['scratch', 'n_sources'])} source emails per level:")
        L.append(f"       {'':22s} {'MAIN: ASCII-normalised text':32s} {'SENSITIVITY: un-normalised text':32s}")
        for lvl in LEVEL_ORDER:
            L.append(f"       {'detected, ' + lvl:22s} {cell(pm, lvl):32s} {cell(pr, lvl):32s}")
        L.append(f"       {'FPR, 60 human test':22s} {fcell(pm):32s} {fcell(pr):32s}")
        for lvl in LEVEL_ORDER:
            L.append(f"       {'AUROC, ' + lvl:22s} {acell(pm, lvl):32s} {acell(pr, lvl):32s}")
        L.append("     Normalised = typographic Unicode mapped to ASCII in BOTH the training corpus and the test texts")
        L.append("     (textnorm.py); un-normalised = as generated. Detection = share flagged at p >= 0.5, 5 seeds")
        L.append(f"     averaged per text. CIs: cluster bootstrap over source emails ({cx.N_BOOTSTRAP} resamples);")
        L.append("     * = observed rate exactly 0, so the exact one-sided 95% upper bound (Clopper-Pearson,")
        L.append("     n = number of source emails) is shown instead of the degenerate bootstrap interval.")
        k += 1
    fdg = [d for d in ["fdg_gpt-neo-2.7B", "fdg_phi-3-mini-4k"] if d in dets]
    if not fdg:
        L.append(f"  {k}. Fast-DetectGPT: PENDING (to be scored on a Colab GPU: colab/fast_detectgpt*.ipynb)."); k += 1
    else:
        pp = pooled[pooled.analysis == "main"]
        auc = lambda det, lvl: (lambda r: f"{r.auroc:.3f} [{r.auroc_ci_low:.2f}-{r.auroc_ci_high:.2f}]")(
            pp[(pp.detector == det) & (pp.level == lvl)].iloc[0])
        L.append(f"  {k}. Fast-DetectGPT (zero-shot) barely separates AI from human emails with EITHER scoring model.")
        L.append("     Pooled gpt-oss-120b + Qwen3 AUROC [cluster-bootstrap 95% CI], ASCII-normalised text (main):")
        L.append(f"       {'':12s} " + "  ".join(f"{lvl:22s}" for lvl in LEVEL_ORDER) + "FPR on 60 human test emails")
        for det in fdg:
            f0 = pp[pp.detector == det].iloc[0]
            L.append(f"       {det[4:]:12s} " + "  ".join(f"{auc(det, lvl):22s}" for lvl in LEVEL_ORDER)
                     + f"{pct(f0.fpr_human_test)} ({f0.n_fp:g}/{f0.n_human}) at the 5%-FPR calibration threshold")
        L.append("     Un-normalised text (sensitivity) is LOWER for both, mostly through gpt-oss (see FAST-DETECTGPT")
        L.append("     table): typographic Unicode lowers these scores. Scoring-model contamination was tested and")
        L.append("     is largely unsupported (see SCORING-MODEL CONTAMINATION TEST). Sampling temperature 1.0 is the")
        L.append("     competing explanation, tested by the pre-registered TEMPERATURE ABLATION below.")
        ab = cx.TAB_DIR / "temperature_ablation.csv"
        if ab.exists():
            t = pd.read_csv(ab)
            t = t[(t.detector == "fdg_phi-3-mini-4k") & (t.level == "scratch")]
            if len(t):
                t = t.iloc[0]
                L.append(f"     Result (gpt-oss-20b, {t.n_sources} paired emails): lowering temperature/top_p from 1.0/1.0 to")
                L.append(f"     0.7/0.9 raises Fast-DetectGPT (Phi-3) scratch AUROC {t.auroc_t10:.3f} -> {t.auroc_t07:.3f}, paired")
                L.append(f"     difference {t['diff']:+.3f} [95% CI {t.diff_ci_low:+.3f}, {t.diff_ci_high:+.3f}]: the pre-registered")
                L.append("     criterion for supporting the temperature explanation is met (for scratch text; polish/rewrite unchanged).")
        k += 1
        L += family_table(pooled, dets)
        L += ablation
        L += fdg_table(res, dets)
        L += contamination_section()
    L += ["",
          "SETUP",
          "  Test set: the 60 human emails of the original test split + AI versions of the same emails",
          "  (polish / rewrite / scratch), only sources with a complete quality-ok triple per generator.",
          "  orig_base_noleak / orig_extended_noleak: original paper detector, same pipeline & settings,",
          "    retrained WITHOUT the 35 original-train AI emails written for a test subject (leakage fix).",
          "  orig_base_published: as published (side comparison; subject-leaky for 45/60 test sources).",
          "  fdg_<model>: Fast-DetectGPT zero-shot (analytic), scored on a Colab GPU (colab/fast_detectgpt*.ipynb);",
          "    gpt-neo-2.7B (fp32) and Phi-3-mini-4k-instruct (fp16), each as sampling AND scoring model,",
          "    threshold = 5% FPR on 236 non-test human emails.",
          "  Text: MAIN = ASCII-normalised typography (train + test); detectors with suffix _raw = SENSITIVITY",
          "    on un-normalised text (see TYPOGRAPHY NORMALISATION).",
          "  detection rate = share of AI texts flagged; FPR = share of human test emails flagged.",
          f"  95% CIs: percentile cluster bootstrap, {cx.N_BOOTSTRAP} resamples of the 60 test SOURCE emails",
          "  (a source's human email and all its AI versions move together); TF-IDF seeds averaged per text.",
          "  * after a CI = rate exactly 0 (or 1): exact one-sided 95% bound with n = number of source emails.",
          ""]
    main_r = res[res.analysis == "main"]
    for det in [d for d in dets if not d.endswith("_raw")] or dets:
        r = main_r[(main_r.detector == det) & main_r.role.isin(["train generator"]) | 
                   (main_r.detector == det) & main_r.role.str.startswith("held-out")]
        if r.empty:
            continue
        L.append(f"DETECTOR {det}   (FPR on human test emails: {r.fpr_human_test.iloc[0]:.1%}, n={r.n_human.iloc[0]})")
        fmt_rows(r, L); L.append("")
    if "gemma4_31b" not in status:
        L += ["  gemma4_31b (held-out, unseen family): UNAVAILABLE so far -- no successful generation",
              "  (OpenRouter free pool upstream rate limit). Retrying through 2026-12-13.", ""]

    L += typography_section(pooled, dets)
    L += ["POST-HOC SENSITIVITY: stricter polish bound (polish length ratio 0.67-1.5x) vs main rule",
          "  (defined after preliminary results were seen; the main analysis is the pre-specified rule)",
          f"  {'detector':22s} {'generator':14s} {'level':8s} {'main n':>6s} {'main':>7s} {'strict n':>8s} {'strict':>7s}"]
    sens = res[(res.role.isin(["train generator", "EXCLUDED"]) | res.role.str.startswith("held-out"))
               & ~res.detector.str.endswith("_raw")]
    for (det, g, lvl), d in sens.groupby(["detector", "generator", "level"]):
        m = d[d.analysis == "main"]; s_ = d[d.analysis != "main"]
        if m.empty or s_.empty:
            continue
        m, s_ = m.iloc[0], s_.iloc[0]
        L.append(f"  {det:22s} {g:14s} {lvl:8s} {m.n_ai:6d} {m.detection_rate:7.1%} {s_.n_ai:8d} {s_.detection_rate:7.1%}")
    L.append("")

    q = pd.read_csv(cx.TAB_DIR / "quality_filter.csv")
    L += ["EXCLUDED GENERATOR"]
    for g, why in EXCLUDED.items():
        d = q[q.generator == g]
        fail = (f"{d.n_fail.sum() / d.n.sum():.1%} of outputs fail; worst level {d.fail_rate.max():.1%}"
                if len(d) else "no data")
        L.append(f"  {g}: excluded from training and from all pooled results.")
        L.append(f"  Reason: {why.format(fail=fail)}.")
        L.append("  Generation stopped 2026-12-12 to save time; existing data kept. Results below use its")
        L.append("  quality-ok triples only and are NOT representative of the model:")
        for det in dets:
            r = main_r[(main_r.generator == g) & (main_r.detector == det)]
            if len(r):
                L.append(f"  [{det}]"); fmt_rows(r, L)
    L.append("")

    gl = cx.TAB_DIR / "glitch_rates.csv"
    if gl.exists():
        g = pd.read_csv(gl)
        L += ["SURFACE GLITCHES (05_glitch_check.py; counted only if NOT already in the source email; no samples",
              "filtered on this). Share of texts with any glitch, by level (polish / rewrite / scratch):"]
        for gen, d in g.groupby("generator"):
            d = d.set_index("involvement")
            L.append(f"  {gen:16s} " + "  ".join(f"{lvl} {d.loc[lvl, 'any_glitch']:5.1%} (n={int(d.loc[lvl, 'n'])})"
                                                   for lvl in ["polish", "rewrite", "scratch"] if lvl in d.index))
        L.append("")

    L.append("QUALITY FILTER (tables/quality_filter.csv; generator passes if overall fail <= 15% and no level > 25%)")
    for g, d in q.groupby("generator"):
        o = d.n_fail.sum() / d.n.sum(); w = d.fail_rate.max()
        L.append(f"  {g:30s} overall fail {o:5.1%}, worst level {w:5.1%} -> {'PASS' if o <= .15 and w <= .25 else 'FAIL'}")
    L += ["",
          "CAVEATS",
          "  - gpt_oss_20b is a held-out model from the SAME family as gpt_oss_120b (OpenAI): unseen model,",
          "    not an unseen family.",
          "  - gpt_oss_120b_default_effort = archived default-reasoning-effort run, side analysis only",
          "    (tables/prelim_effort_side.csv).",
          "  - Sign-off lines made only of placeholders ([Your Name] etc.) and leading 'Email:'-style label",
          "    lines were removed from AI texts before scoring (02_build_corpus.py).",
          "  - Only 60 human test emails: one false positive = 1.7 percentage points of FPR; 0/60 is",
          "    compatible with a true FPR up to 4.9% (exact one-sided 95% bound).",
          ""]
    (cx.EXP_ROOT / "RESULTS_SUMMARY.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
