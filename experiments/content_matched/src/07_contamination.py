"""Scoring-model contamination test (Fast-DetectGPT scorers GPT-Neo-2.7B vs Phi-3-mini).

Hypothesis (PROGRESS_LOG 2026-12-12): GPT-Neo was trained on the Pile, which contains the Enron
Emails corpus (Gao et al. 2020); our human emails are AESLC = Enron. Memorisation would make the
Enron emails unusually LIKELY under GPT-Neo, erasing the human/AI likelihood gap Fast-DetectGPT relies on.

Inputs: colab/fdg_scores_<model>.csv (mean per-token log-likelihood, nats: mean_ll = raw text,
mean_ll_norm = ASCII-normalised text) + data/clean/content_matched.csv. Main sample = the 60 human
test emails + AI texts in complete quality-ok triples (same as 06_analysis.py 'main').

Two within-model contrasts (each model's per-token log-likelihood is only compared with itself,
because GPT-Neo (GPT-2 BPE, 50k) and Phi-3 (Llama SentencePiece, 32k) tokenise differently, so
absolute per-token values are NOT comparable across models):
  gap  = mean_ll(Enron human) - mean_ll(AI texts)           per model, per level
  DiD  = gap(GPT-Neo) - gap(Phi-3)
         contamination predicts DiD > 0: Enron relatively more likely under the Pile-trained model.
  paired memorisation test: per source email, ll(original human email) - ll(its POLISH version)
         (polish keeps the content and most wording). Verbatim memorised text should beat its light
         edit by MORE under GPT-Neo -> predicts DiD_paired > 0.
95% CIs: percentile cluster bootstrap over the 60 test source emails (cx.N_BOOTSTRAP, cx.SEED).

Limits (stated in the output): no modern non-Enron human control was available, so a DiD > 0 cannot
separate "GPT-Neo knows Enron" from "Phi-3 (trained largely on modern / synthetic data) finds modern
LLM text unusually likely". Phi-3's training data are not documented to include the Pile, but are
not verified to be Enron-free either.

Output: tables/contamination_test.csv
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import config_exp as cx

MODELS = {"gpt-neo-2.7B": "fdg_scores_gpt-neo-2.7B_v2.csv", "phi-3-mini-4k": "fdg_scores_phi-3-mini-4k.csv"}
TRAIN_GENS = ["gpt_oss_120b", "qwen3_27b"]
LEVELS = ["polish", "rewrite", "scratch"]


def main():
    cm = pd.read_csv(cx.DATA_CLEAN / "content_matched.csv")
    te = cm[(cm.split == "test") & cm.quality_ok & cm.triple_complete]
    te = te[(te.label == 0) | te.generator.isin(TRAIN_GENS)]
    ll = {}
    for m, f in MODELS.items():
        d = pd.read_csv(cx.EXP_ROOT / "colab" / f).set_index("id")
        ll[m] = {"normalised": d.mean_ll_norm, "raw": d.mean_ll}
    sources = sorted(te[te.label == 0].source_id)
    rng = np.random.default_rng(cx.SEED)
    boot = [rng.choice(len(sources), len(sources)) for _ in range(cx.N_BOOTSTRAP)]
    rows = []
    for text in ["normalised", "raw"]:
        t = te.assign(**{m: te.text_id.map(ll[m][text]) for m in MODELS})
        # per-source means: human value, and mean of AI texts of each level (pooled generators)
        hum = t[t.label == 0].set_index("source_id")[list(MODELS)].reindex(sources)
        for lvl in LEVELS:
            ai = t[(t.label == 1) & (t.involvement == lvl)]
            ai_src = ai.groupby("source_id")[list(MODELS)].agg(["sum", "count"]).reindex(sources).fillna(0)
            def stats(idx):
                h = hum.iloc[idx]
                a = ai_src.iloc[idx]
                out = {}
                for m in MODELS:
                    gap = h[m].mean() - a[(m, "sum")].sum() / a[(m, "count")].sum()
                    out[m] = gap
                out["DiD"] = out["gpt-neo-2.7B"] - out["phi-3-mini-4k"]
                if lvl == "polish":   # paired: same source, original vs polish
                    pm = ai.groupby("source_id")[list(MODELS)].mean().reindex(sources).iloc[idx]
                    ok = pm.notna().all(axis=1).values
                    for m in MODELS:
                        out[f"paired_{m}"] = (h[m].values[ok] - pm[m].values[ok]).mean()
                    out["paired_DiD"] = out["paired_gpt-neo-2.7B"] - out["paired_phi-3-mini-4k"]
                return out
            point = stats(np.arange(len(sources)))
            bs = pd.DataFrame([stats(b) for b in boot])
            for k, v in point.items():
                rows.append({"text": text, "level": lvl, "quantity": k, "estimate": v,
                             "ci_low": bs[k].quantile(0.025), "ci_high": bs[k].quantile(0.975),
                             "n_sources": len(sources), "n_ai_texts": len(ai)})
        for m in MODELS:
            rows.append({"text": text, "level": "human", "quantity": f"mean_ll_enron_{m}",
                         "estimate": hum[m].mean(), "ci_low": np.nan, "ci_high": np.nan,
                         "n_sources": len(sources), "n_ai_texts": 0})
    out = pd.DataFrame(rows)
    out.to_csv(cx.TAB_DIR / "contamination_test.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
