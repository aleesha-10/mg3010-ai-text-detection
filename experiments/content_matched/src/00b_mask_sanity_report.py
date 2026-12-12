"""Paper-ready outputs for the Phase 1 masking sanity check. Run after 00_mask_sanity_check.py.
Reads tables/mask_sanity.csv and tables/mask_sanity_top_features_masked_stripped.csv (already
written by 00_mask_sanity_check.py) and writes:
  tables/mask_sanity_summary.csv   one row per variant, point estimates only (see note below)
  figures/fig_mask_sanity_top_features.png/.pdf   top 10 human- vs AI-leaning features, stripped variant

Note: unlike 09_repeated_splits.py, the 5 "seeds" here only change the LogisticRegression's
random_state on the SAME fixed train/test split from 01_clean_data.py -- they are not independent
resamples of the data. SD across seeds is ~0 and is not a meaningful uncertainty estimate; the
summary table below reports point estimates only, not mean +/- SD.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config_exp as cx

OLIVE, OCHRE, INK, GRID = "#56622B", "#B0701F", "#26282A", "#D9D6CC"
VARIANT_LABEL = {"original": "Original", "masked_tagged": "Masked (tagged)", "masked_stripped": "Masked (stripped)"}

plt.rcParams.update(cx.FIG_STYLE)
plt.rcParams.update({"axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True})

res = pd.read_csv(cx.TAB_DIR / "mask_sanity.csv")
summary = res.groupby("variant")[["accuracy", "f1", "roc_auc"]].mean().round(3)
summary = summary.reindex(["original", "masked_tagged", "masked_stripped"])
summary.index = [VARIANT_LABEL[v] for v in summary.index]
summary.index.name = "variant"
summary.to_csv(cx.TAB_DIR / "mask_sanity_summary.csv")
print("tables/mask_sanity_summary.csv (point estimates; seeds here don't vary the split, see docstring):")
print(summary.to_string())

tf = pd.read_csv(cx.TAB_DIR / "mask_sanity_top_features_masked_stripped.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.3))
for ax, dirn, c, ttl in zip(axs, ["human", "AI"], [OCHRE, OLIVE],
                            ["Human-leaning (entities/domain terms deleted)", "AI-leaning (entities/domain terms deleted)"]):
    d = tf[tf.direction == dirn].copy()
    d["a"] = d.weight.abs()
    d = d.sort_values("a")
    ax.barh(d.feature, d.a, color=c)
    ax.set_title(ttl, fontsize=8.5)
    ax.set_xlabel("|logistic-regression weight|")
fig.tight_layout()
cx.FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(cx.FIG_DIR / "fig_mask_sanity_top_features.png", dpi=cx.DPI)
fig.savefig(cx.FIG_DIR / "fig_mask_sanity_top_features.pdf")
plt.close(fig)
print("saved figures/fig_mask_sanity_top_features.png/.pdf")
