"""Builds the two Colab notebooks from one set of cells so they cannot drift apart.
v3 (2026-12-12 evening): + log-rank baseline (exploratory) and the temperature-ablation rows
(gpt_oss_20b_t07) appended to fdg_input.csv; outputs fdg_scores_<model>_v3.csv. The v2 notebooks
as run are kept as *_v2_as_run.ipynb.
  fast_detectgpt.ipynb        EleutherAI/gpt-neo-2.7B   (v2: + normalised-text scores, mean log-lik,
                              contamination check; output fdg_scores_gpt-neo-2.7B_v2.csv)
  fast_detectgpt_phi3.ipynb   microsoft/Phi-3-mini-4k-instruct, fp16 on a T4
Both read fdg_input.csv (id, generator, level, label, text, role, sha1, text_norm, sha1_norm).
Run: python colab/make_notebooks.py   (from experiments/content_matched)
"""
import json, pathlib

HERE = pathlib.Path(__file__).resolve().parent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def build(model, tag, dtype_rule, intro_extra, load_kwargs):
    out = f"fdg_scores_{tag}.csv"
    cells = [
        md(f"""
# Fast-DetectGPT scoring + contamination check: `{model}`

Scores every text in `fdg_input.csv` with **Fast-DetectGPT** (Bao et al., ICLR 2024), analytic
criterion, using **{model}** as both sampling and scoring model. {intro_extra}

**Upload** (file pane on the left, or when cell 3 asks): `experiments/content_matched/colab/fdg_input.csv`
(test texts + 236 non-test human emails used only for the threshold; the row count is printed).
*Optional:* `control_texts.csv` with one column `text`: modern (post-2021) human-written
workplace-style texts NOT from Enron, for the contamination check (cell 8). If absent, that part
is skipped and reported as skipped.

**Download back** (cell 9): `{out}` and `contamination_{tag}.csv` → save both in
`experiments/content_matched/colab/`.

Runtime → Change runtime type → **GPU (T4 is enough)**, then Runtime → Run all.

Per text, both the original `text` and the ASCII-normalised `text_norm` (typographic quotes,
narrow no-break spaces, non-breaking hyphens, dashes → ASCII) are scored, to measure how much
non-ASCII typography moves the score. Criterion: d(x) = (Σ log p(xₜ|x<ₜ) − Σ μₜ) / √(Σ σ²ₜ),
higher = more machine-like; texts truncated to 512 tokens. Also stored: mean per-token
log-likelihood (`mean_ll`, nats), used by the contamination check, and mean log-rank
(`log_rank`: mean over tokens of log(rank of the observed token), rank 1 = the model's top choice;
lower = more machine-like), a zero-shot baseline (Mitchell et al. 2023 / Gehrmann et al. 2019).
v3 also scores the temperature-ablation texts (`gpt_oss_20b_t07`). No threshold is set here; the
local analysis uses the 95th percentile of the `calib_human` rows (5% FPR).
"""),
        code("""
# 1. GPU check
import torch, subprocess
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> GPU, then rerun."
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
"""),
        code("""
# 2. Dependencies (torch is preinstalled on Colab)
!pip -q install "transformers>=4.41" accelerate safetensors pandas
"""),
        code("""
# 3. Input file (upload fdg_input.csv; skipped if already in /content)
import os
if not os.path.exists("fdg_input.csv"):
    from google.colab import files
    up = files.upload()
    assert "fdg_input.csv" in up, f"expected fdg_input.csv, got {list(up)}"
import pandas as pd, hashlib
df = pd.read_csv("fdg_input.csv")
need = {"id", "generator", "level", "label", "text", "role", "sha1", "text_norm", "sha1_norm"}
assert need <= set(df.columns), f"missing columns {need - set(df.columns)} -- use the current fdg_input.csv"
assert df.id.is_unique
sha = lambda s: hashlib.sha1(str(s).encode("utf-8")).hexdigest()
for col, h in (("text", "sha1"), ("text_norm", "sha1_norm")):
    bad = (df[col].map(sha) != df[h]).sum()
    assert bad == 0, f"{bad} rows of {col} changed in transit -- re-upload the original file"
print(len(df), "rows"); print(df.groupby(["role", "generator"]).size().to_string())
"""),
        code(f"""
# 4. Load the model ({dtype_rule})
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers
MODEL, MAX_TOKENS = "{model}", 512
gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
{load_kwargs}
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, **extra).to("cuda").eval()
torch.manual_seed(42)
print(f"loaded {{MODEL}} in {{dname}} on {{torch.cuda.get_device_name(0)}} ({{gpu_gb:.1f}} GB)")
"""),
        code("""
# 5. Fast-DetectGPT analytic criterion + mean per-token log-likelihood
@torch.no_grad()
def criterion(text):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS).input_ids.to("cuda")
    if ids.shape[1] < 3:
        return float("nan"), float("nan"), int(ids.shape[1]), float("nan")
    logits = model(ids).logits[:, :-1].float()          # log-probs computed in fp32
    labels = ids[:, 1:]
    lp = torch.log_softmax(logits, dim=-1)
    p = lp.exp()
    ll = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    mu = (p * lp).sum(-1)
    var = (p * lp.pow(2)).sum(-1) - mu.pow(2)
    rank = (lp > ll.unsqueeze(-1)).sum(-1).float() + 1   # 1 = observed token was the top choice
    return (float((ll.sum() - mu.sum()) / var.sum().sqrt()), float(ll.mean()), int(ids.shape[1]),
            float(rank.log().mean()))

smoke = criterion("The quarterly report is attached. Please review it by Friday and send comments.")
print("smoke test (score, mean_ll, n_tokens, log_rank):", smoke)
import math
assert all(math.isfinite(v) for v in (smoke[0], smoke[1], smoke[3])), (
    "NaN/inf on a normal sentence -- numerical overflow in this dtype; do NOT use these scores. "
    "Switch to a GPU with more memory (fp32) or bf16 support.")
"""),
        code(f"""
# 6. Score original + normalised text (checkpoint every 100 rows; rerunning this cell resumes)
import time
OUT = "{out}"
done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["id"])
todo = df[~df.id.isin(set(done.id))]
meta = {{"model": MODEL, "dtype": dname, "max_tokens": MAX_TOKENS, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "transformers": transformers.__version__}}
rows, t0 = [], time.time()
for i, r in enumerate(todo.itertuples(), 1):
    s, mll, n, lr = criterion(str(r.text))
    if r.text_norm == r.text:
        sn, mlln, nn, lrn = s, mll, n, lr
    else:
        sn, mlln, nn, lrn = criterion(str(r.text_norm))
    rows.append({{"id": r.id, "sha1": r.sha1, "score": s, "mean_ll": mll, "n_tokens": n, "log_rank": lr,
                 "sha1_norm": r.sha1_norm, "score_norm": sn, "mean_ll_norm": mlln, "n_tokens_norm": nn,
                 "log_rank_norm": lrn, **meta}})
    if i % 100 == 0 or i == len(todo):
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); rows = []
        done.to_csv(OUT, index=False)
        print(f"{{i}}/{{len(todo)}}  {{(time.time() - t0) / i:.3f}}s/text")
print("scored:", len(done), "of", len(df))
"""),
        code("""
# 7. Sanity checks + quick look (official analysis is done locally)
from sklearn.metrics import roc_auc_score
res = df.merge(pd.read_csv(OUT)[["id", "score", "score_norm", "mean_ll", "n_tokens"]], on="id")
assert len(res) == len(df), "some rows were not scored -- rerun cell 6"
print("NaN scores:", res.score.isna().sum(), "(only texts with < 3 tokens may be NaN)")
assert not res[res.n_tokens >= 3].score.isna().any(), "NaN on a normal-length text -- numerical problem, do not use"
hum = res[(res.role == "test") & (res.label == 0)]
for col in ("score", "score_norm"):
    print(f"\\nAUROC vs the 60 human test emails ({col}):")
    t = res[(res.role == "test") & (res.label == 1)].dropna(subset=[col])
    print(t.groupby(["generator", "level"]).apply(
        lambda d: roc_auc_score([1] * len(d) + [0] * len(hum), list(d[col]) + list(hum[col]))).unstack().round(3))
"""),
        code(f"""
# 8. Contamination check: mean per-token log-likelihood of our 296 Enron human emails vs
#    (a) an optional modern non-Enron human control (control_texts.csv, column `text`), and
#    (b) the AI-generated texts (same emails' content, written in 2026).
#    A scorer that saw Enron in training (GPT-Neo: the Pile includes the Enron Emails corpus)
#    should assign the Enron emails unusually HIGH likelihood relative to comparable human text.
import numpy as np
r = res.copy()
r["group"] = np.where(r.label == 0, f"enron_human (n={{int((r.label == 0).sum())}})", r.generator + " / " + r.level)
rows = [{{"group": g, "n": len(d), "mean_ll": d.mean_ll.mean(), "sd": d.mean_ll.std()}}
        for g, d in r.dropna(subset=["mean_ll"]).groupby("group")]
if os.path.exists("control_texts.csv"):
    ctrl = pd.read_csv("control_texts.csv").text.astype(str)
    cll = [criterion(t)[1] for t in ctrl]
    cll = [v for v in cll if np.isfinite(v)]
    rows.append({{"group": f"modern_control (n={{len(cll)}})", "n": len(cll), "mean_ll": float(np.mean(cll)),
                 "sd": float(np.std(cll, ddof=1)) if len(cll) > 1 else float("nan")}})
    control_status = "control_texts.csv used"
else:
    control_status = "SKIPPED: no control_texts.csv uploaded"
cont = pd.DataFrame(rows).sort_values("mean_ll", ascending=False)
enron = cont[cont.group.str.startswith("enron")].mean_ll.iloc[0]
cont["gap_enron_minus_group"] = enron - cont.mean_ll
cont["model"], cont["control_status"] = MODEL, control_status
cont.to_csv("contamination_{tag}.csv", index=False)
print("modern control:", control_status)
print(cont[["group", "n", "mean_ll", "sd", "gap_enron_minus_group"]].round(3).to_string(index=False))
print("\\nRead: gap > 0 means the Enron emails are MORE likely under this model than that group.")
"""),
        code(f"""
# 9. Download results -> save both in experiments/content_matched/colab/
from google.colab import files
files.download(OUT)
files.download("contamination_{tag}.csv")
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


NEO = build(
    "EleutherAI/gpt-neo-2.7B", "gpt-neo-2.7B_v3",
    "fp32 on GPUs with >= 14 GB, since GPT-Neo is known to give NaN/inf in fp16; else bf16",
    "This is **v3**: v1/v2 are already merged; v3 adds the log-rank baseline and the "
    "temperature-ablation texts, and its scores must reproduce v2 on the shared rows (checked locally). GPT-Neo was trained on the Pile (Gao et al., 2020), which "
    "includes the Enron Emails corpus, so it is the suspected-contaminated scorer.",
    '''if gpu_gb >= 14:
    dtype, dname = torch.float32, "fp32"
elif torch.cuda.is_bf16_supported():
    dtype, dname = torch.bfloat16, "bf16"
else:
    raise SystemExit(f"GPU has {gpu_gb:.1f} GB and no bf16 support -- choose a larger GPU runtime.")
extra = {}''')

PHI = build(
    "microsoft/Phi-3-mini-4k-instruct", "phi-3-mini-4k_v3",
    "fp16, sized for a T4: 3.8B params = about 7.6 GB",
    "Phi-3-mini (3.8B) is a newer model whose training data (filtered public web + synthetic data) is "
    "not documented to include the Pile or the Enron corpus -- the comparison scorer for the "
    "contamination question (not verified to be Enron-free). **v3**: adds the log-rank baseline and the "
    "temperature-ablation texts; must reproduce `fdg_scores_phi-3-mini-4k.csv` on the shared rows. Raw text is scored without a chat "
    "template, as Fast-DetectGPT requires. fp16 is checked for NaN/inf by the smoke test in cell 5.",
    '''dtype, dname = torch.float16, "fp16"
extra = {"attn_implementation": "eager"}   # no flash-attn dependency on a T4''')

for name, nb in (("fast_detectgpt.ipynb", NEO), ("fast_detectgpt_phi3.ipynb", PHI)):
    (HERE / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", HERE / name)
