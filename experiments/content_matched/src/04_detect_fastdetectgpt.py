"""SUPERSEDED (2026-12-12): Fast-DetectGPT is scored on a Colab GPU with gpt-neo-2.7B instead --
see colab/fast_detectgpt.ipynb (input colab/fdg_input.csv, output colab/fdg_scores_gpt-neo-2.7B.csv,
merged by 06_analysis.py). This local CPU script was stopped before scoring anything: only 3.1 GB
of RAM was free. Kept for reference; same criterion code as the notebook.

Phase 3b: Fast-DetectGPT zero-shot scoring (Bao et al., ICLR 2024), analytic version.

Criterion: for text tokens x_1..n, with the SAME model as sampling and scoring model,
  d(x) = (sum_t log p(x_t | x_<t) - sum_t mu_t) / sqrt(sum_t var_t)
where mu_t / var_t are the mean / variance of log p(X | x_<t) under the model's own predictive
distribution (the closed form of sampling discrepancy). Higher d => more machine-like.

Model: EleutherAI/gpt-neo-1.3B as both sampling and scoring model. The planned model was
gpt-neo-2.7B (the Fast-DetectGPT paper's standard white-box setting), but on 2026-12-12 only
3.1 GB of the machine's 16.9 GB RAM was free (2.7B needs ~11 GB in fp32) and estimated CPU
runtime exceeded 1 hour, so per the pre-agreed rule the smaller sibling was used (see
PROGRESS_LOG.txt). GPT-Neo is from a different family than every generator here (OpenAI gpt-oss,
Qwen, ALLaM, Gemma), so the scorer is not biased toward any one of them. CPU, texts truncated
to MAX_TOKENS tokens. dtype: fp32 if enough RAM is free at load time, else bfloat16 (logged);
every score row records the model and dtype, and cached scores are reused only for the same
model+dtype.

Threshold (no AI labels used): the 95th percentile of d over HUMAN emails NOT in the test set
(original train+val human emails) => target 5% false-positive rate. Calibration scores are
computed here as well.

Resumable cache: tables/scores_fastdetectgpt.csv keyed by sha1(text); only new texts are scored.
"""
import sys, pathlib, hashlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config_exp as cx

MODEL = "EleutherAI/gpt-neo-1.3B"
MODEL_DIR = cx.EXP_ROOT / "models" / "gpt-neo-1.3B"   # local copy (gitignored)
WEIGHTS_GB = 5.3                                      # fp32 safetensors size
MAX_TOKENS = 512
OUT = cx.TAB_DIR / "scores_fastdetectgpt.csv"


def sha(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


@torch.no_grad()
def criterion(text, tok, model):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS).input_ids
    if ids.shape[1] < 3:
        return float("nan"), ids.shape[1]
    logits = model(ids).logits[:, :-1].float()
    labels = ids[:, 1:]
    lp = torch.log_softmax(logits, dim=-1)
    p = lp.exp()
    ll = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    mu = (p * lp).sum(-1)
    var = (p * lp.pow(2)).sum(-1) - mu.pow(2)
    return float((ll.sum() - mu.sum()) / var.sum().sqrt()), int(ids.shape[1])


def main():
    torch.manual_seed(cx.SEED)
    torch.set_num_threads(max(1, (torch.get_num_threads())))
    cm = pd.read_csv(cx.DATA_CLEAN / "content_matched.csv")
    test = cm[(cm.split == "test") & cm.quality_ok][["text_id", "text"]].assign(role="test")
    own = pd.read_csv(cx.ROOT_DATA_CLEAN / "own_corpus.csv")
    calib = own[(own.label == 0) & (own.split != "test")][["text_id", "text"]].assign(role="calib_human")
    todo = pd.concat([calib, test], ignore_index=True)
    todo["sha"] = todo.text.map(sha)

    import psutil
    avail = psutil.virtual_memory().available / 1e9
    if avail > 1.4 * WEIGHTS_GB:
        dtype, dname = torch.float32, "fp32"
    elif avail > 0.7 * WEIGHTS_GB:
        dtype, dname = torch.bfloat16, "bf16"
    else:
        sys.exit(f"only {avail:.1f} GB RAM free; need > {0.7 * WEIGHTS_GB:.1f} GB even in bf16. "
                 "Close other programs and rerun.")
    print(f"RAM available {avail:.1f} GB -> {dname}")
    tag = f"{MODEL}|{dname}"
    allc = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["sha", "score", "n_tokens", "model_dtype"])
    done = allc[allc.model_dtype == tag]
    have = set(done.sha)
    new = todo[~todo.sha.isin(have)].drop_duplicates("sha")
    print(f"{len(todo)} texts needed, {len(new)} not yet scored")
    if len(new):
        print(f"loading {MODEL} (CPU, fp32) ...", flush=True)
        # A partially downloaded model.safetensors also "exists", so require the marker that is
        # written only after the download finished and its size matched the server's.
        if not (MODEL_DIR / ".download_complete").exists():
            sys.exit(f"{MODEL_DIR} incomplete: download model.safetensors there (resumable curl, "
                     f"see README) and create .download_complete after verifying its size.")
        src = MODEL_DIR
        tok = AutoTokenizer.from_pretrained(src)
        model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=dtype).eval()
        rows, t0 = [], time.time()
        for i, (h, text) in enumerate(zip(new.sha, new.text), 1):
            s, n = criterion(text, tok, model)
            rows.append({"sha": h, "score": s, "n_tokens": n, "model_dtype": tag})
            if i % 25 == 0 or i == len(new):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                allc = pd.concat([allc, pd.DataFrame(rows)], ignore_index=True); rows = []
                allc.to_csv(OUT, index=False)
                per = (time.time() - t0) / i
                print(f"  {i}/{len(new)} scored, {per:.2f}s/text, ETA {per * (len(new) - i) / 60:.0f} min", flush=True)
    m = todo.merge(done.drop_duplicates("sha"), on="sha", how="left")
    m["model_dtype"] = tag
    m[["text_id", "role", "sha", "score", "n_tokens", "model_dtype"]].to_csv(cx.TAB_DIR / "scores_fastdetectgpt_by_id.csv", index=False)
    thr = m[m.role == "calib_human"].score.quantile(0.95)
    print(f"threshold (95th pct of {int((m.role == 'calib_human').sum())} non-test human emails): {thr:.4f}")


if __name__ == "__main__":
    main()
