"""Phase 2: generate content-matched, graded-involvement AI versions of each human email.

For every human email (source_id) and every generator, produce 3 versions:
  polish   - fix grammar/clarity only; wording, names and facts unchanged.
  rewrite  - rewrite freely in a given register; all facts/names/details kept.
  scratch  - write from the subject line alone, at the human email's length (as in the
             original src/06_build_corpus.py).

Prompt-style rotation: Phase 1 (00_mask_sanity_check.py) found that masking named entities and
Enron/domain terms does NOT lower ROC-AUC -- the detector rides on the AI generator's formulaic
business-email REGISTER (greeting + "please review by Friday" + sign-off), not on corpus
vocabulary. So prompt styles here vary register, not just ban greetings:
  neutral        "write a workplace email" -- the original, formal default.
  casual         a short, casual internal note as a busy employee would write it: no greeting,
                 no sign-off, no placeholders.
  match_example  match the tone/formality of a different human email, always drawn from the
                 TRAINING split (never a val/test email), given as a style exemplar.
`polish` is style-invariant by construction (it must keep the original wording), so it always
uses a single fixed instruction; style rotation applies to `rewrite` and `scratch` only, and is
assigned once per source_id (not per level) via a stable hash, so it's reproducible without being
the same for every email.

Provider-agnostic: reuses call()/post()/ENDPOINTS/scrub()/clean_ai() from src/06_build_corpus.py
(imported, not duplicated) -- the per-generator config below just names a (provider, model) pair,
so switching/adding a provider is a one-line config change.

Resumable: appends one JSON object per completed (source_id, generator, level, prompt_id) to
cache/generations.jsonl; on restart, already-completed keys are skipped. prompt_id is part of the
key (not just level) so that changing the style assignment logic later can never cause a stale
record under a different style to be silently treated as "done" for the new style, or vice versa.

Source order: test-split sources first, then val, then train (split taken from the root
own_corpus.csv, the same split the match_example exemplar pool is drawn from), so the evaluation
target (~60 test emails x 3 levels per generator) is reached first if free quotas run out.

Quota handling: if one generator's API errors out (e.g. daily quota hit), that generator is marked
exhausted and skipped for the rest of the run; the others continue. The run ends when every
generator is exhausted or done. Rerun the same command after the quota resets to resume.

Held-out generators (held_out=True) are TEST-ONLY: generated only for test-split sources, never
used for training -- their free quotas (~50-150 req/day) are too small for training data anyway.

Throttling: each generator waits at least its min_interval (default 2 s)
between its own calls. Each record stores the API's usage block and rate-limit headers; a CHECKPOINT
line (every --checkpoint-every calls and at stop) prints tokens used today per generator and, for
Groq, the estimated remaining of the 200K tokens/day cap (headers only expose requests/day and
tokens/minute, so tokens/day is summed from recorded usage).

Usage:
  python 01_generate_variants.py --dry-run 5      # prints outputs, writes to cache/dryrun_*.jsonl
  python 01_generate_variants.py                  # full run, writes to cache/generations.jsonl
  python 01_generate_variants.py --generators gpt_oss_120b qwen3_27b   # subset of generators
"""
import sys, pathlib, importlib
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # generated text can contain unicode
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, hashlib, json, os, time, urllib.request, urllib.error
import numpy as np
import pandas as pd
from dotenv import load_dotenv

import config_exp as cx

sys.path.insert(0, str(cx.REPO_ROOT / "src"))
bc = importlib.import_module("06_build_corpus")  # reuse call(), post(), ENDPOINTS, scrub(), clean_ai()

load_dotenv(cx.EXP_ROOT / ".env")

# Verified live via GET https://api.groq.com/openai/v1/models with the configured key (2026-12-12).
# No Meta Llama chat model is reachable with this key (only llama-prompt-guard-2-* safety
# classifiers, 512-token context, unusable for generation) -- see chat log for the full list.
# key_env: which .env variable holds that provider's key. held_out: test-only generator.
T10 = {"temperature": 1.0, "top_p": 1.0}   # = Groq documented defaults (console.groq.com/docs/api-reference)

GENERATORS = {
    # params: extra request-body fields, stored per record as "gen_params" (absent/{} = provider
    # default). gpt_oss_120b: reasoning_effort="low" from 2026-12-12 ~19:15 PKT onward -- earlier
    # gpt_oss_120b records used Groq's default effort (median ~514 completion tokens, ~80% hidden
    # reasoning, for ~71 visible words); "low" uses ~77. See PROGRESS_LOG.txt.
    # SAMPLING (policy from 2026-12-12 ~20:40 PKT, see PROGRESS_LOG.txt): every call explicitly
    # sends temperature and top_p, and they are stored in gen_params. Existing generators stay at
    # T=1.0 / top_p=1.0 = Groq's documented defaults, which earlier records used without sending
    # them, so old and new records are generated identically.
    "gpt_oss_120b": {"provider": "groq", "model": "openai/gpt-oss-120b", "key_env": "LLM_API_KEY",
                     "params": {"reasoning_effort": "low", **T10}},                            # OpenAI family
    "qwen3_27b":    {"provider": "groq", "model": "qwen/qwen3.8-27b",   "key_env": "LLM_API_KEY",
                     "params": dict(T10)},                                                     # Alibaba family
    "allam_7b":     {"provider": "groq", "model": "allam-2-7b",         "key_env": "LLM_API_KEY",
                     "params": dict(T10)},                                                     # SDAIA family (excluded)
    # mistral-small-latest was planned as a 4th training generator but DROPPED (2026-12-12):
    # Mistral's free API plan no longer exists (402 "You need a subscription"; pay-as-you-go only)
    # and this experiment has a $0 budget. See PROGRESS_LOG.txt.
    # Held-out, TEST-ONLY generators (free quotas ~50 and ~150 req/day). Run each on its own:
    # they take a seeded permutation of test sources and produce complete 3-level triples.
    "gemma4_31b":  {"provider": "openrouter", "model": "google/gemma-4-31b-it:free",
                    "key_env": "OPENROUTER_API_KEY", "held_out": True, "params": dict(T10),
                    "label": "unseen model, unseen family (Google)"},                       # Google family
    # gpt4o_mini via GitHub Models DROPPED (2026-12-12): models.github.ai answers every request
    # with a 200 text/plain "OK" stub; GitHub Models appears retired. See PROGRESS_LOG.txt.
    # Held-out, TEST-ONLY, label: "unseen model, same family (OpenAI)". Not a new-family test --
    # the Groq key has no chat model outside the training families (see PROGRESS_LOG.txt).
    # Own per-model Groq quota; reasoning_effort="low" to match gpt_oss_120b.
    "gpt_oss_20b": {"provider": "groq", "model": "openai/gpt-oss-20b", "key_env": "LLM_API_KEY",
                    "held_out": True, "params": {"reasoning_effort": "low", **T10},
                    "label": "unseen model, same family (OpenAI)"},
    # TEMPERATURE ABLATION (pre-registered 2026-12-12, PROGRESS_LOG.txt): same model, prompts and
    # 60 test emails x 3 levels as gpt_oss_20b, but T=0.7 / top_p=0.9. Test-only; NOT a held-out
    # generator in the generalisation analysis -- used only for the ablation comparison.
    "gpt_oss_20b_t07": {"provider": "groq", "model": "openai/gpt-oss-20b", "key_env": "LLM_API_KEY",
                        "held_out": True, "ablation": True,
                        "params": {"reasoning_effort": "low", "temperature": 0.7, "top_p": 0.9},
                        "label": "temperature ablation: gpt-oss-20b at T=0.7, top_p=0.9"},
}

# All OpenAI-compatible providers go through post_h() below instead of
# bc.post() because we need the response HEADERS (rate-limit state) and the usage block (token
# ledger) -- bc.post() returns only the JSON body. Retry semantics are copied from bc.post().
ENDPOINTS = dict(bc.ENDPOINTS)
GROQ_TPD = 200_000   # Groq free-tier tokens/day per model (not exposed in headers: those give
                     # requests/day and tokens/MINUTE only), so tokens/day is tracked from usage.


def post_h(url, key, body):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0",
                                  "Authorization": f"Bearer {key}"})
    for attempt in range(6):
        try:
            r = urllib.request.urlopen(req, timeout=120)
            hdr = {h.lower(): v for h, v in r.headers.items() if "ratelimit" in h.lower()}
            return json.load(r), hdr
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and attempt < 5:
                wait = e.headers.get("Retry-After")
                time.sleep(min(float(wait), 120) if wait and wait.replace(".", "").isdigit() else 10 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:300]}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                time.sleep(10); continue
            raise RuntimeError(f"Network error: {e}")


def call_gen(gen, key, prompt):
    """Returns (text, usage_dict, ratelimit_headers)."""
    r, hdr = post_h(ENDPOINTS[gen["provider"]], key,
                    {"model": gen["model"], "messages": [{"role": "user", "content": prompt}],
                     **gen.get("params", {})})
    text = r["choices"][0]["message"]["content"]
    if not text:
        raise RuntimeError(f"empty completion: {json.dumps(r)[:200]}")
    return text, r.get("usage") or {}, hdr


DAILY_QUOTA_MARKERS = ("per-day", "per day", "tokens per day", "requests per day", "(tpd)", "(rpd)",
                       "free-models-per-day", "daily")


def is_daily_quota(msg):
    m = msg.lower()
    return any(x in m for x in DAILY_QUOTA_MARKERS)


def token_ledger(cache_files, day):
    """Tokens used per MODEL on `day` (local PKT date), from recorded usage. Keyed by model, not
    generator name, because Groq's tokens/day cap is per model -- so archived records (e.g.
    cache/archive_gpt_oss_120b_default_effort.jsonl, which still consumed openai/gpt-oss-120b's
    quota) are counted too. Records without usage (run 1) are counted as calls only."""
    used, untracked = {}, {}
    files = sorted(set(list(cache_files) + sorted(cx.CACHE_DIR.glob("generations*.jsonl"))
                       + sorted(cx.CACHE_DIR.glob("archive_*.jsonl"))))
    for cf in files:
        for r in read_records(cf):
            if time.strftime("%Y-%m-%d", time.localtime(r["timestamp"])) != day:
                continue
            m = r["model"]
            if r.get("usage"):
                used[m] = used.get(m, 0) + int(r["usage"].get("total_tokens", 0))
            else:
                untracked[m] = untracked.get(m, 0) + 1
    return used, untracked


def checkpoint(cache_files, last_hdr, gens):
    day = time.strftime("%Y-%m-%d")
    used, untracked = token_ledger(cache_files, day)
    print(f"=== CHECKPOINT {time.strftime('%Y-%m-%d %H:%M')} PKT ===", flush=True)
    for g in gens:
        h = last_hdr.get(g, {})
        m = GENERATORS[g]["model"]
        line = (f"  {g}: tracked tokens today for {m}={used.get(m, 0)}"
                f" (+{untracked.get(m, 0)} calls before tracking)")
        if GENERATORS[g]["provider"] == "groq":
            line += f", est. remaining of {GROQ_TPD} TPD={GROQ_TPD - used.get(m, 0)} (upper bound)"
        if h:
            line += (f"; hdr remaining-requests={h.get('x-ratelimit-remaining-requests')}"
                     f"/{h.get('x-ratelimit-limit-requests')},"
                     f" remaining-tokens(per-min)={h.get('x-ratelimit-remaining-tokens')}")
        print(line, flush=True)


SPLIT_ORDER = {"test": 0, "val": 1, "train": 2}

STYLES = ["neutral", "casual", "match_example"]

POLISH_PROMPT = ("Here is an email. Fix grammar and clarity only -- do not change the wording, "
                  "names, or facts. Output only the corrected email body.\n\nEmail:\n{text}")

REWRITE_PROMPTS = {
    "neutral": ("Rewrite this email in a professional tone. Keep all facts, names and details "
                "exactly as given; you may change wording and structure freely. Output only the "
                "rewritten email body.\n\nEmail:\n{text}"),
    "casual": ("Rewrite this email as a short, casual internal note, the way a busy employee "
               "would jot it quickly. Keep all facts, names and details exactly as given. Do not "
               "use a greeting, a sign-off, or placeholders like [Name]. Output only the "
               "rewritten email body.\n\nEmail:\n{text}"),
    "match_example": ("Rewrite this email so it matches the tone and formality of the example "
                       "email below, while keeping all facts, names and details from the first "
                       "email exactly as given. Output only the rewritten email body, not the "
                       "example.\n\nEmail to rewrite:\n{text}\n\nExample of the target tone:\n"
                       "{exemplar}"),
}

SCRATCH_PROMPTS = {
    "neutral": ("Write a realistic workplace email about the following subject: \"{subject}\". "
                "Aim for roughly {words} words. Output only the email body text, with no subject "
                "line and no explanation."),
    "casual": ("Write a short, casual internal workplace note about the following subject, the "
               "way a busy employee would jot it quickly: \"{subject}\". Aim for roughly {words} "
               "words. Do not use a greeting, a sign-off, or placeholders like [Name]. Output "
               "only the email body text, no explanation."),
    "match_example": ("Write a realistic workplace email about the following subject: "
                       "\"{subject}\". Match the tone and formality of the example email below. "
                       "Aim for roughly {words} words. Output only the email body text, not the "
                       "example, no explanation.\n\nExample of the target tone:\n{exemplar}"),
}


def stable_style(source_id):
    h = int(hashlib.sha256(source_id.encode()).hexdigest(), 16)
    return STYLES[h % len(STYLES)]


def build_exemplar_map(human_sampled, own_clean):
    """One TRAIN-split human email id per source_id that uses the match_example style -- never
    the source_id's own text, never a val/test email. Deterministic given config_exp.SEED.
    Returns {source_id: exemplar_text_id}."""
    split_by_id = own_clean[own_clean.label == 0].set_index("text_id")["split"]
    train_pool = sorted(split_by_id[split_by_id == "train"].index.tolist())
    rng = np.random.default_rng(cx.SEED)
    out = {}
    for sid in sorted(human_sampled.text_id):
        if stable_style(sid) != "match_example":
            continue
        candidates = [c for c in train_pool if c != sid]
        out[sid] = rng.choice(candidates)
    return out


def build_prompt(level, prompt_id, human_text, subject, words, exemplar):
    if level == "polish":
        return POLISH_PROMPT.format(text=human_text)
    if level == "rewrite":
        return REWRITE_PROMPTS[prompt_id].format(text=human_text, exemplar=exemplar or "")
    return SCRATCH_PROMPTS[prompt_id].format(subject=subject, words=words, exemplar=exemplar or "")


def read_records(cf):
    """Yield complete JSON records; skip a partially-written last line (another process may be
    appending to this file right now)."""
    for line in cf.open(encoding="utf-8"):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def load_done(cache_files):
    done = set()
    for cf in cache_files:
        for r in read_records(cf):
            done.add((r["source_id"], r["generator"], r["level"], r["prompt_id"]))
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", type=int, default=0, help="limit to the first N human emails; writes to a separate dry-run cache")
    p.add_argument("--generators", nargs="+", choices=list(GENERATORS), default=list(GENERATORS))
    p.add_argument("--levels", nargs="+", choices=cx.INVOLVEMENT_LEVELS, default=cx.INVOLVEMENT_LEVELS)
    p.add_argument("--cache", default="generations.jsonl",
                   help="cache file name under cache/; use one file per concurrent process "
                        "(all cache/generations*.jsonl files count as 'done' and are read by the corpus build)")
    p.add_argument("--patient-minutes", type=float, default=0,
                   help="on a NON-daily error (e.g. upstream 429 on a shared free pool), wait 5 min and retry "
                        "the same item, for up to this many minutes in total, before marking the generator stopped")
    p.add_argument("--checkpoint-every", type=int, default=30)
    a = p.parse_args()

    keys = {g: os.environ.get(GENERATORS[g]["key_env"])
            for g in a.generators}
    missing = sorted({GENERATORS[g]["key_env"] for g, k in keys.items() if not k})
    assert not missing, f"Set {missing} in experiments/content_matched/.env first."
    all_keys = [k for k in set(keys.values()) if k]

    human = pd.read_csv(cx.REPO_ROOT / "data" / "raw" / "human_sampled.csv")
    own_clean = pd.read_csv(cx.ROOT_DATA_CLEAN / "own_corpus.csv")
    exemplar_id = build_exemplar_map(human, own_clean)              # source_id -> exemplar text_id
    text_by_id = human.set_index("text_id")["text"]
    exemplar_text = {sid: text_by_id[eid] for sid, eid in exemplar_id.items()}
    split_of = own_clean[own_clean.label == 0].set_index("text_id")["split"]
    human = human.assign(split=human.text_id.map(split_of))
    assert human.split.notna().all(), "every human_sampled email must have a split in own_corpus.csv"

    held = [bool(GENERATORS[g].get("held_out")) for g in a.generators]
    assert all(held) or not any(held), "run held-out generators in their own process (different source order)"
    cx.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        human = human.iloc[: a.dry_run]
        cache_path = cx.CACHE_DIR / "dryrun_generations.jsonl"
        cache_files = [cache_path] if cache_path.exists() else []
    else:
        if all(held):
            # Held-out: TEST sources only, in a fixed seeded permutation, so each day's partial
            # coverage is a random (not id-ordered) subset and the next day continues the same order.
            test = human[human.split == "test"].sort_values("text_id")
            perm = np.random.default_rng(cx.SEED).permutation(len(test))
            human = test.iloc[perm]
        else:
            human = (human.assign(_o=human.split.map(SPLIT_ORDER))
                          .sort_values(["_o", "text_id"]).drop(columns="_o"))
        cache_path = cx.CACHE_DIR / a.cache
        cache_files = sorted(cx.CACHE_DIR.glob("generations*.jsonl"))
        if cache_path not in cache_files:
            cache_path.touch(); cache_files.append(cache_path)

    done = load_done(cache_files)
    last_hdr, last_call, ncalls = {}, {}, 0
    exhausted = {}
    total = len(human) * len(a.generators) * len(a.levels)
    n = 0
    with cache_path.open("a", encoding="utf-8") as f:
        for _, r in human.iterrows():
            style = stable_style(r.text_id)
            exemplar = exemplar_text.get(r.text_id)
            for level in a.levels:
                prompt_id = "neutral" if level == "polish" else style
                prompt = build_prompt(level, prompt_id, r.text, r.subject, int(r.words), exemplar)
                for gname in a.generators:
                    n += 1
                    gen = GENERATORS[gname]
                    if gname in exhausted or (gen.get("held_out") and r.split != "test"):
                        continue
                    key_tuple = (r.text_id, gname, level, prompt_id)
                    if key_tuple in done:
                        continue
                    waited = 0.0
                    while True:
                        gap = gen.get("min_interval", 2.0) - (time.time() - last_call.get(gname, 0))
                        if gap > 0:
                            time.sleep(gap)
                        last_call[gname] = time.time()
                        try:
                            raw, usage, hdr = call_gen(gen, keys[gname], prompt)
                            break
                        except (RuntimeError, KeyError, IndexError) as e:
                            msg = str(e)
                            for k in all_keys:
                                msg = msg.replace(k, "***REDACTED***")
                            if not is_daily_quota(msg) and waited + 5 <= a.patient_minutes:
                                print(f"  {gname} transient error, waiting 5 min ({waited:.0f}/{a.patient_minutes:.0f} used): {msg[:150]}", flush=True)
                                time.sleep(300); waited += 5
                                continue
                            raw = None
                            break
                    if raw is None:
                        exhausted[gname] = msg
                        print(f"GENERATOR STOPPED: {gname} at {key_tuple}: {msg}", flush=True)
                        checkpoint(cache_files, last_hdr, a.generators)
                        if len(exhausted) == len(a.generators):
                            break
                        continue
                    last_hdr[gname] = hdr
                    cleaned = bc.clean_ai(raw)
                    rec = {"source_id": r.text_id, "split": r.split, "generator": gname,
                           "model": gen["model"], "provider": gen["provider"],
                           "gen_params": gen.get("params", {}),
                           "generator_label": gen.get("label"),
                           "held_out": bool(gen.get("held_out")), "level": level,
                           "prompt_id": prompt_id,
                           "exemplar_id": exemplar_id.get(r.text_id) if prompt_id == "match_example" else None,
                           "raw_text": raw, "cleaned_text": cleaned, "usage": usage,
                           "ratelimit": hdr, "timestamp": time.time()}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(f"[{n}/{total}] {r.split} {r.text_id} {gname} {level} ({prompt_id})", flush=True)
                    ncalls += 1
                    if ncalls % a.checkpoint_every == 0:
                        checkpoint(cache_files, last_hdr, a.generators)
                    if a.dry_run:
                        print("----- cleaned output -----")
                        print(cleaned)
                        print("---------------------------")
                if len(exhausted) == len(a.generators):
                    break
            if len(exhausted) == len(a.generators):
                break
    checkpoint(cache_files, last_hdr, a.generators)
    for g, m in exhausted.items():
        print(f"EXHAUSTED {g}: {m}")
    print(f"finished pass. cache: {cache_path}; rerun the same command to resume anything missing.")


if __name__ == "__main__":
    main()
