"""Phase 2: assemble the generation cache into one content-matched corpus + quality filter.

Inputs (read-only):
  cache/generations*.jsonl             main corpus records (train generators + held-out)
  cache/archive_*.jsonl                side-analysis records (e.g. gpt_oss_120b_default_effort);
                                       included with is_archive=True, never mixed into the main
                                       analysis unless a script asks for them explicitly
  ../../data/clean/own_corpus.csv      human emails (label 0) with their ORIGINAL paper split --
                                       the human text is taken from here so it is byte-identical
                                       to what the original detector saw.
  ../../data/raw/human_sampled.csv     word counts / subjects of the human emails

Output: data/clean/content_matched.csv, one row per text:
  text_id, text, label, generator, generator_label, involvement (human/polish/rewrite/scratch),
  prompt_id, source_id, split, held_out, is_archive, gen_params, words, len_ratio,
  quality_ok, quality_reason, triple_complete
and tables/quality_filter.csv (pass rates per generator x level).

Cleaning applied to AI text on top of 06_build_corpus.clean_ai() (already applied at generation):
  - strip a leading label line such as "Email:", "Internal Note:", "Email (grammar and clarity
    only):" -- a wrapper the model added, not email content. Left in, it would be a trivial
    detection cue (same reasoning as clean_ai's preamble removal). Count is reported.
  - same rules as root src/01_clean_data.py: strip whitespace, drop < 20 characters.

  - remove lines that consist ONLY of template placeholders, e.g. a "[Your Name]" /
    "[Your Title]" sign-off block. A real sender would fill these in before sending; dropping
    every such sample would bias the corpus against formal-register outputs. (Refined
    2026-12-12 after inspecting the matches, BEFORE any detector was run -- see
    PROGRESS_LOG.txt.) Count is reported.

Quality filter (pre-declared here, before looking at detector results). A record FAILS if:
  - placeholder text such as [Your Name], [Recipient's Name], [Company] remains INSIDE the body
    after placeholder-only lines are removed (the model produced a template, not an email);
  - non-English: more than 2% of its letters are outside the Latin script (added 2026-12-12
    after the sanity-check samples showed an allam_7b rewrite written entirely in Arabic, which
    passed the original rules; this is a validity check -- the corpus is English emails -- not a
    threshold tuned on detector results);
  - fewer than 10 words;
  - length ratio vs. the source human email (words / source words) is outside
      polish  [0.5, 2.0]   (polish must stay close to the original)
      rewrite [0.33, 3.0]
      scratch [0.33, 3.0]  (scratch prompt asks for "roughly N words")
A generator PASSES the filter (eligible as a TRAINING generator) if its overall failure rate is
<= 15% and no single level fails > 25%. Applied to allam_7b in particular (dry run showed
"[Your Name]"-only outputs and 10x length overruns); the decision is logged in PROGRESS_LOG.txt.
triple_complete: the source has a quality_ok record at all 3 levels for that generator.

POST-HOC SENSITIVITY (added 2026-12-12 AFTER preliminary results were seen; NOT the main rule):
  quality_ok_strict / triple_complete_strict additionally require a polish length ratio within
  [0.67, 1.5] (allam_7b "polish" outputs were often full rewrites at ~1.7x). Reported side by
  side with the main analysis, clearly labelled post-hoc; the main analysis uses quality_ok.
"""
import sys, pathlib, re, json, unicodedata
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import config_exp as cx
from textnorm import normalize, non_ascii_chars

LEVELS = cx.INVOLVEMENT_LEVELS
STRICT_POLISH = (0.67, 1.5)   # post-hoc sensitivity bound, see docstring
RATIO_BOUNDS = {"polish": (0.5, 2.0), "rewrite": (0.33, 3.0), "scratch": (0.33, 3.0)}
MAX_FAIL_OVERALL, MAX_FAIL_LEVEL = 0.15, 0.25
PLACEHOLDER = re.compile(r"\[(your|recipient|name|company|date|insert|first name|last name)[^\]]*\]", re.I)
PLACEHOLDER_LINE = re.compile(r"^[ \t]*(?:[-,]?[ \t]*\[(?:your|recipient|name|company|date|insert|first name|last name)[^\]\n]*\][ \t,]*)+$",
                              re.I | re.M)
LABEL_LINE = re.compile(r"^\s*(email|internal note|note|rewritten email|corrected email)"
                        r"(\s*\([^)\n]*\))?\s*:\s*\n", re.I)


def read_cache(pattern, is_archive):
    rows = []
    for cf in sorted(cx.CACHE_DIR.glob(pattern)):
        for line in cf.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # partially-written last line of a file still being appended to
            r["is_archive"] = is_archive
            rows.append(r)
    return rows


def sampling_columns(ai):
    """temperature / top_p actually used per record. Explicitly sent values (gen_params, policy
    from 2026-12-12 ~20:40 PKT) are taken as is. Earlier records sent none: on Groq they are
    recorded as 1.0 / 1.0 = Groq's documented defaults (console.groq.com/docs/api-reference);
    on OpenRouter the upstream provider's default applied, which is not documented -> NaN."""
    temp, top, src = [], [], []
    for gp, model in zip(ai.get("gen_params"), ai.model):
        gp = gp if isinstance(gp, dict) else {}
        groq = not str(model).startswith("google/")
        if "temperature" in gp:
            temp.append(gp["temperature"]); top.append(gp.get("top_p", np.nan)); src.append("explicit (sent)")
        elif groq:
            temp.append(1.0); top.append(1.0); src.append("Groq documented default (not sent)")
        else:
            temp.append(np.nan); top.append(np.nan); src.append("OpenRouter upstream default (not sent, unknown)")
    return {"temperature": temp, "top_p": top, "sampling_source": src}


def non_latin_share(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(not ("LATIN" in unicodedata.name(c, "")) for c in letters) / len(letters)


def quality(text, level, src_words):
    words = len(text.split())
    ratio = words / max(src_words, 1)
    lo, hi = RATIO_BOUNDS[level]
    if non_latin_share(text) > 0.02:
        return False, "non_english", words, ratio
    if PLACEHOLDER.search(text):
        return False, "placeholder", words, ratio
    if words < 10:
        return False, "too_short", words, ratio
    if not lo <= ratio <= hi:
        return False, f"length_ratio_{'low' if ratio < lo else 'high'}", words, ratio
    return True, "", words, ratio


def typography_table(df):
    """Methods-section record of the typography normalisation: per corpus x generator, how many
    texts contained non-ASCII characters before normalisation, how many were changed, which
    characters, and what non-ASCII remains (non-Latin script, handled by the quality filter)."""
    own = pd.read_csv(cx.ROOT_DATA_CLEAN / "own_corpus.csv")
    own["generator"] = own.generator.fillna("human").where(own.label == 1, "human")
    frames = [("content_matched (this experiment)", df.assign(raw=df.text_raw.fillna(""))),
              ("own_corpus (original paper, detector training data)", own.assign(raw=own.text))]
    rows = []
    for corpus, d in frames:
        for g, x in d.groupby("generator"):
            before = x.raw.map(non_ascii_chars)
            after = x.raw.map(normalize).map(non_ascii_chars)
            chars = pd.Series([c for b in before for c in b if normalize(c) != c])
            rows.append({"corpus": corpus, "generator": g, "n_texts": len(x),
                         "n_with_non_ascii_before": int((before.str.len() > 0).sum()),
                         "share_with_non_ascii_before": float((before.str.len() > 0).mean()),
                         "n_texts_changed": int((x.raw != x.raw.map(normalize)).sum()),
                         "n_chars_mapped": int(len(chars)),
                         "top_mapped_chars": "; ".join(f"U+{ord(c):04X} x{n}" for c, n in chars.value_counts().head(5).items()),
                         "n_with_non_ascii_after": int((after.str.len() > 0).sum())})
    t = pd.DataFrame(rows)
    cx.TAB_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(cx.TAB_DIR / "typography_normalisation.csv", index=False)
    print("\ntypography normalisation (tables/typography_normalisation.csv):")
    print(t.drop(columns="top_mapped_chars").round(3).to_string(index=False))


def build():
    own = pd.read_csv(cx.ROOT_DATA_CLEAN / "own_corpus.csv")
    hum = own[own.label == 0][["text_id", "text", "split"]].copy()
    src_words = pd.read_csv(cx.REPO_ROOT / "data" / "raw" / "human_sampled.csv").set_index("text_id")["words"]

    recs = read_cache("generations*.jsonl", False) + read_cache("archive_*.jsonl", True)
    ai = pd.DataFrame(recs)
    # one record per key; if a key was ever generated twice, keep the latest
    ai = ai.sort_values("timestamp").drop_duplicates(
        ["source_id", "generator", "level", "prompt_id"], keep="last")
    n_label = ai.cleaned_text.str.match(LABEL_LINE).sum()
    ai["text"] = ai.cleaned_text.str.replace(LABEL_LINE, "", n=1, regex=True)
    n_ph_lines = ai.text.str.count(PLACEHOLDER_LINE).sum()
    n_ph_recs = ai.text.str.contains(PLACEHOLDER_LINE).sum()
    ai["text"] = (ai.text.str.replace(PLACEHOLDER_LINE, "", regex=True)
                         .str.replace(r"\n{3,}", "\n\n", regex=True).str.strip())
    # Typography normalisation (textnorm.py): `text` = normalised (MAIN analysis), `text_raw` =
    # before normalisation (SENSITIVITY analysis). Quality rules are evaluated on `text`; the
    # mapping changes no letters and no word boundaries, so verdicts are identical either way.
    ai["text_raw"] = ai.text
    ai["text"] = ai.text_raw.map(normalize)
    q = [quality(t, l, src_words[s]) for t, l, s in zip(ai.text, ai.level, ai.source_id)]
    ai["quality_ok"], ai["quality_reason"], ai["words"], ai["len_ratio"] = zip(*q)
    ai.loc[ai.text.str.len() < 20, ["quality_ok", "quality_reason"]] = (False, "under_20_chars")

    ai = ai.assign(
        text_id=lambda d: "cm_" + d.generator + "_" + d.level + "_" + d.source_id,
        label=1, involvement=ai.level,
        gen_params=ai.get("gen_params").map(lambda p: json.dumps(p if isinstance(p, dict) else {})),
        held_out=ai.get("held_out").fillna(False).astype(bool),
        **sampling_columns(ai),
        generator_label=ai.get("generator_label"))
    ok = ai[ai.quality_ok]
    complete = ok.groupby(["generator", "source_id"])["level"].nunique().eq(len(LEVELS))
    ai["triple_complete"] = [complete.get((g, s), False) for g, s in zip(ai.generator, ai.source_id)]
    lo, hi = STRICT_POLISH
    ai["quality_ok_strict"] = ai.quality_ok & ((ai.level != "polish") | ai.len_ratio.between(lo, hi))
    ok_s = ai[ai.quality_ok_strict]
    complete_s = ok_s.groupby(["generator", "source_id"])["level"].nunique().eq(len(LEVELS))
    ai["triple_complete_strict"] = [complete_s.get((g, s), False) for g, s in zip(ai.generator, ai.source_id)]

    hum = hum.assign(text_raw=hum.text, text=hum.text.map(normalize))   # no-op: AESLC is ASCII
    hum = hum.assign(source_id=hum.text_id, label=0, generator="human", generator_label="human",
                     involvement="human", prompt_id="", held_out=False, is_archive=False,
                     gen_params="{}", temperature=np.nan, top_p=np.nan, sampling_source="",
                     words=hum.text.str.split().str.len(), len_ratio=1.0,
                     quality_ok=True, quality_reason="", triple_complete=True,
                     quality_ok_strict=True, triple_complete_strict=True)
    cols = ["text_id", "text", "text_raw", "label", "generator", "generator_label", "involvement", "prompt_id",
            "source_id", "split", "held_out", "is_archive", "gen_params", "temperature", "top_p",
            "sampling_source", "words", "len_ratio",
            "quality_ok", "quality_reason", "triple_complete", "quality_ok_strict",
            "triple_complete_strict"]
    df = pd.concat([hum[cols], ai[cols]], ignore_index=True)
    cx.DATA_CLEAN.mkdir(parents=True, exist_ok=True)
    df.to_csv(cx.DATA_CLEAN / "content_matched.csv", index=False)
    typography_table(df)

    a = df[df.label == 1]
    qf = (a.assign(fail=~a.quality_ok)
           .groupby(["generator", "involvement"])
           .agg(n=("fail", "size"), n_fail=("fail", "sum"), fail_rate=("fail", "mean"),
                median_len_ratio=("len_ratio", "median"))
           .reset_index())
    reasons = (a[~a.quality_ok].groupby(["generator", "involvement"]).quality_reason
               .agg(lambda s: "; ".join(f"{k}={v}" for k, v in s.value_counts().items())))
    qf["fail_reasons"] = [reasons.get((g, l), "") for g, l in zip(qf.generator, qf.involvement)]
    cx.TAB_DIR.mkdir(parents=True, exist_ok=True)
    qf.to_csv(cx.TAB_DIR / "quality_filter.csv", index=False)

    verdict = {}
    for g, d in a.groupby("generator"):
        overall = 1 - d.quality_ok.mean()
        worst = (1 - d.groupby("involvement").quality_ok.mean()).max()
        verdict[g] = (overall, worst, overall <= MAX_FAIL_OVERALL and worst <= MAX_FAIL_LEVEL)

    print(f"leading label lines stripped: {n_label}")
    print(f"placeholder-only lines removed: {n_ph_lines} lines in {n_ph_recs} records")
    print(qf.round(3).to_string(index=False))
    print("\nfilter verdict (overall fail <= 15% and every level <= 25%):")
    for g, (o, w, p) in verdict.items():
        print(f"  {g}: overall fail {o:.1%}, worst level {w:.1%} -> {'PASS' if p else 'FAIL'}")
    print("\ncomplete quality-ok triples by generator x split:")
    t = a[a.triple_complete].groupby(["generator", "split"]).source_id.nunique().unstack(fill_value=0)
    print(t.to_string())
    return df, verdict


if __name__ == "__main__":
    build()
