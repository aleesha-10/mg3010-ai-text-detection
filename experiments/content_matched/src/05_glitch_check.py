"""Glitch check: surface corruption that AI outputs ADD relative to their source human email.

Motivated by a sanity-check sample (qwen3_27b polish, h0034): "tooperate", "If a Situation
Occurs", "NyISO", "[PHONE]" -> "[Phone Only-No Address Field]". A glitch counts ONLY if it is
not already present in the source human email (every check compares against the source).
Samples are NOT filtered on these flags (decision 2026-12-12) unless unreadable.

Per AI text, against its source email:
  fused_word   an output word that is the concatenation of two adjacent source words
               (e.g. "to operate" -> "tooperate") and does not itself occur in the source
  case_mangled casing changes not in the source, excluding sentence-initial words: any
               mixed-case form (e.g. "NyISO" for source "NYISO"), or >= 3 mid-sentence
               Title-cased words whose source form is different (random capitalisation, e.g.
               "If a Situation Occurs"); a single Title-cased word is treated as a legitimate
               proper-noun fix and not counted
  tag_mutated  the source contains a scrub tag ([EMAIL]/[PHONE]/[URL]) and the output contains a
               bracketed token that is not one of those tags verbatim
  any_glitch   any of the above
False-positive control (refined after a first pass flagged legitimate corrections such as
"re-start"->"restart", "e-mail"->"email", "new orleans"->"New Orleans", "SoCal"): a fused or
mixed-case form that occurs anywhere in the root corpora (own + external, all texts) is a real
word / stylisation and is not counted; Title-case counts only for words that are lowercase in
> 90% of their occurrences in those corpora (common words, not proper nouns).
Comparability: the checks need shared wording, so they are meaningful for polish (and partly
rewrite); for scratch (written from the subject only) they are reported for completeness, and
mostly cannot fire.
Output: tables/glitch_rates.csv (generator x level rates), tables/glitch_flags.csv (per text).
"""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd

import config_exp as cx

WORD = re.compile(r"[A-Za-z][A-Za-z']*")
SCRUB = {"[EMAIL]", "[PHONE]", "[URL]"}
BRACKET = re.compile(r"\[[^\]\n]{1,60}\]")
SENT_START = re.compile(r"(?:^|[.!?:]\s+|\n\s*)([A-Za-z][A-Za-z']*)")


def reference_vocab():
    """Word forms from the root corpora (own + external, all texts): a fused/mixed-case form that
    occurs there is a real word/stylisation (e.g. "restart", "email", "upside", "SoCal"), not a
    glitch. Also the share of each word's occurrences that are lowercase."""
    texts = pd.concat([pd.read_csv(cx.ROOT_DATA_CLEAN / f).text for f in ("own_corpus.csv", "external_corpus.csv")])
    forms, low, tot = set(), {}, {}
    for t in texts.astype(str):
        for w in WORD.findall(t):
            forms.add(w); k = w.lower()
            tot[k] = tot.get(k, 0) + 1; low[k] = low.get(k, 0) + w.islower()
    lower_share = {k: low[k] / tot[k] for k in tot}
    return forms, {f.lower() for f in forms}, lower_share


REF_FORMS, REF_LOWER, LOWER_SHARE = None, None, None


def checks(src, out):
    sw = WORD.findall(src)
    src_lower = {w.lower() for w in sw}
    src_forms = set(sw)
    pairs = {(a + b).lower() for a, b in zip(sw, sw[1:])}
    hyphen_joined = {(x + y).lower() for x, y in re.findall(r"([A-Za-z]+)-([A-Za-z]+)", src)}
    pairs -= hyphen_joined          # "re-start" -> "restart" is a correction, not a glitch
    ow = WORD.findall(out)
    starts = set(SENT_START.findall(out))
    fused = [w for w in ow if w.lower() in pairs and w.lower() not in src_lower and len(w) > 4
             and w.lower() not in REF_LOWER]                        # e.g. "tooperate"
    new_forms = [w for w in ow if w.lower() in src_lower and w not in src_forms and w not in starts]
    mixed = [w for w in new_forms if not w.islower() and not w.isupper()
             and not (w[0].isupper() and w[1:].islower()) and w not in REF_FORMS]   # e.g. "NyISO"
    titled = [w for w in new_forms if len(w) > 2 and w[0].isupper() and w[1:].islower()
              and LOWER_SHARE.get(w.lower(), 0) > 0.9]   # common words only, not proper nouns
    # one Title-cased word is usually a legitimate proper-noun fix ("new orleans" -> "New
    # Orleans"); >= 3 in one text is the random-capitalisation pattern ("If a Situation Occurs")
    mangled = sorted(set(mixed) | (set(titled) if len(set(titled)) >= 3 else set()))
    tag_mut = []
    if SCRUB & set(BRACKET.findall(src)):
        tag_mut = [b for b in BRACKET.findall(out) if b not in SCRUB and b not in src]
    return fused, mangled, tag_mut


def main():
    global REF_FORMS, REF_LOWER, LOWER_SHARE
    REF_FORMS, REF_LOWER, LOWER_SHARE = reference_vocab()
    cm = pd.read_csv(cx.DATA_CLEAN / "content_matched.csv")
    src = cm[cm.label == 0].set_index("source_id").text
    ai = cm[(cm.label == 1) & ~cm.is_archive].copy()
    rows = []
    for _, r in ai.iterrows():
        f, m, t = checks(src[r.source_id], r.text if isinstance(r.text, str) else "")
        rows.append({"text_id": r.text_id, "generator": r.generator, "involvement": r.involvement,
                     "split": r.split, "fused_word": bool(f), "case_mangled": bool(m),
                     "tag_mutated": bool(t), "examples": "; ".join((f + m + t)[:4])})
    fl = pd.DataFrame(rows)
    fl["any_glitch"] = fl[["fused_word", "case_mangled", "tag_mutated"]].any(axis=1)
    cx.TAB_DIR.mkdir(parents=True, exist_ok=True)
    fl.to_csv(cx.TAB_DIR / "glitch_flags.csv", index=False)
    rt = (fl.groupby(["generator", "involvement"])
            [["fused_word", "case_mangled", "tag_mutated", "any_glitch"]].mean()
            .join(fl.groupby(["generator", "involvement"]).size().rename("n")).reset_index())
    rt.to_csv(cx.TAB_DIR / "glitch_rates.csv", index=False)
    print(rt.round(3).to_string(index=False))
    for g in ["qwen3_27b", "gpt_oss_120b"]:
        ex = fl[(fl.generator == g) & (fl.involvement == "polish") & fl.any_glitch].head(6)
        print(f"\n{g} polish examples:"); print(ex[["text_id", "examples"]].to_string(index=False))


if __name__ == "__main__":
    main()
