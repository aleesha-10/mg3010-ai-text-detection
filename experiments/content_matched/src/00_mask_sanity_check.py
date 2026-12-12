"""Phase 1 sanity check (no API calls). Does the base TF-IDF detector's near-perfect ROC-AUC
survive once corpus-era / entity cues are masked out of the EXISTING own_corpus.csv?

Masking, applied to a copy of the text (original own_corpus.csv under the repo root is never
touched):
  1. Scrub-artefact tags: "[EMAIL]"/"[PHONE]"/"[URL]" were inserted by 06_build_corpus.py's
     scrub() only into the human half of the corpus (confirmed: 0 occurrences in AI text) -- their
     mere presence is a corpus-prep artefact, not an authorship signal, so they're stripped outright.
  2. spaCy en_core_web_sm NER: PERSON / ORG / GPE / DATE spans -> <PERSON>/<ORG>/<GPE>/<DATE>.
  3. A small hand-built gazetteer of Enron/energy-trading terms (derived from
     tables/top_features.csv's human-side weights plus a frequency scan of the human emails:
     enron, gas, isda, mmbtu, trammo/trammochem/transammonia, pipeline, counterparty, nymex,
     henry hub, hpl, ena, houston, deal, trading, power, energy) -> <DOMAIN>, case-insensitive.
  4. A bare 4-digit year regex (1990-2026) -> <YEAR>, as a safety net for anything spaCy's DATE
     entity missed.

Refits the SAME base model (Featurizer(extended=False) + LogisticRegression, same 5 seeds and
fixed split as 02_base_model.py) on original vs. masked text, and reruns 08_top_features.py's
weight-extraction logic on the masked corpus. Writes:
  tables/mask_sanity.csv              before/after metrics, per seed and averaged
  tables/mask_sanity_top_features.csv top 20 |weight| features after masking
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import re
import numpy as np
import pandas as pd
import spacy
from sklearn.linear_model import LogisticRegression

import config_exp as cx
from features import Featurizer
from stats_utils import metrics

SEEDS = [cx.SEED + i for i in range(5)]

SCRUB_TAGS = re.compile(r"\[(EMAIL|PHONE|URL)\]")

DOMAIN_TERMS = [
    "enron", "gas", "isda", "mmbtu", "trammochem", "trammo", "transammonia",
    "pipeline", "counterparty", "nymex", "henry hub", "hpl", "ena",
    "houston", "deal", "trading", "power", "energy",
]
DOMAIN_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in DOMAIN_TERMS) + r")\b", re.I)
YEAR_RE = re.compile(r"\b(19[9]\d|20[0-2]\d)\b")

NER_LABELS = {"PERSON": "<PERSON>", "ORG": "<ORG>", "GPE": "<GPE>", "DATE": "<DATE>"}


def mask_texts(texts, nlp, strip=False):
    """strip=False: replace entity/domain spans with a <TAG> placeholder (preserves the fact
    that *something* was there). strip=True: delete the span outright, leaving no token at all --
    isolates whether entity *presence/density* alone (independent of identity) is still a cue."""
    texts = [SCRUB_TAGS.sub("", t) for t in texts]
    tag = (lambda label: "") if strip else (lambda label: NER_LABELS[label])
    masked = []
    for doc in nlp.pipe(texts, batch_size=64):
        out, last = [], 0
        for ent in doc.ents:
            if ent.label_ in NER_LABELS:
                out.append(doc.text[last:ent.start_char])
                out.append(tag(ent.label_))
                last = ent.end_char
        out.append(doc.text[last:])
        masked.append("".join(out))
    repl = "" if strip else "<DOMAIN>"
    masked = [DOMAIN_RE.sub(repl, t) for t in masked]
    repl = "" if strip else "<YEAR>"
    masked = [YEAR_RE.sub(repl, t) for t in masked]
    if strip:
        masked = [re.sub(r"\s+", " ", t).strip() for t in masked]
    return masked


def fit_eval(tr_text, tr_label, te_text, te_label, seed):
    f = Featurizer(extended=False)
    Xtr = f.fit_transform(tr_text)
    clf = LogisticRegression(max_iter=2000, random_state=seed).fit(Xtr, tr_label)
    Xte = f.transform(te_text)
    p, s = clf.predict(Xte), clf.predict_proba(Xte)[:, 1]
    return metrics(te_label, p, s)


def top_features(tr_text, tr_label, seed):
    f = Featurizer(extended=False)
    Xtr = f.fit_transform(tr_text)
    clf = LogisticRegression(max_iter=2000, random_state=seed).fit(Xtr, tr_label)
    names = np.array(f.tfidf.get_feature_names_out())
    w = clf.coef_[0]
    o = np.argsort(w)
    return pd.concat([
        pd.DataFrame({"direction": "human", "feature": names[o[:10]], "weight": w[o[:10]]}),
        pd.DataFrame({"direction": "AI", "feature": names[o[::-1][:10]], "weight": w[o[::-1][:10]]}),
    ])


def main():
    own = pd.read_csv(cx.ROOT_DATA_CLEAN / "own_corpus.csv")
    tr, te = own[own.split == "train"], own[own.split == "test"]

    print("Loading spaCy en_core_web_sm ...")
    nlp = spacy.load("en_core_web_sm", disable=["tagger", "parser", "lemmatizer", "attribute_ruler"])

    print(f"Masking {len(own)} texts (tagged variant) ...")
    own = own.assign(text_masked=mask_texts(own.text.tolist(), nlp, strip=False))
    print(f"Masking {len(own)} texts (stripped variant) ...")
    own = own.assign(text_stripped=mask_texts(own.text.tolist(), nlp, strip=True))
    tr_m, te_m = own[own.split == "train"], own[own.split == "test"]

    variants = {
        "original": (tr.text, te.text),
        "masked_tagged": (tr_m.text_masked, te_m.text_masked),
        "masked_stripped": (tr_m.text_stripped, te_m.text_stripped),
    }
    rows = []
    for name, (tr_text, te_text) in variants.items():
        for s in SEEDS:
            rows.append({"variant": name, "seed": s,
                         **fit_eval(tr_text, tr.label, te_text, te.label, s)})
    res = pd.DataFrame(rows)
    cx.TAB_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(cx.TAB_DIR / "mask_sanity.csv", index=False)

    summary = res.groupby("variant")[["accuracy", "f1", "roc_auc"]].agg(["mean", "std"]).round(4)
    print("\nBase model, own held-out test set -- original vs. masked (mean +/- SD over 5 seeds):")
    print(summary.reindex(["original", "masked_tagged", "masked_stripped"]).to_string())

    for name, (tr_text, _) in variants.items():
        tf = top_features(tr_text, tr.label, cx.SEED)
        tf.to_csv(cx.TAB_DIR / f"mask_sanity_top_features_{name}.csv", index=False)
        if name == "masked_tagged":
            print("\nTop 20 |weight| features after masking (tagged placeholders):")
            print(tf.round(3).to_string(index=False))
        if name == "masked_stripped":
            print("\nTop 20 |weight| features after masking (entities/domain terms deleted outright):")
            print(tf.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
