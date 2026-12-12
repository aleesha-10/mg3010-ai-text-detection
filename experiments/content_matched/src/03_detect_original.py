"""Phase 3a: the ORIGINAL paper detector (TF-IDF + LogReg, root src/02_base_model.py settings),
scored on the content-matched TEST set.

Leakage control (see PROGRESS_LOG.txt, 2026-12-12 leakage check):
  The content-matched test sources are exactly the 60 human emails in the ORIGINAL test split,
  so no test HUMAN email was ever in the original detector's training data. But for 45 of those
  60 subjects, the original corpus's AI email written for the SAME subject (text_id
  ai_<gen>_<source>) is in the original train (35 rows) or val (10 rows) split -- and the new
  `scratch` neutral prompt is identical to the original generation prompt. Evaluating the
  published detector on the new test set would therefore leak subject/content.
  Fix: RETRAIN the original detector with the identical pipeline and settings
  (Featurizer(extended=False | True), LogisticRegression(max_iter=2000, random_state=seed),
  seeds SEED..SEED+4, original train split) but EXCLUDING every original row whose source
  subject is a content-matched test source. Primary detectors: "orig_base_noleak",
  "orig_extended_noleak". The as-published detector ("orig_base_published", trained on the full
  original train split) is scored too, for a side comparison only.

Decision rule = the model's own predict() (probability >= 0.5), as in the original paper.

Typography (textnorm.py, decision 2026-12-12): MAIN detectors are trained AND evaluated on
ASCII-normalised text -- the original corpus's training texts are normalised too (57-88% of its AI
emails contain typographic Unicode, 0% of its human emails do). SENSITIVITY detectors (suffix
"_raw") are trained and evaluated on the un-normalised text, i.e. exactly as before the decision.

Output: tables/scores_original.csv  (text_id, detector, seed, score, pred)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from sklearn.linear_model import LogisticRegression

import config_exp as cx
from features import Featurizer
from textnorm import normalize

SEEDS = [cx.SEED + i for i in range(5)]
LEXICON = cx.REPO_ROOT / "data" / "raw" / "emotion_lexicon.csv"


def main():
    own = pd.read_csv(cx.ROOT_DATA_CLEAN / "own_corpus.csv")
    own["source"] = own.text_id.str.extract(r"(h\d{4})$")[0]
    test_sources = set(own[(own.label == 0) & (own.split == "test")].text_id)
    tr_full = own[own.split == "train"]
    tr_noleak = tr_full[~tr_full.source.isin(test_sources)]
    print(f"original train rows: {len(tr_full)}; after excluding test-source subjects: "
          f"{len(tr_noleak)} (removed {len(tr_full) - len(tr_noleak)}: "
          f"{(tr_full.source.isin(test_sources) & (tr_full.label == 0)).sum()} human, "
          f"{(tr_full.source.isin(test_sources) & (tr_full.label == 1)).sum()} AI)")

    cm = pd.read_csv(cx.DATA_CLEAN / "content_matched.csv")
    te = cm[(cm.split == "test") & cm.quality_ok]
    lex = LEXICON if LEXICON.exists() else None
    detectors = [("orig_base_noleak", False, tr_noleak),
                 ("orig_extended_noleak", True, tr_noleak),
                 ("orig_base_published", False, tr_full)]
    variants = [("", lambda d: d.text.map(normalize), te.text),            # MAIN: normalised
                ("_raw", lambda d: d.text, te.text_raw)]                    # SENSITIVITY: raw
    rows = []
    for (name, extended, tr), (suffix, train_text, test_text) in (
            (d, v) for v in variants for d in detectors):
        name = name + suffix
        for s in SEEDS:
            f = Featurizer(extended, lex) if extended else Featurizer(False)
            clf = LogisticRegression(max_iter=2000, random_state=s).fit(f.fit_transform(train_text(tr)), tr.label)
            X = f.transform(test_text)
            rows.append(pd.DataFrame({"text_id": te.text_id.values, "detector": name, "seed": s,
                                      "score": clf.predict_proba(X)[:, 1], "pred": clf.predict(X)}))
        print(f"scored {len(te)} test texts with {name} x {len(SEEDS)} seeds")
    cx.TAB_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(cx.TAB_DIR / "scores_original.csv", index=False)


if __name__ == "__main__":
    main()
