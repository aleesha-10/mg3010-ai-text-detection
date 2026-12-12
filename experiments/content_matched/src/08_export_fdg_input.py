"""Append newly generated TEST texts to colab/fdg_input.csv for Colab scoring, leaving every
existing row byte-identical (so earlier score files stay valid and v3 can be checked against v2).

Usage:  python src/08_export_fdg_input.py --generators gpt_oss_20b_t07

Rows: every test-split record of the named generators (quality failures included, as for the
earlier rows; the analysis filters by quality). Schema as before: `text` = un-normalised
(content_matched.csv text_raw), `text_norm` = ASCII-normalised (content_matched.csv text),
sha1 / sha1_norm over each. Refuses to run if an existing row no longer matches the corpus.
A copy of the previous file is kept as colab/fdg_input_before_<generators>.csv.
"""
import sys, pathlib, argparse, hashlib, shutil
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd

import config_exp as cx

sha = lambda t: hashlib.sha1(str(t).encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generators", nargs="+", required=True)
    a = ap.parse_args()
    path = cx.EXP_ROOT / "colab" / "fdg_input.csv"
    old = pd.read_csv(path)
    cm = pd.read_csv(cx.DATA_CLEAN / "content_matched.csv").set_index("text_id")
    t = old[old.role == "test"]
    assert (t.id.map(cm.text_raw.map(sha)) == t.sha1).all(), "existing rows no longer match the corpus"
    assert (t.id.map(cm.text.map(sha)) == t.sha1_norm).all(), "existing normalised rows no longer match"
    new = cm[(cm.split == "test") & cm.generator.isin(a.generators) & cm.text.notna()].reset_index()
    new = new[~new.text_id.isin(set(old.id))]
    if new.empty:
        print("nothing to add"); return
    rows = pd.DataFrame({"id": new.text_id, "generator": new.generator, "level": new.involvement,
                         "label": new.label, "text": new.text_raw, "role": "test",
                         "quality_ok": new.quality_ok, "source_id": new.source_id,
                         "sha1": new.text_raw.map(sha), "text_norm": new.text,
                         "sha1_norm": new.text.map(sha)})[old.columns]
    shutil.copy(path, path.with_name(f"fdg_input_before_{'_'.join(a.generators)}.csv"))
    out = pd.concat([old, rows], ignore_index=True)
    assert out.id.is_unique
    out.to_csv(path, index=False)
    print(f"added {len(rows)} rows ({rows.groupby('level').size().to_dict()}); fdg_input.csv now {len(out)} rows")


if __name__ == "__main__":
    main()
