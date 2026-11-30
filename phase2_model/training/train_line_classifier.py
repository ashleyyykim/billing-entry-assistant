"""Train line classifiers on real lines labeled with label_rules.md, compare them, and score them on gold.

  python training/train_line_classifier.py

Training data: data/outputs/llm_labels/to_label/train_batch_*.csv + train_labels_*.jsonl (sample_lines.py and the
labeler), with train_relabel.jsonl overriding lines relabeled after a rule change. Gold is never trained on.

Models (each predicts VAGUE, MISSING_SUBJECT, MISSING_PARTICIPANT, CLERICAL, JUNK; a line is a problem if any is >= 0.5):
  tfidf_lr        TF-IDF words + characters, logistic regression (the app's current model type)
  emb_lr          sentence embeddings (all-MiniLM-L6-v2), logistic regression
  emb_lgbm        LightGBM on embeddings + hours and length features
  tfidf_emb_lr    the average of tfidf_lr and emb_lr
Each is also scored "+ rules": pipeline/rule_flags.py adds JUNK (travel, expenses) and CLERICAL (filing, scheduling).

Scores
  cv      5-fold cross-validation on the training lines (folds by entry): agreement with the labeler
  gold    gold single entries (one task; gold's label is that task's label): the test half, and all of gold.
          The current classifier (models/) is scored on the same lines.

Saves tfidf_emb_lr to data/outputs/llm_labels/model/classifier.joblib. models/ is not touched.
"""
import glob
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
from rule_flags import rule_flags  # noqa: E402

LL = os.path.join(ROOT, "data", "outputs", "llm_labels")
FLAGS = ["VAGUE", "MISSING_SUBJECT", "MISSING_PARTICIPANT", "CLERICAL", "JUNK"]
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
GOLD_PROBLEM_OK = ["GOOD", "SPECIFIC"]


def read_jsonl(paths):
    return pd.DataFrame([json.loads(l) for p in paths for l in open(p, encoding="utf-8") if l.strip()])


def load_training(relabel=True):
    X = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(LL, "to_label", "train_batch_*.csv")))])
    lab = read_jsonl(sorted(glob.glob(os.path.join(LL, "train_labels_*.jsonl"))))
    rl = os.path.join(LL, "train_relabel.jsonl")
    if relabel and os.path.exists(rl):
        new = read_jsonl([rl]).set_index(["entry_id", "line_no"])
        lab = lab.set_index(["entry_id", "line_no"])
        lab.update(new[["labels", "reason"]])
        lab = lab.reset_index()
    D = X.merge(lab, on=["entry_id", "line_no"], how="inner")
    D["hours"] = pd.to_numeric(D.hours, errors="coerce")
    return D.reset_index(drop=True)


def load_gold():
    L = pd.read_csv(os.path.join(LL, "to_label", "gold_lines.csv"))
    k = pd.read_csv(os.path.join(LL, "gold_key.csv")).set_index("entry_id")
    k["block_billed"] = pd.read_csv(os.path.join(ROOT, "data", "raw", "label_sample_labeled_gold.csv")).set_index("sample_id").block_billed
    n = L.groupby("entry_id").size()
    single = k[(k.quality_label != "DENSE_SHORTHAND") & (k.block_billed != "Y") & (n.reindex(k.index) == 1)]
    G = L[L.entry_id.isin(single.index)].merge(single[["quality_label", "half"]], left_on="entry_id", right_index=True)
    G["y"] = ~G.quality_label.isin(GOLD_PROBLEM_OK)
    G["hours"] = pd.to_numeric(G.hours, errors="coerce")
    return G.reset_index(drop=True)


def feats(df):
    t = df.line_expanded.astype(str)
    w = t.str.split().str.len()
    return np.c_[np.log1p(df.hours.fillna(-1).clip(lower=0)), df.hours.isna(), np.log1p(w), t.str.count(r"\d") / t.str.len().clip(lower=1),
                 t.map(lambda s: sum(c.isupper() for c in s) / max(1, sum(c.isalpha() for c in s))), df.n_lines]


def tfidf():
    return FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                         ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True))])


class TfidfLR:
    def fit(self, D, Y, E=None):
        self.vec = tfidf(); self.clf = OneVsRestClassifier(LogisticRegression(C=4, class_weight="balanced", max_iter=3000))
        self.clf.fit(self.vec.fit_transform(D.line_expanded), Y); return self
    def proba(self, D, E=None):
        return self.clf.predict_proba(self.vec.transform(D.line_expanded))


class EmbLR:
    def fit(self, D, Y, E):
        self.clf = OneVsRestClassifier(LogisticRegression(C=1, class_weight="balanced", max_iter=3000)).fit(E, Y); return self
    def proba(self, D, E):
        return self.clf.predict_proba(E)


class EmbLGBM:
    def fit(self, D, Y, E):
        from lightgbm import LGBMClassifier
        Z = np.c_[E, feats(D)]; self.sc = StandardScaler().fit(Z)
        self.clf = OneVsRestClassifier(LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=15, min_child_samples=5,
                                                      class_weight="balanced", subsample=.8, colsample_bytree=.5, verbose=-1))
        self.clf.fit(self.sc.transform(Z), Y); return self
    def proba(self, D, E):
        return self.clf.predict_proba(self.sc.transform(np.c_[E, feats(D)]))


class Avg:
    def fit(self, D, Y, E):
        self.a, self.b = TfidfLR().fit(D, Y), EmbLR().fit(D, Y, E); return self
    def proba(self, D, E):
        return (self.a.proba(D) + self.b.proba(D, E)) / 2


MODELS = {"tfidf_lr": TfidfLR, "emb_lr": EmbLR, "emb_lgbm": EmbLGBM, "tfidf_emb_lr": Avg}


def prf(p, t):
    p, t = np.asarray(p, bool), np.asarray(t, bool)
    tp = (p & t).sum(); a, b = tp / max(p.sum(), 1), tp / max(t.sum(), 1)
    return a, b, 2 * a * b / max(a + b, 1e-9)


def fmt(p, t):
    a, b, f = prf(p, t)
    return f"P {a:.2f} R {b:.2f} F1 {f:.2f} good flagged {np.asarray(p, bool)[~np.asarray(t, bool)].mean():.0%}"


def main():
    D, G = load_training(), load_gold()
    Y = np.array([[f in L for f in FLAGS] for L in D.labels], int)
    print(f"training lines: {len(D)} | per flag {dict(zip(FLAGS, Y.sum(0).tolist()))} | OK {int((Y.sum(1) == 0).sum())}")
    print(f"gold single entries: {len(G)} ({(G.half == 'test').sum()} in the test half), {G.y.sum()} problems")

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(EMBEDDER)
    ED = enc.encode(list(D.line_expanded), normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    EG = enc.encode(list(G.line_expanded), normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    rules_d = D.line_expanded.map(rule_flags).map(bool).values
    rules_g = G.line_expanded.map(rule_flags).map(bool).values

    from review import Reviewer
    rv = Reviewer(os.path.join(ROOT, "models"), use_rewriter=False)
    cur = np.array([any(v >= .5 for v in q.values()) for q in rv.classify(list(G.line_expanded))])
    te = (G.half == "test").values
    print(f"\n{'model':22s} | {'cv: agreement with the labeler':46s} | {'gold test half single entries':40s} | all gold single entries")
    print(f"{'current':22s} | {'':46s} | {fmt(cur[te], G.y[te]):40s} | {fmt(cur, G.y)}")

    results, fitted = {}, {}
    for name, M in MODELS.items():
        P = np.zeros(Y.shape)
        for tr, va in GroupKFold(5).split(D, groups=D.entry_id.values):
            P[va] = M().fit(D.iloc[tr], Y[tr], ED[tr]).proba(D.iloc[va], ED[va])
        m = fitted[name] = M().fit(D, Y, ED)
        pg = (m.proba(G, EG) >= .5).any(1)
        pc = (P >= .5).any(1)
        for tag, a, b in (("", pc, pg), (" + rules", pc | rules_d, pg | rules_g)):
            results[name + tag] = dict(cv=round(prf(a, Y.any(1))[2], 3), gold_test=round(prf(b[te], G.y[te])[2], 3),
                                       gold_all=round(prf(b, G.y)[2], 3))
            print(f"{name + tag:22s} | {fmt(a, Y.any(1)):46s} | {fmt(b[te], G.y[te]):40s} | {fmt(b, G.y)}", flush=True)
        results[name]["cv_flag"] = {f: round(prf(P[:, i] >= .5, Y[:, i])[2], 2) for i, f in enumerate(FLAGS)}
    print("\ncv F1 per flag (model alone):")
    for name in MODELS:
        print(f"  {name:14s} {results[name]['cv_flag']}")

    print("\nlearning curve, tfidf_emb_lr + rules (gold test half F1, mean of 5 draws; all gold in brackets):")
    rng = np.random.default_rng(0)
    for n in (500, 1000, 1500, len(D)):
        s = []
        for _ in range(5 if n < len(D) else 1):
            i = rng.choice(len(D), n, replace=False)
            pg = (Avg().fit(D.iloc[i], Y[i], ED[i]).proba(G, EG) >= .5).any(1) | rules_g
            s.append((prf(pg[te], G.y[te])[2], prf(pg, G.y)[2]))
        print(f"  {n:5d} lines  {np.mean([a for a, _ in s]):.2f} [{np.mean([b for _, b in s]):.2f}]", flush=True)

    out = os.path.join(LL, "model"); os.makedirs(out, exist_ok=True)
    m = fitted["tfidf_emb_lr"]
    joblib.dump(dict(kind="tfidf_emb_lr", vectorizer=m.a.vec, model=m.a.clf, emb_model=m.b.clf, embedder=EMBEDDER,
                     flags=FLAGS, thresholds={f: .5 for f in FLAGS}), os.path.join(out, "classifier.joblib"))
    json.dump(dict(training_lines=len(D), flags=FLAGS, embedder=EMBEDDER, results=results), open(os.path.join(out, "report.json"), "w"), indent=2)
    print(f"\nsaved tfidf_emb_lr to {out}")


if __name__ == "__main__":
    main()
