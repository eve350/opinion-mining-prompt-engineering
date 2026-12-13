"""Step 7 - Baselines.

1. Classical Web Mining baselines (teacher feedback): TF-IDF word uni+bigrams, then
   Logistic Regression or Linear SVM, trained on the cleaned TRAIN split (about 24.8k reviews).
   They are evaluated on the same 200-review subset as the LLMs, and also on the full test
   split to show how stable a 200-review estimate is.
2. facebook/bart-large-mnli zero-shot classifier (NLI-based), no training.

Usage:
    python -m src.baselines tfidf
    python -m src.baselines bart [--device 0]     # --device 0 = first GPU, -1 = CPU
"""
import argparse
import json
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config as C
from src.data import load_subset
from src.run_llm import pred_path


def write_preds(method, config_code, subset, preds, seconds_per_review):
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    with pred_path(method, config_code).open("w", encoding="utf-8") as f:
        for row, p, s in zip(subset.itertuples(), preds, seconds_per_review):
            rec = {"id": row.id, "label": row.label, "method": method, "config": config_code,
                   "raw": p, "seconds": round(float(s), 6), "strict_ok": True, "pred": p,
                   "invalid_type": ""}
            f.write(json.dumps(rec) + "\n")


def run_tfidf():
    train = pd.read_csv(C.TRAIN_CSV)
    test_full = pd.read_csv(C.TEST_FULL_CSV)
    subset = load_subset()
    extra = {}
    for name, clf, grid in [
        ("tfidf-logreg", LogisticRegression(max_iter=2000), {"clf__C": [1, 4, 16]}),
        ("tfidf-svm", LinearSVC(), {"clf__C": [0.1, 0.5, 1]}),
    ]:
        pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                                    max_features=200_000, sublinear_tf=True)),
                         ("clf", clf)])
        # Small grid search with 3-fold cross-validation on the training split only
        search = GridSearchCV(pipe, grid, cv=3, scoring="f1_macro", n_jobs=-1)
        t = time.perf_counter()
        search.fit(train["text"], train["label"])
        train_s = time.perf_counter() - t
        model = search.best_estimator_

        t = time.perf_counter()
        preds = model.predict(subset["text_model"])
        per_review = (time.perf_counter() - t) / len(subset)
        write_preds(name, "supervised", subset, preds, [per_review] * len(subset))

        full_acc = (model.predict(test_full["text"]) == test_full["label"]).mean()
        extra[name] = {"best_params": search.best_params_, "cv_f1": round(search.best_score_, 4),
                       "train_seconds": round(train_s, 1), "full_test_accuracy": round(full_acc, 4),
                       "full_test_size": len(test_full)}
        print(name, extra[name])

        if name == "tfidf-logreg":   # most informative n-grams, for the report
            vec, lr = model.named_steps["tfidf"], model.named_steps["clf"]
            names = vec.get_feature_names_out()
            order = lr.coef_[0].argsort()
            # classes_ = ['negative', 'positive']: positive coefficient -> positive class
            extra[name]["top_negative"] = list(names[order[:15]])
            extra[name]["top_positive"] = list(names[order[-15:][::-1]])
    (C.RESULTS_DIR / "tfidf_details.json").write_text(json.dumps(extra, indent=2))


def run_bart(device: int):
    from transformers import pipeline
    subset = load_subset()
    clf = pipeline("zero-shot-classification", model=C.BART_MODEL_ID, device=device)
    preds, secs = [], []
    for text in subset["text_model"]:
        t = time.perf_counter()
        out = clf(text, candidate_labels=C.LABELS,
                  hypothesis_template="The sentiment of this review is {}.")
        secs.append(time.perf_counter() - t)
        preds.append(out["labels"][0])
    write_preds("bart-mnli", "zero-shot-nli", subset, preds, secs)
    print("BART done:", pd.Series(preds).value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["tfidf", "bart"])
    ap.add_argument("--device", type=int, default=-1)
    a = ap.parse_args()
    C.RESULTS_DIR.mkdir(exist_ok=True)
    run_tfidf() if a.which == "tfidf" else run_bart(a.device)
