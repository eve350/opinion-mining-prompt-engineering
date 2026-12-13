"""Step 2 - Few-shot example selection.

Two example sets, both taken from the TRAIN split only (no overlap with the test subset)
and with the same length budget (25-120 words):

* random : 3 positive + 3 negative reviews drawn at random (seed 42);
* hard   : 3 positive + 3 negative reviews chosen on purpose because they are tricky
           (sarcasm, negation, mixed opinion / contrast). This file mines candidates
           automatically; the final 6 are checked and chosen by hand and saved in
           data/fewshot_hard.json together with a one-line "cue" used by the CoT prompt.

Usage:
    python -m src.fewshot random       # writes data/fewshot_random.json
    python -m src.fewshot candidates   # writes results/hard_candidates.csv for manual review
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from src import config as C

NEGATION = re.compile(r"\b(not|n't|never|no|nothing|hardly|neither|nor)\b", re.I)
CONTRAST = re.compile(r"\b(but|however|although|though|yet|despite|whereas)\b", re.I)
SARCASM = re.compile(r"(?:oh (?:yes|yeah|sure)|yeah right|what a (?:masterpiece|gem|treat)|"
                     r"brilliant|genius|congratulations|thanks a lot|wow|\"\w+\")", re.I)


def short_pool() -> pd.DataFrame:
    train = pd.read_csv(C.TRAIN_CSV)
    return train[train["n_words"].between(C.FEWSHOT_MIN_WORDS, C.FEWSHOT_MAX_WORDS)].copy()


def select_random() -> list[dict]:
    pool = short_pool()
    rng = np.random.RandomState(C.SEED)
    shots = []
    for label in C.LABELS:
        part = pool[pool["label"] == label]
        idx = rng.choice(len(part), C.N_SHOTS_PER_CLASS, replace=False)
        shots += [{"id": r.id, "text": r.text, "label": r.label}
                  for r in part.iloc[idx].itertuples()]
    order = rng.permutation(len(shots))           # mix positives and negatives
    return [shots[i] for i in order]


def mine_hard_candidates() -> pd.DataFrame:
    """Rank short training reviews by how hard they are for a lexical classifier:
    out-of-fold TF-IDF + Logistic Regression errors / low confidence, plus linguistic markers."""
    train = pd.read_csv(C.TRAIN_CSV)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)
    X = vec.fit_transform(train["text"])
    y = (train["label"] == "positive").astype(int)
    proba = cross_val_predict(LogisticRegression(C=4, max_iter=1000), X, y, cv=5,
                              method="predict_proba")[:, 1]
    train["p_positive"] = proba
    train["lexical_error"] = (proba >= 0.5).astype(int) != y
    train["margin"] = np.abs(proba - 0.5)
    pool = train[train["n_words"].between(C.FEWSHOT_MIN_WORDS, C.FEWSHOT_MAX_WORDS)].copy()
    pool["negation"] = pool["text"].str.count(NEGATION)
    pool["contrast"] = pool["text"].str.count(CONTRAST)
    pool["sarcasm_marker"] = pool["text"].str.contains(SARCASM)
    pool = pool[pool["lexical_error"] | (pool["margin"] < 0.15)]
    pool = pool[(pool["negation"] + pool["contrast"] > 0) | pool["sarcasm_marker"]]
    return pool.sort_values(["lexical_error", "margin"], ascending=[False, True])


def load_shots(kind: str) -> list[dict]:
    path = C.FEWSHOT_HARD_JSON if kind == "hard" else C.FEWSHOT_RANDOM_JSON
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "random"
    if action == "random":
        shots = select_random()
        C.FEWSHOT_RANDOM_JSON.write_text(json.dumps(shots, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {len(shots)} random examples to {C.FEWSHOT_RANDOM_JSON}")
    elif action == "candidates":
        C.RESULTS_DIR.mkdir(exist_ok=True)
        cand = mine_hard_candidates()
        cand.to_csv(C.RESULTS_DIR / "hard_candidates.csv", index=False)
        print(f"{len(cand)} candidates written to results/hard_candidates.csv")
