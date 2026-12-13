"""Step 8 - Metrics, tables, figures and error analysis.

Reads every results/predictions/*.jsonl file and produces:
  results/metrics.csv            one row per (method, configuration)
  results/metrics_table.md       the same table, ready to paste in the report
  results/errors.csv             every misclassified or invalid review, with its raw output
  results/error_categories.csv   error counts per linguistic category
  figures/*.png                  F1 / accuracy bars, invalid rate, time vs F1, confusion matrices

Metric definitions (positive = class of interest for precision / recall):
  accuracy      correct / all reviews (invalid outputs count as wrong)
  precision     TP / predicted positive
  recall        TP / actual positive
  F1            harmonic mean of precision and recall (positive class)
  macro-F1      mean of the F1 of both classes
  invalid rate  share of outputs with no usable label (e.g. 'neutral')
  off-format    share of outputs that break the requested format (even if a label is recovered)
  95% CI        Wilson interval on accuracy, to show the uncertainty of a 200-review test set

Usage:
    python -m src.evaluate
"""
import json
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)

from src import config as C
from src.data import load_subset

NAVY, BLUE, GREY = "#1F3864", "#5B9BD5", "#A6A6A6"
METHOD_NAMES = {"tfidf-logreg": "TF-IDF + LogReg", "tfidf-svm": "TF-IDF + Linear SVM",
                "bart-mnli": "BART-large-MNLI", "llama3-8b": "Llama3 8B Instruct",
                "mistral-7b": "Mistral 7B Instruct"}

# Simple lexical detectors used to tag the reviews for the error analysis
CATEGORIES = {
    # strong discourse markers of a turn in the opinion ('but' alone is in almost every review)
    "contrast": re.compile(r"\b(?:however|although|despite|whereas|nevertheless|on the other hand)\b", re.I),
    # negated polar words: 'not bad', "wasn't great", 'not the best' ...
    "negation": re.compile(r"(?:\b(?:not|never|hardly)|n't)\s+(?:\w+\s+)?(?:bad|good|great|best|worst|"
                           r"funny|scary|boring|awful|terrible|disappointed|recommend|worth)\b", re.I),
    "sarcasm_marker": re.compile(r"(?:oh (?:yes|yeah|sure)|yeah right|what a (?:masterpiece|gem)|"
                                 r"\bwow\b|!\?|\?!|\"(?:great|brilliant|best|masterpiece)\")", re.I),
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def load_predictions() -> pd.DataFrame:
    frames = [pd.read_json(p, lines=True) for p in sorted(C.PRED_DIR.glob("*.jsonl"))]
    if not frames:
        raise SystemExit("No prediction files found in results/predictions/")
    return pd.concat(frames, ignore_index=True)


METHOD_ORDER = ["tfidf-logreg", "tfidf-svm", "bart-mnli", "llama3-8b", "mistral-7b"]
CONFIG_ORDER = ["supervised", "zero-shot-nli", "ZS", "ZS-CTX", "FS-R", "FS-R-CTX", "FS-H-CTX",
                "COT-ZS-CTX", "COT-FS-H-CTX"]


def sort_runs(df: pd.DataFrame) -> pd.DataFrame:
    rank_m = {m: i for i, m in enumerate(METHOD_ORDER)}
    rank_c = {c: i for i, c in enumerate(CONFIG_ORDER)}
    key = df["method"].map(lambda m: rank_m.get(m, 99)) * 100 + df["config"].map(lambda c: rank_c.get(c, 99))
    return df.assign(_k=key).sort_values(["_k", "id"] if "id" in df else "_k").drop(columns="_k")


def compute_metrics(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, config), g in preds.groupby(["method", "config"], sort=False):
        y, p = g["label"], g["pred"]
        n_ok = int((y == p).sum())
        lo, hi = wilson(n_ok, len(g))
        rows.append({
            "method": method, "model": METHOD_NAMES.get(method, method), "config": config,
            "n": len(g),
            "accuracy": accuracy_score(y, p),
            "acc_ci_low": lo, "acc_ci_high": hi,
            "precision": precision_score(y, p, labels=["positive"], average="micro", zero_division=0),
            "recall": recall_score(y, p, labels=["positive"], average="micro", zero_division=0),
            "f1": f1_score(y, p, labels=["positive"], average="micro", zero_division=0),
            "macro_f1": f1_score(y, p, labels=C.LABELS, average="macro", zero_division=0),
            "invalid_rate": (p == C.INVALID).mean(),
            "off_format_rate": 1 - g["strict_ok"].astype(bool).mean(),
            "n_neutral": int((g["invalid_type"] == "neutral").sum()),
            "sec_per_review_mean": g["seconds"].mean(),
            "sec_per_review_median": g["seconds"].median(),
            "total_minutes": g["seconds"].sum() / 60,
        })
    return pd.DataFrame(rows)


def markdown_table(m: pd.DataFrame) -> str:
    cols = ["model", "config", "accuracy", "precision", "recall", "f1", "macro_f1",
            "invalid_rate", "off_format_rate", "sec_per_review_mean"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in m[cols].itertuples(index=False):
        vals = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r]
        body += "| " + " | ".join(vals) + " |\n"
    return head + body


def error_analysis(preds: pd.DataFrame, subset: pd.DataFrame) -> None:
    tags = subset[["id", "n_words", "text_model"]].copy()
    for name, rx in CATEGORIES.items():
        tags[name] = tags["text_model"].str.contains(rx)
    tags["long_review"] = tags["n_words"] > 400
    merged = preds.merge(tags, on="id")
    merged["error"] = merged["pred"] != merged["label"]
    errors = merged[merged["error"]]
    errors[["method", "config", "id", "label", "pred", "invalid_type", "raw", "n_words",
            "contrast", "negation", "sarcasm_marker", "long_review", "text_model"]] \
        .to_csv(C.RESULTS_DIR / "errors.csv", index=False)

    # error rate inside each category vs overall, per method/config
    out = []
    for (method, config), g in merged.groupby(["method", "config"], sort=False):
        row = {"method": method, "config": config, "overall_error": g["error"].mean()}
        for cat in [*CATEGORIES, "long_review"]:
            sub = g[g[cat]]
            row[f"{cat}_n"] = len(sub)
            row[f"{cat}_error"] = sub["error"].mean() if len(sub) else np.nan
        out.append(row)
    pd.DataFrame(out).to_csv(C.RESULTS_DIR / "error_categories.csv", index=False)

    # reviews missed by (almost) every method: the "hard core" of the test set
    hard = (merged.groupby("id")["error"].mean().sort_values(ascending=False)
                  .rename("share_of_runs_wrong").reset_index())
    hard = hard.merge(subset[["id", "label", "text_model"]], on="id")
    hard[hard["share_of_runs_wrong"] >= 0.5].to_csv(C.RESULTS_DIR / "hardest_reviews.csv", index=False)


def figures(m: pd.DataFrame, preds: pd.DataFrame) -> None:
    C.FIG_DIR.mkdir(exist_ok=True)
    m = m.copy()
    m["label"] = m["model"] + "\n" + m["config"]

    # 1. Macro-F1 per method and configuration
    fig, ax = plt.subplots(figsize=(max(7, 0.55 * len(m)), 4))
    colors = [GREY if c in ("supervised", "zero-shot-nli") else NAVY if "llama" in mm else BLUE
              for c, mm in zip(m["config"], m["method"])]
    ax.bar(range(len(m)), m["macro_f1"], color=colors)
    ax.set_xticks(range(len(m)))
    ax.set_xticklabels(m["label"], rotation=75, fontsize=7)
    ax.set_ylim(max(0, m["macro_f1"].min() - 0.1), 1)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Macro-F1 on the 200-review test subset")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "macro_f1.png", dpi=200)
    plt.close(fig)

    # 2. Invalid and off-format rates (LLMs only)
    llm = m[~m["config"].isin(["supervised", "zero-shot-nli"])]
    if len(llm):
        fig, ax = plt.subplots(figsize=(max(7, 0.55 * len(llm)), 3.6))
        x = np.arange(len(llm))
        ax.bar(x - 0.2, llm["off_format_rate"] * 100, 0.4, color=BLUE, label="Off-format")
        ax.bar(x + 0.2, llm["invalid_rate"] * 100, 0.4, color=NAVY, label="Invalid (no label)")
        ax.set_xticks(x)
        ax.set_xticklabels(llm["label"], rotation=75, fontsize=7)
        ax.set_ylabel("% of outputs")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / "invalid_rates.png", dpi=200)
        plt.close(fig)

    # 3. Speed vs quality (log scale: TF-IDF is thousands of times faster)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for r in m.itertuples():
        ax.scatter(max(r.sec_per_review_mean, 1e-5), r.macro_f1, color=NAVY, s=25)
        ax.annotate(f"{r.model.split(' (')[0]} {r.config}", (max(r.sec_per_review_mean, 1e-5), r.macro_f1),
                    fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Seconds per review (log scale)")
    ax.set_ylabel("Macro-F1")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "speed_vs_f1.png", dpi=200)
    plt.close(fig)

    # 4. Confusion matrices (3 columns: positive / negative / invalid)
    groups = list(preds.groupby(["method", "config"], sort=False))
    ncol = 4
    nrow = math.ceil(len(groups) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.9 * nrow), squeeze=False)
    for ax, ((method, config), g) in zip(axes.flat, groups):
        cm = confusion_matrix(g["label"], g["pred"], labels=[*C.LABELS, C.INVALID])[:2]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=len(g) / 2)
        for i in range(2):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > len(g) / 4 else "black", fontsize=9)
        ax.set_xticks(range(3), ["pos", "neg", "inv"], fontsize=7)
        ax.set_yticks(range(2), ["pos", "neg"], fontsize=7)
        ax.set_title(f"{METHOD_NAMES.get(method, method)}\n{config}", fontsize=7)
    for ax in list(axes.flat)[len(groups):]:
        ax.axis("off")
    fig.supxlabel("Predicted", fontsize=8)
    fig.supylabel("Actual", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "confusion_matrices.png", dpi=200)
    plt.close(fig)


def mcnemar_vs_reference(preds: pd.DataFrame, reference: str = "tfidf-svm") -> None:
    """Exact McNemar test: is a run significantly different from the TF-IDF + SVM baseline
    on the same 200 reviews? (b = only the run is right, c = only the baseline is right)."""
    from scipy.stats import binomtest
    ref = preds[preds["method"] == reference].set_index("id")
    if ref.empty:
        return
    ref_ok = ref["pred"] == ref["label"]
    rows = []
    for (method, config), g in preds.groupby(["method", "config"], sort=False):
        if method == reference:
            continue
        ok = (g.set_index("id")["pred"] == g.set_index("id")["label"])
        common = ok.index.intersection(ref_ok.index)          # incomplete runs: compare on shared reviews
        ok, ref = ok.loc[common].astype(bool), ref_ok.loc[common].astype(bool)
        b, c = int((ok & ~ref).sum()), int((~ok & ref).sum())
        p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        rows.append({"method": method, "config": config, "n": len(common), "only_run_right": b,
                     "only_baseline_right": c, "p_value": p})
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "mcnemar_vs_tfidf.csv", index=False)


def main():
    preds = sort_runs(load_predictions())
    subset = load_subset()
    m = compute_metrics(preds)
    m.to_csv(C.RESULTS_DIR / "metrics.csv", index=False)
    (C.RESULTS_DIR / "metrics_table.md").write_text(markdown_table(m))
    error_analysis(preds, subset)
    mcnemar_vs_reference(preds)
    figures(m, preds)
    print(m[["model", "config", "accuracy", "f1", "macro_f1", "invalid_rate",
             "off_format_rate", "sec_per_review_mean"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
