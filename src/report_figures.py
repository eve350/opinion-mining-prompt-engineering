"""Figures used in the final report (cleaner versions of the evaluate.py figures).

Usage:
    python -m src.report_figures      # after python -m src.evaluate
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src import config as C

NAVY, BLUE, GREY, DARKGREY = "#1F3864", "#5B9BD5", "#A6A6A6", "#595959"
LLM_CONFIGS = ["ZS", "ZS-CTX", "FS-R", "FS-R-CTX", "FS-H-CTX", "COT-ZS-CTX", "COT-FS-H-CTX"]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def main():
    m = pd.read_csv(C.RESULTS_DIR / "metrics.csv")
    get = lambda meth, cfg, col: m[(m.method == meth) & (m.config == cfg)][col].iloc[0]
    C.FIG_DIR.mkdir(exist_ok=True)
    x = np.arange(len(LLM_CONFIGS))

    # Figure 2: macro-F1 per configuration, both LLMs, baselines as lines
    fig, ax = plt.subplots(figsize=(8, 4.1))
    for off, meth, col, lab in [(-0.2, "llama3-8b", NAVY, "Llama3 8B Instruct"),
                                (0.2, "mistral-7b", BLUE, "Mistral 7B Instruct")]:
        vals = [get(meth, c, "macro_f1") for c in LLM_CONFIGS]
        bars = ax.bar(x + off, vals, 0.4, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(get("tfidf-svm", "supervised", "macro_f1"), color=DARKGREY, ls="--", lw=1,
               label="TF-IDF + Linear SVM (0.915)")
    ax.axhline(get("bart-mnli", "zero-shot-nli", "macro_f1"), color=GREY, ls=":", lw=1.2,
               label="BART-large-MNLI (0.885)")
    ax.set_xticks(x, LLM_CONFIGS, fontsize=8)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Macro-F1")
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    style(ax)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "report_macro_f1.png", dpi=200)
    plt.close(fig)

    # Figure 3: invalid outputs of Mistral by type
    pm = pd.concat([pd.read_json(C.PRED_DIR / f"mistral-7b__{c}.jsonl", lines=True) for c in LLM_CONFIGS])
    counts = (pm[pm.pred == C.INVALID].groupby(["config", "invalid_type"]).size()
                .unstack(fill_value=0).reindex(LLM_CONFIGS, fill_value=0))
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bottom = np.zeros(len(LLM_CONFIGS))
    colors = {"neutral": NAVY, "no label": BLUE, "empty": GREY, "both labels": DARKGREY}
    for t in [c for c in ["neutral", "no label", "empty", "both labels"] if c in counts]:
        vals = counts[t].values / 2          # 200 reviews -> percentage
        ax.bar(x, vals, 0.55, bottom=bottom, color=colors[t], label=t)
        bottom += vals
    for xi, v in zip(x, bottom):
        ax.text(xi, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x, LLM_CONFIGS, fontsize=8)
    ax.set_ylabel("% of outputs")
    ax.set_title("Invalid outputs of Mistral 7B (Llama3 8B: 0% in every configuration)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "report_invalid_mistral.png", dpi=200)
    plt.close(fig)

    # Figure 4: speed vs macro-F1
    fig, ax = plt.subplots(figsize=(7, 3.8))
    groups = [("TF-IDF", m.config == "supervised", GREY, "s"),
              ("BART-large-MNLI", m.method == "bart-mnli", DARKGREY, "D"),
              ("Llama3 8B", m.method == "llama3-8b", NAVY, "o"),
              ("Mistral 7B", m.method == "mistral-7b", BLUE, "o")]
    for lab, mask, col, mk in groups:
        sub = m[mask]
        ax.scatter(sub.sec_per_review_mean.clip(lower=1e-4), sub.macro_f1, color=col, marker=mk, s=35, label=lab)
    for meth in ["llama3-8b", "mistral-7b"]:
        for cfg in ["COT-ZS-CTX", "COT-FS-H-CTX"]:
            r = m[(m.method == meth) & (m.config == cfg)].iloc[0]
            ax.annotate(cfg, (r.sec_per_review_mean, r.macro_f1), fontsize=6.5, xytext=(4, -3),
                        textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Mean seconds per review, log scale (Tesla T4 GPU for BART and LLMs)")
    ax.set_ylabel("Macro-F1")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "report_speed.png", dpi=200)
    plt.close(fig)

    # Figure 5: confusion matrices of four characteristic runs
    runs = [("llama3-8b", "FS-R-CTX", "Llama3 8B – FS-R-CTX (best)"),
            ("mistral-7b", "ZS-CTX", "Mistral 7B – ZS-CTX (best)"),
            ("mistral-7b", "ZS", "Mistral 7B – ZS"),
            ("mistral-7b", "COT-FS-H-CTX", "Mistral 7B – COT-FS-H-CTX")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, (meth, cfg, title) in zip(axes, runs):
        g = pd.read_json(C.PRED_DIR / f"{meth}__{cfg}.jsonl", lines=True)
        cm = confusion_matrix(g.label, g.pred, labels=[*C.LABELS, C.INVALID])[:2]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > 50 else "black")
        ax.set_xticks(range(3), ["pos", "neg", "invalid"], fontsize=8)
        ax.set_yticks(range(2), ["pos", "neg"], fontsize=8)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("Predicted", fontsize=8)
    axes[0].set_ylabel("Actual", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "report_confusion.png", dpi=200)
    plt.close(fig)
    print("Report figures written to", C.FIG_DIR)


if __name__ == "__main__":
    main()
