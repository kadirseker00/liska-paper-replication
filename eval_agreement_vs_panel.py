"""
Liska (RepMan) — Table 1 reproduction + baseline evaluation against a common reference.

Reviewer-driven fix (CIT R1, items K10/K11):
  * K11: reproduces the Cohen's kappa values of Table 1 from outputs/annotated.csv
         (same filtering as sentiment_and_absa.ipynb: rows with any missing
         Gemini/panel label are dropped -> n = 81).
  * K10: the original table compared baselines with *Gemini*, not with a reference.
         Here Gemini and all baselines are scored against the same reference:
         the majority vote of the three-model LLM annotator panel.

Run from the code/ directory:
    .venv/bin/python eval_agreement_vs_panel.py
Outputs:
    outputs/annotated_with_baselines.csv
    outputs/agreement_vs_panel_results.json
"""
import json
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, f1_score,
                             precision_score, recall_score)

SENT_POS_THRESH, SENT_NEG_THRESH = 0.2, -0.2
CANONICAL_CATEGORIES = ["Room", "Staff", "Food", "Location", "Facilities", "Value", "Overall"]
PANEL = ["claude", "gpt", "llama"]
N_BOOT, SEED = 2000, 42
IN_PATH = "./outputs/annotated.csv"
OUT_CSV = "./outputs/annotated_with_baselines.csv"
OUT_JSON = "./outputs/agreement_vs_panel_results.json"


def to_label(s):
    s = float(s)
    return "positive" if s > SENT_POS_THRESH else ("negative" if s < SENT_NEG_THRESH else "neutral")


def majority(labels):
    label, count = Counter(labels).most_common(1)[0]
    return label if count >= 2 else None


def bootstrap_ci(y_true, y_pred, fn, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        try:
            vals.append(fn(y_true[idx], y_pred[idx]))
        except ValueError:
            continue
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def scores(y_true, y_pred, labels):
    macro = lambda a, b: f1_score(a, b, labels=labels, average="macro", zero_division=0)
    return {
        "n": int(len(y_true)),
        "kappa": round(cohen_kappa_score(y_true, y_pred), 3),
        "kappa_ci95": bootstrap_ci(y_true, y_pred, cohen_kappa_score),
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "macro_precision": round(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), 3),
        "macro_recall": round(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), 3),
        "macro_f1": round(macro(y_true, y_pred), 3),
        "macro_f1_ci95": bootstrap_ci(y_true, y_pred, macro),
        "per_class": {
            lab: {k: (int(v) if k == "support" else round(v, 3)) for k, v in rep.items()}
            for lab, rep in classification_report(y_true, y_pred, labels=labels, output_dict=True,
                                                  zero_division=0).items() if lab in labels
        },
    }


def run_baselines(sentences):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    from transformers import pipeline as hf_pipeline

    vader = SentimentIntensityAnalyzer()
    roberta = hf_pipeline("sentiment-analysis",
                          model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                          truncation=True, max_length=512)
    bart = hf_pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

    out = pd.DataFrame(index=sentences.index)
    out["vader_sentiment_label"] = [to_label(vader.polarity_scores(s)["compound"]) for s in sentences]
    out["roberta_sentiment_label"] = [roberta(s)[0]["label"].lower() for s in sentences]
    out["bart_category"] = [bart(s, candidate_labels=CANONICAL_CATEGORIES)["labels"][0] for s in sentences]
    return out


def main():
    raw = pd.read_csv(IN_PATH)
    for m in PANEL:
        raw[f"{m}_sentiment_label"] = raw[f"{m}_sentiment_label"].str.lower()

    # Same filtering as compute_kappa() in sentiment_and_absa.ipynb
    df = raw.dropna(subset=["gemini_category"] + [f"{m}_category" for m in PANEL]
                    + ["gemini_sentiment"] + [f"{m}_sentiment_label" for m in PANEL]).copy()
    df["gemini_sentiment_label"] = df["gemini_sentiment"].apply(to_label)

    df = df.join(run_baselines(df["sentence"].astype(str)))
    df["panel_sentiment"] = df[[f"{m}_sentiment_label" for m in PANEL]].apply(lambda r: majority(list(r)), axis=1)
    df["panel_category"] = df[[f"{m}_category" for m in PANEL]].apply(lambda r: majority(list(r)), axis=1)
    df.to_csv(OUT_CSV, index=False)

    res = {"n_after_filtering": int(len(df)), "n_raw": int(len(raw))}

    # (a) Pairwise agreement — reproduces the original Table 1
    pw = {}
    for m in PANEL:
        pw[f"gemini_vs_{m}"] = {
            "category": round(cohen_kappa_score(df["gemini_category"], df[f"{m}_category"]), 3),
            "sentiment": round(cohen_kappa_score(df["gemini_sentiment_label"], df[f"{m}_sentiment_label"]), 3),
        }
    for a, b in [("claude", "gpt"), ("claude", "llama"), ("gpt", "llama")]:
        pw[f"{a}_vs_{b}"] = {
            "category": round(cohen_kappa_score(df[f"{a}_category"], df[f"{b}_category"]), 3),
            "sentiment": round(cohen_kappa_score(df[f"{a}_sentiment_label"], df[f"{b}_sentiment_label"]), 3),
        }
    res["pairwise_kappa"] = pw

    # (b) Every system against the same reference: panel majority vote
    sent = df.dropna(subset=["panel_sentiment"])
    cat = df.dropna(subset=["panel_category"])
    res["panel_majority_coverage"] = {"sentiment": int(len(sent)), "category": int(len(cat))}
    s_labels = ["negative", "neutral", "positive"]
    res["vs_panel_majority"] = {
        "sentiment": {
            "Gemini": scores(sent["panel_sentiment"], sent["gemini_sentiment_label"], s_labels),
            "VADER": scores(sent["panel_sentiment"], sent["vader_sentiment_label"], s_labels),
            "RoBERTa": scores(sent["panel_sentiment"], sent["roberta_sentiment_label"], s_labels),
        },
        "category": {
            "Gemini": scores(cat["panel_category"], cat["gemini_category"], CANONICAL_CATEGORIES),
            "BART-MNLI": scores(cat["panel_category"], cat["bart_category"], CANONICAL_CATEGORIES),
        },
    }
    res["panel_label_distribution"] = {
        "sentiment": sent["panel_sentiment"].value_counts().to_dict(),
        "category": cat["panel_category"].value_counts().to_dict(),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
