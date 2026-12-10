"""
Liska — paired bootstrap of the differences between Gemini and the baselines (CIT R1, item R1.10).

Table 2 of the paper reports, for each system, Cohen's kappa and macro-F1 against the majority
vote of the LLM annotator panel, each with its own 95% bootstrap interval. Whether two systems
differ is a question about the *difference*, which is estimated here on the same resampled
sentences (paired bootstrap): each resample draws the 81 sentences with replacement and
computes kappa (and macro-F1) of both systems on that same draw.

Input:  outputs/annotated_with_baselines.csv  (written by eval_agreement_vs_panel.py; no model calls)
Output: outputs/kappa_differences.json
Run from code/:  python eval_kappa_differences.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

N_BOOT, SEED = 2000, 42
IN_PATH = "./outputs/annotated_with_baselines.csv"
OUT_JSON = "./outputs/kappa_differences.json"
S_LABELS = ["negative", "neutral", "positive"]
C_LABELS = ["Room", "Staff", "Food", "Location", "Facilities", "Value", "Overall"]


def paired(ref, a, b, labels, n=N_BOOT, seed=SEED):
    ref, a, b = map(np.asarray, (ref, a, b))
    macro = lambda y, p: f1_score(y, p, labels=labels, average="macro", zero_division=0)
    out = {}
    for name, fn in (("kappa", cohen_kappa_score), ("macro_f1", macro)):
        point = fn(ref, a) - fn(ref, b)
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(n):
            idx = rng.integers(0, len(ref), len(ref))
            try:
                diffs.append(fn(ref[idx], a[idx]) - fn(ref[idx], b[idx]))
            except ValueError:
                continue
        diffs = np.asarray(diffs)
        out[name] = {
            "difference": round(float(point), 3),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
            "share_of_resamples_with_difference_le_0": round(float((diffs <= 0).mean()), 4),
            "n_resamples": int(len(diffs)),
        }
    return out


def main():
    df = pd.read_csv(IN_PATH)
    sent = df.dropna(subset=["panel_sentiment"])
    cat = df.dropna(subset=["panel_category"])
    res = {
        "n_sentiment": int(len(sent)), "n_category": int(len(cat)), "n_boot": N_BOOT, "seed": SEED,
        "sentiment": {
            f"Gemini - {b}": paired(sent["panel_sentiment"], sent["gemini_sentiment_label"],
                                    sent[f"{col}_sentiment_label"], S_LABELS)
            for b, col in (("RoBERTa", "roberta"), ("VADER", "vader"))
        },
        "category": {
            "Gemini - BART-MNLI": paired(cat["panel_category"], cat["gemini_category"], cat["bart_category"],
                                         C_LABELS),
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
