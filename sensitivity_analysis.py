"""
Liska — sensitivity of the manually specified parameters (CIT R1, items R1.6 / R2.4c).

All parameters of the scoring and monitoring components are manually specified
defaults. This script shows how the results respond when they are changed.
No API calls; inputs are the 515K file and the outputs of the other scripts.

  (A) m, prior weight of R_bayes: share lambda = m / (v + m) that a platform score
      takes from the pooled rating C, for realistic platform volumes v (review
      counts per hotel in the 515K corpus, 1,492 hotels).
  (B) tau_sent, sentiment threshold: agreement of Gemini with the LLM panel
      (81 sentences) and the label distribution of the corpus (27,295 sentences)
      for tau in {0.10, ..., 0.30}. The same threshold is applied to every model.
  (C) time weights of R_time: on all 1,492 hotels of the 515K corpus (reference
      date T = 2017-08-03, the last review date), R_time with Liska's step weights
      is compared with R_avg and with exponential weights (half-life 6, 12, 24
      months): Kendall tau of the hotel rankings and score differences. The corpus
      spans 24 months, so only the bands up to 24 months are exercised.
  (D) anomaly detector: number of flagged days in the daily review counts of the
      two corpus hotels for window w in {7, 14, 28} and theta in {1.5, 2.0, 2.5, 3.0},
      with the detector of Sect. "Statistical Anomaly Detection".

Run from the code/ directory:
    .venv/bin/python sensitivity_analysis.py
Output: outputs/sensitivity_results.json
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import cohen_kappa_score, f1_score

RAW = "data/score_evaluation/Hotel_Reviews.csv"
OUT = Path("outputs/sensitivity_results.json")
REF_DATE = pd.Timestamp("2017-08-03")
M_VALUES = (25, 50, 100, 200, 400)
TAUS = (0.10, 0.15, 0.20, 0.25, 0.30)
HALF_LIVES = (6, 12, 24)
WINDOWS, THETAS = (7, 14, 28), (1.5, 2.0, 2.5, 3.0)
CORPUS_HOTELS = ["Copthorne Tara Hotel London Kensington", "Britannia International Hotel Canary Wharf"]
PANEL = ("claude", "gpt", "llama")


def step_weight(age_months):
    """Liska's time weights (Table time_weights)."""
    a = np.asarray(age_months)
    return np.select([a <= 12, a <= 24, a <= 36, a <= 48, a <= 60], [1.0, 0.9, 0.7, 0.4, 0.1], 0.0)


def age_in_months(dates, ref=REF_DATE):
    return 12 * (ref.year - dates.dt.year) + (ref.month - dates.dt.month)


def label(x, tau):
    x = np.asarray(x, dtype=float)
    return np.where(x > tau, "positive", np.where(x < -tau, "negative", "neutral"))


def part_a(raw):
    v = raw.groupby("Hotel_Name").size()
    q = {f"p{int(p * 100)}": float(v.quantile(p)) for p in (0.10, 0.25, 0.50, 0.75, 0.90)}
    rows = {}
    for m in M_VALUES:
        lam = m / (v + m)
        rows[m] = {f"lambda_at_{k}": round(m / (val + m), 3) for k, val in q.items()}
        rows[m]["share_hotels_lambda_gt_half"] = round(100 * float((lam > 0.5).mean()), 1)
    return {"n_hotels": int(len(v)), "volume_quantiles": q, "by_m": rows}


def part_b():
    a = pd.read_csv("outputs/annotated.csv")
    a = a.dropna(subset=["gemini_category", "gemini_sentiment"]
                 + [f"{m}_category" for m in PANEL] + [f"{m}_sentiment_label" for m in PANEL]
                 + [f"{m}_sentiment" for m in PANEL])
    s = pd.read_csv("outputs/sentences.csv")
    rows = {}
    for tau in TAUS:
        g = label(a["gemini_sentiment"], tau)
        # (i) panel labels re-discretised from the panel scores with the same tau
        votes = np.stack([label(a[f"{m}_sentiment"], tau) for m in PANEL], axis=1)
        maj = np.array([(lambda c: c[0][0] if c[0][1] >= 2 else None)(Counter(r).most_common(1)) for r in votes])
        ok = maj != None  # noqa: E711
        # (ii) panel labels as returned by the models (fixed)
        fixed = a[[f"{m}_sentiment_label" for m in PANEL]].apply(
            lambda r: (lambda c: c[0][0].lower() if c[0][1] >= 2 else None)(Counter(r.str.lower()).most_common(1)),
            axis=1).to_numpy()
        ok2 = fixed != None  # noqa: E711
        labs = ["negative", "neutral", "positive"]
        dist = pd.Series(label(s["sentiment"], tau)).value_counts(normalize=True) * 100
        rows[tau] = {
            "same_tau_for_panel": {"n": int(ok.sum()),
                                   "kappa": round(cohen_kappa_score(maj[ok], g[ok]), 3),
                                   "macro_f1": round(f1_score(maj[ok], g[ok], labels=labs, average="macro"), 3)},
            "panel_labels_fixed": {"n": int(ok2.sum()),
                                   "kappa": round(cohen_kappa_score(fixed[ok2], g[ok2]), 3),
                                   "macro_f1": round(f1_score(fixed[ok2], g[ok2], labels=labs, average="macro"), 3)},
            "corpus_label_pct": {k: round(float(dist.get(k, 0)), 1) for k in labs},
        }
    return {"n_annotated": int(len(a)), "n_corpus_sentences": int(len(s)), "by_tau": rows}


def part_c(raw):
    df = raw.copy()
    df["age"] = age_in_months(df["Review_Date"])
    df["r"] = df["Reviewer_Score"] / 2
    schemes = {"step": step_weight(df["age"])}
    for h in HALF_LIVES:
        schemes[f"exp_hl{h}"] = 0.5 ** (df["age"] / h)
    out = pd.DataFrame({"R_avg": df.groupby("Hotel_Name")["r"].mean()})
    for k, w in schemes.items():
        df["_w"] = w
        g = df.groupby("Hotel_Name")
        out[k] = (g.apply(lambda x: (x["_w"] * x["r"]).sum() / x["_w"].sum(), include_groups=False))
    res = {"n_hotels": int(len(out)), "age_months_max": int(df["age"].max()),
           "share_reviews_by_band_pct": {
               "0-12": round(100 * float((df["age"] <= 12).mean()), 1),
               "13-24": round(100 * float(((df["age"] > 12) & (df["age"] <= 24)).mean()), 1),
               ">24": round(100 * float((df["age"] > 24).mean()), 1)}}
    comp = {}
    for k in ["R_avg"] + [f"exp_hl{h}" for h in HALF_LIVES]:
        d = out["step"] - out[k]
        comp[k] = {"kendall_tau": round(float(kendalltau(out["step"], out[k]).statistic), 3),
                   "mean_abs_diff": round(float(d.abs().mean()), 3),
                   "max_abs_diff": round(float(d.abs().max()), 3),
                   "share_abs_diff_ge_0.05_pct": round(100 * float((d.abs() >= 0.05).mean()), 1)}
    res["step_vs"] = comp
    top = (out["step"] - out["R_avg"]).abs().sort_values(ascending=False).head(3)
    res["largest_step_minus_avg"] = {h: round(float(out.loc[h, "step"] - out.loc[h, "R_avg"]), 3) for h in top.index}
    res["corpus_hotels"] = {h: {k: round(float(out.loc[h, k]), 3) for k in out.columns} for h in CORPUS_HOTELS}
    return res


def flagged_days(counts, w, theta):
    e = counts.rolling(w).mean()
    u = counts - e
    sd = u.rolling(w).std()
    flag = (u.abs() > theta * sd) & e.notna()
    return int(flag.sum()), int((flag & (u > 0)).sum())


def part_d(raw):
    res = {}
    for h in CORPUS_HOTELS:
        c = (raw[raw["Hotel_Name"] == h].groupby("Review_Date").size()
             .asfreq("D", fill_value=0))
        grid = {}
        for w in WINDOWS:
            for th in THETAS:
                n, up = flagged_days(c, w, th)
                grid[f"w{w}_theta{th}"] = {"flagged_days": n, "of_which_spikes": up,
                                           "flagged_pct_of_days": round(100 * n / len(c), 1)}
        res[h] = {"n_days": int(len(c)), "grid": grid}
    return res


def main():
    raw = pd.read_csv(RAW, usecols=["Hotel_Name", "Review_Date", "Reviewer_Score"])
    raw["Review_Date"] = pd.to_datetime(raw["Review_Date"], format="%m/%d/%Y")
    res = {"A_prior_weight_m": part_a(raw), "B_sentiment_threshold": part_b(),
           "C_time_weights": part_c(raw), "D_anomaly_detector": part_d(raw)}
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
