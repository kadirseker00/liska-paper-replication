"""
Liska — regenerate the real-data sentiment figures with the paper's threshold.

Reviewer-driven fix (CIT R1, items K5/K13):
  * The original figures in real_data_dashboard.ipynb labelled sentences with a
    +/-0.07 threshold, while the manuscript defines tau_sent = +/-0.2. All figures
    here use SENT_THRESH = 0.2, the same value as eval_agreement_vs_panel.py.
  * The half-donut (Fig. sentiment_donut) printed percentages of the doubled
    total (the hidden lower half), i.e. half of the true shares. Labels now show
    the true shares.
  * CIT R1, items R2.2/K6/K14: star ratings are the normalised 5-point rating
    rounded half up, as in the stratified response rate (Eq. rho_{s,p}). The
    conflict matrix is computed at review level with the "sentiment purity"
    rule of the manuscript (all sentences of a review share one label) over
    both hotels. The KPI strip shows only metrics present in the corpus (the
    earlier notebook version contained two random proxy tiles).
  * Reviews and sentences use the same subset: Hotel 1 (Copthorne Tara Hotel
    London Kensington), reviews up to 2017-07-31 (the last three days of
    August 2017 are dropped, as in the notebook), and only the sentences of
    those reviews.

Run from the code/ directory:
    .venv/bin/python make_real_figures.py
Outputs (figures/):
    sentiment_intime_chart_real.{pdf,png}   trajectory chart (last 5 months)
    sentiment_sentences_real.{pdf,png}      half-donut gauge
    sentiment_sankey_real.{pdf,png}         star rating -> sentence sentiment
    sentiment_conflict_real.{pdf,png}       star x review polarity matrix (both hotels)
    dashboard_metrics_trend_real.{pdf,png}  KPI strip, real metrics only
    real_figures_counts.json                numbers quoted in the manuscript
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.interpolate import make_interp_spline

SENT_THRESH = 0.2
HOTEL_NAME = "Copthorne Tara Hotel London Kensington"
DROP_FROM, DROP_TO = "2017-08-01", "2017-08-03"
OUT_DIR = Path("figures")

PALETTE = {
    "positive": "#2E8B57", "negative": "#C44E52", "neutral": "#8C8C8C",
    "accent": "#4C78A8", "text_main": "#2F2F2F", "text_sub": "#6E6E6E",
    "border": "#D9D9D9", "grid": "#E6E6E6", "panel": "#F7F7F7",
    "bg": "#FFFFFF", "highlight": "#EAD3D4",
}
TYPO = {"title": 14, "axis": 11, "tick": 9, "annot": 10, "body": 10, "small": 8, "sankey_label": 10.8}
STYLE = {"line_width": 1.8, "grid_width": 0.8, "fill_alpha": 0.14, "dpi": 300}

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": TYPO["body"],
    "axes.titlesize": TYPO["title"], "axes.labelsize": TYPO["axis"],
    "xtick.labelsize": TYPO["tick"], "ytick.labelsize": TYPO["tick"],
    "axes.labelcolor": PALETTE["text_main"], "text.color": PALETTE["text_main"],
    "axes.edgecolor": PALETTE["border"], "xtick.color": PALETTE["text_sub"],
    "ytick.color": PALETTE["text_sub"],
})


def label(score):
    return np.where(score > SENT_THRESH, "positive",
                    np.where(score < -SENT_THRESH, "negative", "neutral"))


def save(fig, stem):
    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=STYLE["dpi"], bbox_inches="tight", facecolor=PALETTE["bg"])
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)


def style_axes(ax):
    ax.set_facecolor(PALETTE["bg"])
    ax.grid(True, linestyle="--", linewidth=STYLE["grid_width"], color=PALETTE["grid"], alpha=0.9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def load():
    reviews = pd.read_csv("outputs/reviews.csv", parse_dates=["Review_Date"])
    sentences = pd.read_csv("outputs/sentences.csv")
    reviews = reviews[(reviews["Hotel_Name"] == HOTEL_NAME)
                      & ~reviews["Review_Date"].between(DROP_FROM, DROP_TO)].copy()
    sentences = sentences[sentences["review_id"].isin(reviews["review_id"])].copy()
    sentences["label"] = label(sentences["sentiment"])
    return reviews, sentences


def trajectory(reviews, sentences):
    df = sentences.merge(reviews[["review_id", "Review_Date"]], on="review_id")
    daily = df.groupby("Review_Date")["label"].value_counts().unstack(fill_value=0)
    daily = daily.reindex(columns=["positive", "negative", "neutral"], fill_value=0).sort_index()
    daily = daily[daily.index >= daily.index.max() - pd.DateOffset(months=5)]
    x = mdates.date2num(daily.index)
    xs = np.linspace(x.min(), x.max(), 300)

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=PALETTE["bg"])
    style_axes(ax)
    ax.set_title("Sentiment Trajectories Over Time", loc="left", pad=12, fontweight="bold")
    for col, name in (("positive", "Positive"), ("negative", "Negative"), ("neutral", "Neutral")):
        ys = make_interp_spline(x, daily[col].values.astype(float), k=3)(xs).clip(min=0)
        ax.plot(xs, ys, color=PALETTE[col], linewidth=STYLE["line_width"], label=name, alpha=0.95)
        ax.fill_between(xs, ys, color=PALETTE[col], alpha=STYLE["fill_alpha"])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylabel("Sentences per day")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left", frameon=True, fontsize=TYPO["small"])
    plt.tight_layout()
    save(fig, "sentiment_intime_chart_real")
    return {"from": str(daily.index.min().date()), "to": str(daily.index.max().date()),
            "sentences": int(daily.values.sum()),
            **{k: int(daily[k].sum()) for k in ("positive", "neutral", "negative")}}


def donut(reviews, sentences):
    counts = sentences["label"].value_counts()
    names = ["Positive", "Neutral", "Negative"]
    sizes = [int(counts.get(n.lower(), 0)) for n in names]
    total = sum(sizes)
    shares = [100 * s / total for s in sizes]

    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(aspect="equal"), facecolor=PALETTE["bg"])
    wedges, texts = ax.pie(
        sizes + [total], labels=names + [""],
        colors=[PALETTE[n.lower()] for n in names] + [PALETTE["bg"]],
        startangle=180, counterclock=False, labeldistance=1.08,
        wedgeprops=dict(width=0.6, edgecolor=PALETTE["bg"], linewidth=1.8))
    plt.setp(texts, size=TYPO["body"], weight="bold", color=PALETTE["text_main"])
    # True shares (of the visible half), placed at the middle of each wedge
    for w, share in zip(wedges[:3], shares):
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)
        ax.text(0.7 * np.cos(ang), 0.7 * np.sin(ang), f"{share:.1f}%", ha="center", va="center",
                size=TYPO["body"], weight="bold", color=PALETTE["bg"])
    ax.text(0, 0.02, f"{total:,}", ha="center", va="bottom", fontsize=28, weight="bold")
    ax.text(0, -0.16, f"Analyzed sentences\n(extracted from {len(reviews):,} reviews)",
            ha="center", va="top", fontsize=TYPO["annot"], color=PALETTE["text_sub"])
    ax.set_ylim(0, 1.1)
    ax.set_xlim(-1.2, 1.2)
    ax.axis("off")
    plt.tight_layout()
    save(fig, "sentiment_sentences_real")
    return {"reviews": int(len(reviews)), "reviews_with_sentences": int(sentences["review_id"].nunique()),
            "sentences": total, **{n.lower(): s for n, s in zip(names, sizes)},
            **{f"{n.lower()}_pct": round(p, 1) for n, p in zip(names, shares)}}


def to_star(score5):
    """Normalised 5-point rating rounded half up to 1..5."""
    return np.floor(score5 + 0.5).astype(int).clip(1, 5)


def star_table(reviews, sentences):
    df = sentences.merge(reviews[["review_id", "Reviewer_Score"]], on="review_id")
    df["star"] = to_star(df["Reviewer_Score"])
    ct = pd.crosstab(df["star"], df["label"]).reindex(index=range(1, 6), columns=["negative", "neutral", "positive"],
                                                       fill_value=0)
    return ct


def sankey(ct):
    import plotly.graph_objects as go
    stars = [s for s in ct.index if ct.loc[s].sum() > 0]
    sents = ["negative", "neutral", "positive"]
    src, tgt, val, col = [], [], [], []
    dim = {"negative": "rgba(196,78,82,0.38)", "neutral": "rgba(140,140,140,0.38)",
           "positive": "rgba(46,139,87,0.38)"}
    for i, s in enumerate(stars):
        for j, c in enumerate(sents):
            if ct.loc[s, c] > 0:
                src.append(i); tgt.append(len(stars) + j); val.append(int(ct.loc[s, c]))
                col.append("rgba(196,78,82,0.85)" if (s == 5 and c == "negative") else dim[c])
    # Fixed node positions: stars 1..5 top to bottom, then Negative / Neutral / Positive.
    def centres(sizes, gap=0.03):
        total, free = sum(sizes), 1 - gap * (len(sizes) - 1)
        ys, top = [], 0.0
        for s in sizes:
            h = free * s / total
            ys.append(min(max(top + h / 2, 0.001), 0.999))
            top += h + gap
        return ys
    star_sizes = [int(ct.loc[s].sum()) for s in stars]
    sent_sizes = [int(ct[c].sum()) for c in sents]
    node_x = [0.001] * len(stars) + [0.999] * len(sents)
    node_y = centres(star_sizes) + centres(sent_sizes)
    fig = go.Figure(go.Sankey(
        arrangement="fixed", textfont=dict(size=16, color=PALETTE["text_main"], family="DejaVu Sans"),
        node=dict(pad=18, thickness=22, line=dict(color=PALETTE["bg"], width=0.7),
                  label=[f"{s} ★" for s in stars] + [c.capitalize() for c in sents],
                  color=[PALETTE["accent"]] * len(stars) + [PALETTE[c] for c in sents],
                  x=node_x, y=node_y),
        link=dict(source=src, target=tgt, value=val, color=col)))
    fig.update_layout(title=dict(text="Star Rating → Sentence Sentiment Flow", x=0.01, font=dict(size=16)),
                      font=dict(size=TYPO["sankey_label"], family="DejaVu Sans"),
                      paper_bgcolor=PALETTE["bg"], width=900, height=560, margin=dict(l=20, r=20, t=60, b=20))
    try:
        fig.write_image(str(OUT_DIR / "sentiment_sankey_real.pdf"))
        fig.write_image(str(OUT_DIR / "sentiment_sankey_real.png"), scale=2)
    except Exception as exc:  # kaleido/Chrome missing
        print(f"Sankey export skipped: {exc}")


def load_all():
    reviews = pd.read_csv("outputs/reviews.csv", parse_dates=["Review_Date"])
    sentences = pd.read_csv("outputs/sentences.csv")
    sentences["label"] = label(sentences["sentiment"])
    return reviews, sentences


def conflict():
    """Review-level star x polarity matrix with the sentiment-purity rule, both hotels."""
    reviews, sentences = load_all()
    pur = sentences.groupby("review_id")["label"].agg(lambda x: x.iloc[0] if x.nunique() == 1 else "mixed")
    df = reviews.merge(pur.rename("purity"), left_on="review_id", right_index=True)
    df["star"] = to_star(df["Reviewer_Score"])
    cols = ["negative", "neutral", "positive", "mixed"]
    ct = pd.crosstab(df["star"], df["purity"]).reindex(index=range(1, 6), columns=cols, fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor=PALETTE["bg"])
    ax.set_title("Rating vs. Review Polarity (sentiment purity)", loc="left", pad=12, fontweight="bold")
    shown = ct.rename(columns={"negative": "All negative", "neutral": "All neutral",
                               "positive": "All positive", "mixed": "Mixed"})
    hm = sns.heatmap(shown, annot=True, fmt="d", cmap="Greys", linewidths=1, linecolor=PALETTE["bg"],
                     cbar_kws={"label": "Reviews"}, annot_kws={"size": 12}, ax=ax)
    for col, row in ((2, 0), (0, 4)):  # 1-star & all positive, 5-star & all negative
        ax.add_patch(patches.Rectangle((col, row), 1, 1, linewidth=2.5, edgecolor=PALETTE["negative"],
                                       facecolor="none"))
    ax.set_ylabel("Star rating (rounded)")
    ax.set_xlabel("Polarity of all sentences in the review")
    ax.tick_params(axis="y", rotation=0)
    hm.collections[0].colorbar.ax.yaxis.label.set_color(PALETTE["text_main"])
    plt.tight_layout()
    save(fig, "sentiment_conflict_real")

    hi = df[(df["star"] == 5) & (df["purity"] == "negative")]
    lo = df[(df["star"] == 1) & (df["purity"] == "positive")]
    only_disliked = hi["Positive_Review"].str.strip().eq("No Positive")
    return {"reviews": int(len(df)), "matrix": {int(k): v for k, v in ct.to_dict(orient="index").items()},
            "mixed_pct": round(100 * (df["purity"] == "mixed").mean(), 1),
            "five_star_all_negative": int(len(hi)),
            "five_star_all_negative_only_disliked_field": int(only_disliked.sum()),
            "five_star_all_negative_median_sentences": float(df.loc[hi.index, "n_sentences"].median()),
            "one_star_all_positive": int(len(lo)),
            "five_star_reviews": int((df["star"] == 5).sum())}


def kpi_strip(reviews, sentences):
    """Dashboard KPI strip for Hotel 1 from corpus metrics only (last 5 months, month-over-month change)."""
    rv = reviews.assign(month=reviews["Review_Date"].dt.to_period("M"))
    se = sentences.merge(rv[["review_id", "month"]], on="review_id")
    m = pd.DataFrame({
        "reviews": rv.groupby("month")["review_id"].count(),
        "score": rv.groupby("month")["Reviewer_Score"].mean(),
        "sent": se.groupby("month")["sentiment"].mean(),
        "neg": se.groupby("month")["label"].apply(lambda x: 100 * (x == "negative").mean()),
    }).sort_index()
    m["cum"] = m["reviews"].cumsum()
    last5, last6 = m.tail(5), m.tail(6)

    def codes(vals, higher_is_better=True):
        d = np.sign(np.diff(vals)) * (1 if higher_is_better else -1)
        return [0] + [int(x) for x in d]

    def pct(a, b):
        return 0.0 if b == 0 else 100 * (a - b) / b

    def diff(s):
        return s.iloc[-1] - s.iloc[-2]

    # (name, value, change, unit of change, trend codes, higher is better)
    # Score-like metrics change in %, the sentiment mean (near zero) in points, the share in percentage points.
    tiles = [
        ("Total Reviews", f"{int(last6['cum'].iloc[-1]):,}", pct(last6["reviews"].iloc[-1], last6["reviews"].iloc[-2]),
         "%", codes(last5["reviews"].values), True),
        ("Hotel Score (/5)", f"{last5['score'].iloc[-1]:.2f}", pct(last6["score"].iloc[-1], last6["score"].iloc[-2]),
         "%", codes(last5["score"].values), True),
        ("Mean Sentence Sentiment", f"{last5['sent'].iloc[-1]:+.2f}", diff(last6["sent"]), "",
         codes(last5["sent"].values), True),
        ("Negative Sentences", f"{last5['neg'].iloc[-1]:.1f}%", diff(last6["neg"]), " pp",
         codes(last5["neg"].values, higher_is_better=False), False),
    ]
    col = {1: PALETTE["positive"], -1: PALETTE["negative"], 0: PALETTE["neutral"]}
    fig, ax = plt.subplots(figsize=(12, 3.5), facecolor=PALETTE["bg"])
    ax.set_axis_off(); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.set_aspect("equal", adjustable="box")
    for i, (name, value, change, unit, trend, hib) in enumerate(tiles):
        cx = i * 3 + 1.5
        ax.text(cx, 4.0, name.upper(), fontsize=9.4, color=PALETTE["text_sub"], ha="center")
        ax.text(cx, 3.2, value, fontsize=24, weight="bold", color=PALETTE["text_main"], ha="center")
        good = change > 0 if hib else change < 0
        c = PALETTE["text_sub"] if round(change, 2) == 0 else (PALETTE["positive"] if good else PALETTE["negative"])
        arrow = "—" if round(change, 2) == 0 else ("▲" if change > 0 else "▼")
        shown = f"{abs(change):.2f}" if unit == "" else f"{abs(change):.1f}{unit}"
        ax.text(cx, 2.55, f"{arrow} {shown}", fontsize=TYPO["body"], color=c, weight="bold", ha="center")
        x0 = cx - (len(trend) - 1) * 0.35 / 2
        for j, code in enumerate(trend):
            ax.add_patch(patches.Circle((x0 + j * 0.35, 1.5), radius=0.12, color=col[code]))
        if i < 3:
            ax.plot([(i + 1) * 3] * 2, [1.2, 4.2], color=PALETTE["border"], linewidth=1.1)
    plt.tight_layout()
    save(fig, "dashboard_metrics_trend_real")
    return {"months": [str(p) for p in last6.index],
            "tiles": [{"name": n, "value": v, "change": round(c, 2), "change_unit": u.strip() or "points",
                       "trend": t} for n, v, c, u, t, _ in tiles]}


def main():
    reviews, sentences = load()
    ct = star_table(reviews, sentences)
    res = {"threshold": SENT_THRESH, "hotel": HOTEL_NAME,
           "date_range": [str(reviews["Review_Date"].min().date()), str(reviews["Review_Date"].max().date())],
           "donut": donut(reviews, sentences), "trajectory": trajectory(reviews, sentences),
           "star_x_sentiment": {int(k): v for k, v in ct.to_dict(orient="index").items()},
           "kpi_strip": kpi_strip(reviews, sentences)}
    sankey(ct)
    res["conflict_review_level"] = conflict()
    (OUT_DIR / "real_figures_counts.json").write_text(json.dumps(res, indent=2, default=int))
    print(json.dumps(res, indent=2, default=int))


if __name__ == "__main__":
    main()
