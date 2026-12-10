"""Illustration of Liska's three scores (R_avg, R_bayes, R_time) on the synthetic
scenarios of the manuscript (the Bayesian and the time-weighted scenario tables).

  (a) R_avg   - every review has the same weight.
  (b) R_bayes - each platform's average is pulled towards the property's pooled
                rating C, by the share m / (v_p + m).
  (c) R_time  - the same reviews as (a); each age band's weight is omega_k * n_k,
                so old bands shrink and recent ones dominate.

In (a) and (c) bar width = share of the total weight, bar height = band average,
so the score equals the width-weighted mean of the bar heights (horizontal line).

Usage: python -I make_scoring_illustration.py  ->  figures/scoring_illustration.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures"

PALETTE = {
    "accent": "#4C78A8", "accent_light": "#C9D7E8", "negative": "#C44E52",
    "neutral": "#8C8C8C", "text_main": "#2F2F2F", "text_sub": "#6E6E6E",
    "border": "#D9D9D9", "grid": "#E6E6E6", "bg": "#FFFFFF",
}
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "axes.labelcolor": PALETTE["text_main"], "text.color": PALETTE["text_main"],
    "axes.edgecolor": PALETTE["border"], "xtick.color": PALETTE["text_sub"],
    "ytick.color": PALETTE["text_sub"], "axes.spines.top": False, "axes.spines.right": False,
})

# ---------------------------------------------------------------- scenarios (manuscript)
M = 100
PLATFORMS = [("TripAdvisor", 1250, 4.10), ("Booking.com", 300, 4.50), ("Expedia", 40, 5.00)]
# age band label, weight omega_k, count n_k, band average r_k  (Table 4)
BANDS = [("49–60", 0.1, 300, 4.8), ("37–48", 0.4, 240, 4.8), ("25–36", 0.7, 250, 4.8),
         ("13–24", 0.9, 300, 4.5), ("7–12", 1.0, 300, 3.6), ("0–6", 1.0, 200, 3.0)]


BOX = dict(boxstyle="square,pad=0.15", fc="#FFFFFF", ec="none", alpha=0.9)


def r2(x: float) -> str:
    """Round half up to two decimals, as in the manuscript tables."""
    return f"{np.floor(x * 100 + 0.5 + 1e-9) / 100:.2f}"


def band_panel(ax, weights, score, title, score_label, ref=None):
    labels = [b[0] for b in BANDS]
    r = np.array([b[3] for b in BANDS])
    share = weights / weights.sum()
    left = np.concatenate([[0], np.cumsum(share)[:-1]])
    gap = 0.006
    ax.bar(left + gap / 2, r - 1, width=share - gap, bottom=1, align="edge",
           color=PALETTE["accent_light"], edgecolor=PALETTE["accent"], linewidth=0.8)
    for x0, w, lab, rk in zip(left, share, labels, r):
        if w > 0.045:
            ax.text(x0 + w / 2, 1.12, lab, ha="center", va="bottom", fontsize=7.5, color=PALETTE["text_sub"],
                    rotation=90 if w < 0.09 else 0)
            ax.text(x0 + w / 2, rk + 0.05, f"{rk:.1f}", ha="center", va="bottom", fontsize=7.5,
                    color=PALETTE["text_main"])
        ax.text(x0 + w / 2, 0.97, f"{w:.0%}", ha="center", va="top", fontsize=7, color=PALETTE["text_sub"])
    if ref is not None:
        ax.axhline(ref, color=PALETTE["neutral"], lw=1.2, ls=(0, (4, 3)))
        ax.text(0.99, ref + 0.04, f"$R_{{\\mathrm{{avg}}}}$ = {r2(ref)}", ha="right", va="bottom",
                fontsize=8, color=PALETTE["text_sub"], bbox=BOX)
    ax.axhline(score, color=PALETTE["accent"] if ref is None else PALETTE["negative"], lw=2)
    ax.text(0.01, score - 0.06, f"{score_label} = {r2(score)}", ha="left", va="top", fontsize=9,
            fontweight="bold", color=PALETTE["text_main"], bbox=BOX)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.75, 5.3)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_xticks([])
    ax.set_xlabel("share of total weight  (older reviews  →  newer reviews)", color=PALETTE["text_sub"])
    ax.set_ylabel("average rating of the age band")
    ax.set_title(title, loc="left")


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1, 1.05, 1], "wspace": 0.36})

    # (a) R_avg
    n = np.array([b[2] for b in BANDS], float)
    r = np.array([b[3] for b in BANDS])
    r_avg = (n * r).sum() / n.sum()
    band_panel(axes[0], n, r_avg, "(a) Simple average: every review counts once", "$R_{\\mathrm{avg}}$")

    # (b) R_bayes
    ax = axes[1]
    v = np.array([p[1] for p in PLATFORMS], float)
    raw = np.array([p[2] for p in PLATFORMS])
    C = (v * raw).sum() / v.sum()
    rb = v / (v + M) * raw + M / (v + M) * C
    y = np.arange(len(PLATFORMS))[::-1]
    ax.axvline(C, color=PALETTE["neutral"], lw=1.2, ls=(0, (4, 3)))
    ax.text(C + 0.02, len(PLATFORMS) - 0.3, f"C = {r2(C)}  (pooled rating of the property,\nreview-weighted over its platforms)",
            ha="left", va="bottom", fontsize=7.5, color=PALETTE["text_sub"])
    for yi, (name, vp, rp), b in zip(y, PLATFORMS, rb):
        if abs(rp - b) > 0.02:
            ax.annotate("", xy=(b, yi), xytext=(rp, yi),
                        arrowprops=dict(arrowstyle="-|>", color=PALETTE["accent"], lw=1.6, shrinkA=5, shrinkB=5))
        ax.plot(rp, yi, "o", ms=9, mfc=PALETTE["bg"], mec=PALETTE["neutral"], mew=1.5, zorder=3)
        ax.plot(b, yi, "o", ms=9, mfc=PALETTE["accent"], mec=PALETTE["bg"], mew=1.5, zorder=4)
        ax.text(3.93, yi, f"{name}\n$v_p$ = {vp:,}", ha="right", va="center", fontsize=8.5)
        pull = M / (vp + M)
        ax.text(C + 0.03, yi - 0.27, f"pull to C: m/(v$_p$+m) = {pull:.0%}   ({r2(rp)} → {r2(b)})",
                ha="left", va="top", fontsize=7.5, color=PALETTE["text_sub"], bbox=BOX)
    ax.plot([], [], "o", ms=7, mfc=PALETTE["bg"], mec=PALETTE["neutral"], mew=1.5, label="raw platform average $\\bar r_p$")
    ax.plot([], [], "o", ms=7, mfc=PALETTE["accent"], mec=PALETTE["bg"], label="$R_{\\mathrm{bayes}}$ ($m$ = 100)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False, fontsize=8)
    ax.set_xlim(3.95, 5.12)
    ax.set_ylim(-0.75, len(PLATFORMS) + 0.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("rating (five-point scale)")
    ax.grid(True, axis="x", color=PALETTE["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("(b) Bayesian: few reviews → pulled towards C", loc="left")

    # (c) R_time
    w = np.array([b[1] for b in BANDS]) * n
    r_time = (w * r).sum() / w.sum()
    band_panel(axes[2], w, r_time, "(c) Time-weighted: recent reviews count more", "$R_{\\mathrm{time}}$",
               ref=r_avg)

    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"scoring_illustration.{ext}", dpi=300, bbox_inches="tight", facecolor=PALETTE["bg"])
    print(f"R_avg={r_avg:.3f}  C={C:.3f}  R_bayes={np.round(rb, 3)}  R_time={r_time:.3f}")


if __name__ == "__main__":
    main()
