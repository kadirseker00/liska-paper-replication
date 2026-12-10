# Liska: replication package

This repository contains the data, prompts, and evaluation code for the article

> Şeker, A. *Liska: An LLM-Driven Multilingual Reputation Management and Feedback Analysis Platform.* Manuscript under review at *Current Issues in Tourism*.

The repository covers the empirical parts of the article: building the corpus, the sentence-level sentiment pipeline, the agreement study with the LLM annotator panel, the baseline comparison, and the real-data figures.

The source code of the Liska platform itself is **not** included. Liska is a commercial product of Moledro Software and is still being developed. See the Competing interests statement in the article.

## Contents

| Path | What it does |
|---|---|
| `01_build_corpus_from_515k.ipynb` | Selects two London hotels from the 515K dataset and runs the Gemini 2.5 Flash sentence pipeline. Output: `outputs/reviews.csv` and `outputs/sentences.csv`. The pipeline prompt is in the notebook. |
| `02_llm_panel_annotation.ipynb` | Draws the stratified 100-sentence sample and labels it with the three-model annotator panel (Claude 3.5 Haiku, GPT-4o-mini and Llama 3.3 70B via OpenRouter, temperature 0). Output: `outputs/annotated.csv`. |
| `eval_agreement_vs_panel.py` | Reproduces Table 1 (pairwise Cohen's κ, n = 81). Scores Gemini, VADER, RoBERTa and BART-MNLI against the panel majority vote (Table 2: κ, accuracy, macro-F1, 2,000 bootstrap resamples). |
| `exp_context_granularity.py` | Granularity-versus-context test (Sect. 4.2): re-scores 712 sentences of 150 reviews with `gemini-3.5-flash` (OpenRouter, temperature 0, December 2026) in three conditions: sentence in isolation, whole review, and whole review with `Liked:`/`Disliked:` markers. Segmentation is held fixed. Raw responses and results are in `outputs/context_experiment/`. |
| `sensitivity_analysis.py` | Sensitivity of the manually specified parameters (Sect. 3.7): prior weight m of R_bayes, sentiment threshold, time weights of R_time (1,492 hotels of the 515K corpus), and window/threshold of the anomaly detector. No API calls. Output: `outputs/sensitivity_results.json`. Needs the raw 515K file (see `data/README.md`). |
| `make_scoring_illustration.py` | Figure illustrating the three scores (R_avg, R_bayes, R_time) on the synthetic scenarios of the article. Output: `figures/scoring_illustration.{pdf,png}`. |
| `make_real_figures.py` | Regenerates the sentiment trajectory, half-donut, Sankey, review-level conflict matrix, and dashboard KPI strip from the review corpus. The sentiment threshold is τ_sent = ±0.2. |
| `03_real_data_figures.ipynb` | The original exploratory notebook for the dashboard figures. It uses a ±0.07 display threshold. Columns `_response` and `_booking_rating` are **synthetic proxies** (random, seed 42) used only for the KPI dashboard mock-up. The revised article's sentiment figures come from `make_real_figures.py`. |
| `04_synthetic_illustrations.ipynb` | Synthetic illustration figures (no real data). |
| `outputs/` | Derived data: the corpus (`reviews.csv`, `sentences.csv`), raw Gemini output, panel labels, and evaluation results. |
| `figures/` | Figures produced by `make_real_figures.py`, plus `real_figures_counts.json` with the numbers quoted in the article. |

## Data

- **Source:** *515K Hotel Reviews Data in Europe* (Booking.com reviews, Kaggle, CC0: Public Domain). See `data/README.md`.
- **Corpus:** two London hotels (Copthorne Tara Hotel London Kensington, Britannia International Hotel Canary Wharf), August 2015 to August 2017: 8,367 reviews and 27,295 sentences.
- **Human annotation:** none. All reference labels come from the LLM annotator panel.

## Reproduce

The evaluation runs offline from `outputs/`. No API key is needed.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python eval_agreement_vs_panel.py   # Tables 1 and 2
.venv/bin/python make_real_figures.py         # real-data figures
.venv/bin/python exp_context_granularity.py --analyse   # context test, from the cached responses
.venv/bin/python sensitivity_analysis.py      # parameter sensitivity (needs the raw 515K file)
.venv/bin/python make_scoring_illustration.py # three-score illustration
```

Re-running the LLM calls (notebooks 01 and 02, or `exp_context_granularity.py` without `--analyse`) needs `GEMINI_API_KEY` and `OPENROUTER_API_KEY` in a `.env` file (see `.env.example`). LLM outputs can change between model versions, so re-annotation may not match the shared labels exactly.

## Licence

Code: MIT (see `LICENSE`). Derived data follow the CC0 licence of the source dataset.
