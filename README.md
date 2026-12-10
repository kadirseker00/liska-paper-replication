# Liska: replication package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25070308.svg)](https://doi.org/10.5281/zenodo.25070308)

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
| `eval_kappa_differences.py` | Computes paired bootstrap intervals for differences in κ and macro-F1 between Gemini and the baselines. Output is written to `outputs/kappa_differences.json`. |
| `exp_context_granularity.py` | Granularity-versus-context test (Sect. 4.2): re-scores 712 sentences of 150 reviews with `gemini-3.5-flash` (OpenRouter, temperature 0, December 2026) in three conditions: sentence in isolation, whole review, and whole review with `Liked:`/`Disliked:` markers. Segmentation is held fixed. Raw responses and results are in `outputs/context_experiment/`. |
| `exp_hrast_validation.py` | Validation against human labels and further tests on HRAST (Booking.com sentences of 42 hotels in four cities, human-labelled): the pipeline instruction with `gemini-3.5-flash` and with the open-weight Llama 3.3 70B, the panel prompt with GPT-4o-mini and Llama 3.3 70B, VADER and RoBERTa, on a stratified sample of 500 sentences (κ, accuracy, prevalence-weighted accuracy, macro-P/R/F1, bootstrap CIs); repeated runs (Fleiss' κ); evidence spans with a deletion test; log-odds of the polarity labels of the Fig. 4 corpus; per-call latency, including 50 whole reviews sent sequentially. All calls via OpenRouter, temperature 0, December 2026. Raw responses (with per-attempt latency) and results are in `outputs/hrast_validation/`. |
| `run_corpus_haiku_batch.py`, `haiku_batch.py`, `exp_hrast_validation_haiku.py` | Model-replacement test with `claude-haiku-5-5` (Sect. 3.3): the corpus extraction step re-run with the Appendix B instruction through the Anthropic Message Batches API (December 2026; `compare` writes the comparison with the April 2026 output, `outputs/haiku_corpus/comparison_april.json`), and the HRAST tests repeated with this model (`outputs/haiku/hrast/`). Needs `CLAUDE_API_KEY` in `.env` for new API calls. |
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
- **Human annotation:** none for the 515K corpus; reference labels there come from the LLM annotator panel. Human labels are used only through **HRAST** (*Hotel Reviews: Aspects, Sentiments and Topics*, Kaggle, CC BY-NC 4.0; see `data/README.md`).

## Reproduce

The evaluation runs offline from `outputs/`. No API key is needed.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python eval_agreement_vs_panel.py   # Tables 1 and 2
.venv/bin/python eval_kappa_differences.py    # paired baseline comparisons
.venv/bin/python make_real_figures.py         # real-data figures
.venv/bin/python exp_context_granularity.py --analyse   # context test, from the cached responses
.venv/bin/python sensitivity_analysis.py      # parameter sensitivity (needs the raw 515K file)
HF_HUB_OFFLINE=1 .venv/bin/python exp_hrast_validation.py --analyse   # HRAST tests, from the cached responses (needs HRAST.csv)
.venv/bin/python make_scoring_illustration.py # three-score illustration
```

Re-running the LLM calls (notebooks 01 and 02, or `exp_context_granularity.py` without `--analyse`) needs `GEMINI_API_KEY` and `OPENROUTER_API_KEY` in a `.env` file (see `.env.example`). LLM outputs can change between model versions, so re-annotation may not match the shared labels exactly.

## Licence

Code: MIT (see `LICENSE`). Derived data of the 515K corpus follow the CC0 licence of the source dataset. Files in `outputs/hrast_validation/` and `outputs/haiku/hrast/` contain sentences from HRAST and are shared under its licence, CC BY-NC 4.0 (attribution: *Hotel Reviews: Aspects, Sentiments and Topics*, Kaggle, https://www.kaggle.com/datasets/costastziouvas/hotel-reviews-aspects-sentiments-and-topics; non-commercial use only).
