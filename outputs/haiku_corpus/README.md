Claude Haiku 5.5 re-run of the corpus extraction step (Message Batches API, 11 Dec 2026).

Role in the paper: a model-replacement test (Sect. 3.3). The April 2026 Gemini 2.5 Flash run
(outputs/sentences.csv) remains the main evaluation.

Script: run_corpus_haiku_batch.py
- `submit` / `status` / `collect`: run the batch (claude-haiku-5-5, adaptive thinking, effort
  medium, Appendix B instruction as system prompt, review text as user message, max_tokens 8000;
  unparseable outputs resubmitted, up to 3 attempts).
- `summary`: summary.json (requests, tokens, cost).
- `compare`: comparison_april.json, the comparison with the April 2026 output. No API call.
  Label rule: positive if sigma > 0.2, negative if sigma < -0.2, else neutral (strict, as in
  eval_agreement_vs_panel.py). With |sigma| >= 0.2 instead, agreement is 0.946 and kappa 0.905
  (strict rule: 0.942 and 0.901).

Files:
- raw.jsonl: raw model outputs and token usage per request. Contains no API keys.
- sentences_haiku.csv: one row per sentence, same columns as outputs/sentences.csv.
- summary.json, comparison_april.json. Batch ids (state.json, and the `batch` field of raw.jsonl) are not included in the public copy.

