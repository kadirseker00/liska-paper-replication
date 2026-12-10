"""
Re-run of the corpus extraction step with Claude Haiku 5.5 through the Message Batches API
(Kadir, 2026-12-11). Same input as the April 2026 Gemini 2.5 Flash run: one request per
review, system instruction = Appendix B (verbatim, as in exp_hrast_validation.py), user
message = review text (outputs/reviews.csv, column review_text). Adaptive thinking on,
effort medium (the model default). Unparseable or errored reviews are resubmitted, up to
3 attempts in total (as in the April run).

Run from code/ (needs CLAUDE_API_KEY in .env; the key is never printed):
    python3 run_corpus_haiku_batch.py submit     # first batch (all non-empty reviews)
    python3 run_corpus_haiku_batch.py status
    python3 run_corpus_haiku_batch.py collect    # download, parse, resubmit failures
    python3 run_corpus_haiku_batch.py summary
    python3 run_corpus_haiku_batch.py compare    # vs April 2026 output -> comparison_april.json (no API call)
Outputs: outputs/haiku_corpus/ (raw.jsonl, sentences_haiku.csv, summary.json, state.json,
comparison_april.json)
"""
import json
import sys
from pathlib import Path

import anthropic
import pandas as pd

from exp_hrast_validation import PIPELINE_INSTRUCTION, parse_json

MODEL = "claude-haiku-5-5"
PARAMS = dict(model=MODEL, max_tokens=8000, thinking={"type": "adaptive"},
              output_config={"effort": "medium"})
SYSTEM = PIPELINE_INSTRUCTION.strip()
BATCH_PRICE = (0.05, 0.25)  # USD/MTok input/output, Haiku 5.5 batch, prompts <= 100K tokens
MAX_ATTEMPTS = 3
OUT = Path("outputs/haiku_corpus")
OUT.mkdir(parents=True, exist_ok=True)
STATE, RAW = OUT / "state.json", OUT / "raw.jsonl"


def key():
    for line in open(".env"):
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" in line and line.split("=", 1)[0].strip() == "CLAUDE_API_KEY":
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("CLAUDE_API_KEY missing in .env")


# base_url pinned: the environment may set ANTHROPIC_BASE_URL for another client
client = anthropic.Anthropic(api_key=key(), base_url="https://api.anthropic.com", max_retries=5)


def reviews():
    r = pd.read_csv("outputs/reviews.csv")
    r["review_text"] = r["review_text"].fillna("").astype(str)
    return r


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"batches": []}


def save_state(s):
    STATE.write_text(json.dumps(s, indent=1))


def submit(ids, attempt, s):
    r = reviews().set_index("review_id")
    reqs = [{"custom_id": rid, "params": dict(PARAMS, system=SYSTEM,
             messages=[{"role": "user", "content": r.loc[rid, "review_text"]}])} for rid in ids]
    b = client.messages.batches.create(requests=reqs)
    s["batches"].append({"id": b.id, "attempt": attempt, "n": len(reqs), "collected": False})
    save_state(s)
    print(f"submitted batch {b.id}: {len(reqs)} requests, attempt {attempt}")


def items_of(text):
    d = parse_json(text)
    if isinstance(d, dict) and isinstance(d.get("data"), list):
        return d["data"]
    return None


def results_by_review():
    """Latest successful parse per review, plus attempt count."""
    best, attempts = {}, {}
    if RAW.exists():
        for line in open(RAW):
            d = json.loads(line)
            rid = d["review_id"]
            attempts[rid] = max(attempts.get(rid, 0), d["attempt"])
            if d.get("type") == "succeeded" and items_of(d.get("text")) is not None:
                best[rid] = d
    return best, attempts


def status():
    for b in load_state()["batches"]:
        x = client.messages.batches.retrieve(b["id"])
        c = x.request_counts
        print(b["id"], f"attempt {b['attempt']}", x.processing_status,
              f"processing={c.processing} succeeded={c.succeeded} errored={c.errored} "
              f"expired={c.expired} collected={b['collected']}")


def collect():
    s = load_state()
    for b in s["batches"]:
        if b["collected"]:
            continue
        x = client.messages.batches.retrieve(b["id"])
        if x.processing_status != "ended":
            print(b["id"], "not ended yet:", x.processing_status)
            return
        with open(RAW, "a") as f:
            for res in client.messages.batches.results(b["id"]):
                rec = {"review_id": res.custom_id, "attempt": b["attempt"], "batch": b["id"],
                       "type": res.result.type}
                if res.result.type == "succeeded":
                    m = res.result.message
                    rec.update(model=m.model, stop_reason=m.stop_reason,
                               text="".join(bl.text for bl in m.content if bl.type == "text"),
                               input_tokens=m.usage.input_tokens, output_tokens=m.usage.output_tokens)
                elif res.result.type == "errored":
                    rec["error"] = str(res.result.error)[:300]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        b["collected"] = True
        save_state(s)
        print("collected", b["id"])
    best, attempts = results_by_review()
    r = reviews()
    todo = [rid for rid, t in zip(r["review_id"], r["review_text"]) if t.strip()
            and rid not in best and attempts.get(rid, 0) < MAX_ATTEMPTS]
    if todo:
        submit(todo, max(attempts.get(rid, 0) for rid in todo) + 1, s)
    else:
        write_outputs()


def write_outputs():
    best, attempts = results_by_review()
    r = reviews()
    hotel = dict(zip(r["review_id"], r["Hotel_Name"]))
    rows = []
    for rid in r["review_id"]:
        if rid not in best:
            continue
        for i, it in enumerate(items_of(best[rid]["text"])):
            it = it if isinstance(it, dict) else {}
            rows.append({"review_id": rid, "hotel_name": hotel[rid], "sentence_index": i,
                         "sentence": it.get("sentence"), "language": it.get("language"),
                         "sentiment": it.get("sentiment"), "translation": it.get("translation"),
                         "category": it.get("category"), "topic": it.get("topic")})
    pd.DataFrame(rows).to_csv(OUT / "sentences_haiku.csv", index=False)
    summary(rows)


def summary(rows=None):
    if rows is None:
        rows = pd.read_csv(OUT / "sentences_haiku.csv").to_dict("records")
    best, attempts = results_by_review()
    r = reviews()
    recs = [json.loads(l) for l in open(RAW)]
    ok = [d for d in recs if d.get("type") == "succeeded"]
    tin = sum(d["input_tokens"] for d in ok)
    tout = sum(d["output_tokens"] for d in ok)
    non_empty = int((r["review_text"].str.strip() != "").sum())
    res = {
        "model_requested": MODEL, "models_returned": sorted({d["model"] for d in ok}),
        "params": {k: v for k, v in PARAMS.items() if k != "model"},
        "reviews_total": len(r), "reviews_empty_skipped": len(r) - non_empty,
        "reviews_parsed": len(best), "reviews_failed_after_retries": non_empty - len(best),
        "reviews_with_no_sentences": sum(1 for d in best.values() if not items_of(d["text"])),
        "sentences": len(rows),
        "requests_total": len(recs), "requests_by_type": pd.Series([d["type"] for d in recs]).value_counts().to_dict(),
        "stop_reasons": pd.Series([d.get("stop_reason") for d in ok]).value_counts().to_dict(),
        "input_tokens": tin, "output_tokens": tout,
        "cost_usd_batch": round((tin * BATCH_PRICE[0] + tout * BATCH_PRICE[1]) / 1e6, 4),
        "batches": load_state()["batches"],
    }
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def compare():
    """Haiku corpus output vs the April 2026 Gemini 2.5 Flash output (outputs/sentences.csv)
    -> outputs/haiku_corpus/comparison_april.json.
    Label rule (same as eval_agreement_vs_panel.py and the paper's tau_sent = 0.2):
    positive if sigma > 0.2, negative if sigma < -0.2, neutral otherwise (|sigma| = 0.2 is neutral).
    Sentence-level agreement is computed only on reviews that both runs split into the same
    number of sentences, pairing sentences by position."""
    import numpy as np
    from sklearn.metrics import cohen_kappa_score
    pol = lambda x: np.where(x > 0.2, "positive", np.where(x < -0.2, "negative", "neutral"))
    a = pd.read_csv("outputs/sentences.csv")
    h = pd.read_csv(OUT / "sentences_haiku.csv")
    h["sentiment"] = pd.to_numeric(h["sentiment"], errors="coerce")
    r = reviews()
    ca, ch = a.groupby("review_id").size(), h.groupby("review_id").size()
    both = ca.index.intersection(ch.index)
    same = [rid for rid in both if ca[rid] == ch[rid]]
    m = a[a["review_id"].isin(same)].sort_values(["review_id", "sentence_index"]).reset_index(drop=True)
    n = h[h["review_id"].isin(same)].sort_values(["review_id", "sentence_index"]).reset_index(drop=True)
    ok = n["sentiment"].notna() & m["sentiment"].notna()
    la, lh = pol(m.loc[ok, "sentiment"]), pol(n.loc[ok, "sentiment"])
    empty = sorted(set(r.loc[r["review_text"].str.strip() != "", "review_id"]) - set(h["review_id"]))
    share = lambda x: {k: round(float(v), 3) for k, v in pd.Series(pol(x.dropna())).value_counts(normalize=True).items()}
    out = {
        "label_rule": "positive if sigma > 0.2, negative if sigma < -0.2, else neutral (strict inequalities)",
        "sentences": {"april_gemini25": int(len(a)), "haiku55": int(len(h))},
        "mean_sentences_per_review": {"april_gemini25": round(len(a) / a["review_id"].nunique(), 2),
                                      "haiku55": round(len(h) / h["review_id"].nunique(), 2)},
        "reviews_in_both": int(len(both)),
        "reviews_same_sentence_count": int(len(same)),
        "reviews_same_sentence_count_pct": round(100 * len(same) / len(both), 1),
        "polarity_on_same_segmentation": {
            "n_sentences": int(ok.sum()), "agreement": round(float((la == lh).mean()), 3),
            "kappa": round(float(cohen_kappa_score(la, lh)), 3),
            "pearson_r": round(float(np.corrcoef(m.loc[ok, "sentiment"], n.loc[ok, "sentiment"])[0, 1]), 3)},
        "polarity_share": {"april_gemini25": share(a["sentiment"]), "haiku55": share(h["sentiment"])},
        "haiku_reviews_without_sentences": len(empty),
        "haiku_reviews_without_sentences_examples": [str(t)[:40] for t in
                                                     r.set_index("review_id").loc[empty[:10], "review_text"]],
        "non_english_sentences": {"april_gemini25": int((a["language"].fillna("en") != "en").sum()),
                                  "haiku55": int((h["language"].fillna("en") != "en").sum())},
    }
    (OUT / "comparison_april.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "submit":
        s = load_state()
        if s["batches"]:
            raise SystemExit("already submitted; use status/collect")
        r = reviews()
        submit([rid for rid, t in zip(r["review_id"], r["review_text"]) if t.strip()], 1, s)
    elif cmd == "status":
        status()
    elif cmd == "collect":
        collect()
    elif cmd == "summary":
        summary()
    elif cmd == "compare":
        compare()
