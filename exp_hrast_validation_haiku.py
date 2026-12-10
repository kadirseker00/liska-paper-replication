"""
Liska — HRAST validation, self-consistency, explainability and latency with Claude Haiku 5.5
(CIT R1, Dec 2026). Same design, sample, prompts and analysis as exp_hrast_validation.py;
only the evaluated model changes: every gemini-3.5-flash call of that script is sent to
claude-haiku-5-5 (adaptive thinking, effort medium; see haiku_batch.py). The comparison
systems are unchanged and their cached outputs are reused: Llama 3.3 70B (open model,
E2/E3) and the panel prompt with GPT-4o-mini and Llama 3.3 70B.

Stages (API calls need the system Python with the anthropic package; CLAUDE_API_KEY in .env):
    python3 exp_hrast_validation_haiku.py --stage main   # E1 (500) + E3 runs 1-2 (300) + E4 explain (150), one batch
    python3 exp_hrast_validation_haiku.py --stage e4d    # E4 deletion test (needs the explain results), one batch
    python3 exp_hrast_validation_haiku.py --stage lat    # latency: 50 whole reviews, real time, one request at a time
Analysis (needs sentence-transformers / RoBERTa, e.g. the project .venv):
    HF_HUB_OFFLINE=1 .venv/bin/python exp_hrast_validation_haiku.py --analyse
Outputs: outputs/haiku/hrast/ (raw.jsonl, sample.csv, labels.csv, results.json)
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd

import exp_hrast_validation as H
import haiku_batch as hb

HAIKU = hb.MODEL_LABEL
OUT = Path("outputs/haiku/hrast")
H.OUT, H.CACHE = OUT, OUT / "raw.jsonl"
H.GEMINI = HAIKU                     # stage_jobs/latency/analysis build Haiku jobs where the original used Gemini
H.MAX_TOKENS[HAIKU] = hb.PARAMS["max_tokens"]
SRC_CACHE = Path("outputs/hrast_validation/raw.jsonl")
LABEL_OLD, LABEL_NEW = "Gemini 3.5 Flash", "Claude Haiku 5.5"


def seed_cache():
    """Reuse the comparison systems' outputs (Llama, GPT-4o-mini) from the original run."""
    OUT.mkdir(parents=True, exist_ok=True)
    if H.CACHE.exists():
        return
    with open(SRC_CACHE) as src, open(H.CACHE, "w") as dst:
        n = 0
        for line in src:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r["model"] in (H.LLAMA, H.GPT):
                dst.write(line if line.endswith("\n") else line + "\n")
                n += 1
    print(f"seeded {n} Llama/GPT records from {SRC_CACHE}")


def record(job, res, workers=None):
    if res["type"] != "succeeded":
        return {**job, "response": {"error": res.get("error", res["type"])}}
    resp = {"content": res["text"], "model": res["model"], "provider": "Anthropic",
            "stop_reason": res["stop_reason"],
            "usage": {"prompt_tokens": res["input_tokens"], "completion_tokens": res["output_tokens"],
                      "cost": round(res["cost"], 6)},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if "latency_s" in res:
        resp.update(latency_s=res["latency_s"], attempts=[{"attempt": 1, "latency_s": res["latency_s"], "status": 200}],
                    workers=workers)
    return {**job, "response": resp}


def pending(jobs):
    done = {H.key(r) for r in H.read_cache() if "error" not in r["response"]}
    return [j for j in jobs if H.key(j) not in done]


def request(j):
    msgs, _ = H.messages_for(j["task"], j["text"])
    system, messages = hb.to_anthropic(msgs)
    return hb.params(messages, system)


def run_batch(name, jobs):
    jobs = pending(jobs)
    if not jobs:
        print(f"[{name}] nothing to do")
        return
    reqs = [(f"{name}-{i}", request(j)) for i, j in enumerate(jobs)]
    res = hb.run_batch(f"hrast_{name}", reqs)
    with H.CACHE.open("a") as f:
        for (cid, _), j in zip(reqs, jobs):
            f.write(json.dumps(record(j, res.get(cid, {"type": "missing"}))) + "\n")


def run_latency():
    jobs = pending(H.latency_review_jobs())
    print(f"[lat] {len(jobs)} real-time calls, one at a time")
    with H.CACHE.open("a") as f:
        for n, j in enumerate(jobs, 1):
            f.write(json.dumps(record(j, hb.call_realtime(request(j)), workers=1)) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"  {n}/{len(jobs)}")


def fig4_log_odds_haiku():
    """fig4_log_odds() of the original script on the Haiku corpus output."""
    from make_real_figures import HOTEL_NAME, DROP_FROM, DROP_TO
    reviews = pd.read_csv("outputs/reviews.csv", parse_dates=["Review_Date"])
    sents = pd.read_csv("outputs/haiku_corpus/sentences_haiku.csv")
    reviews = reviews[(reviews["Hotel_Name"] == HOTEL_NAME) & ~reviews["Review_Date"].between(DROP_FROM, DROP_TO)]
    sents = sents[sents["review_id"].isin(reviews["review_id"])].copy()
    sents["label"] = pd.to_numeric(sents["sentiment"], errors="coerce").map(H.lab)
    text = sents["translation"].where(sents["translation"].notna() & (sents["translation"].astype(str).str.strip() != ""),
                                      sents["sentence"])
    r = H.log_odds(text[sents["label"] == "positive"], text[sents["label"] == "negative"])
    r["n"] = sents["label"].value_counts().to_dict()
    mp = H.topic_to_category(sents["topic"].dropna().astype(str).tolist())
    sents["cat"] = sents["topic"].map(mp)
    ct = pd.crosstab(sents["cat"], sents["label"], normalize="index").round(3)
    r["category_polarity_share"] = ct.to_dict(orient="index")
    r["category_n"] = sents["cat"].value_counts().to_dict()
    return r


def analyse(s, population, n_pool):
    H.fig4_log_odds = fig4_log_odds_haiku
    H.analyse(s, population, n_pool)
    for name in ("results.json", "labels.csv"):
        p = OUT / name
        p.write_text(p.read_text().replace(LABEL_OLD, LABEL_NEW))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "e4d", "lat"])
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    seed_cache()
    s, population, n_pool = H.build_sample()
    s.to_csv(OUT / "sample.csv", index=False)
    print(f"sample: {len(s)} sentences, C={int(s['in_C'].sum())}, X={int(s['in_X'].sum())}")
    if args.stage == "main":
        run_batch("main", H.stage_jobs("e1", s) + H.stage_jobs("e3g", s) + H.stage_jobs("e4x", s))
    elif args.stage == "e4d":
        run_batch("e4d", H.stage_jobs("e4d", s))
    elif args.stage == "lat":
        run_latency()
    if args.analyse:
        analyse(s, population, n_pool)


if __name__ == "__main__":
    main()
