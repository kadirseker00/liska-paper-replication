"""
Liska — validation against human labels, self-consistency, open-model comparison
and explainability (CIT R1, Referee items R3.1b part B, R3.1c, R2.4a/b, R3.5).

Gold standard: HRAST (Kaggle; Booking.com reviews of 42 hotels in Naples, Salzburg,
Barcelona and Copenhagen; 23,113 sentences with human polarity and aspect labels;
CC BY-NC 4.0), file data/absa/HRAST.csv. HRAST holds isolated sentences only (no
review, hotel or city fields), so every sentence is sent on its own.

Sample S (seed 42): stratified 200 positive / 200 negative / 100 neutral human
labels, after removing duplicated texts and the 4 sentences with two polarity
labels. Neutral is over-sampled (3.4 % of HRAST); prevalence-weighted accuracy is
reported next to the plain metrics.

Experiments (all through OpenRouter, temperature 0):
  E1  pipe   Liska pipeline instruction (Appendix B, unchanged), request built as in
             the pipeline: "<instruction>\n\nReview:\n<sentence>"; google/gemini-3.5-flash
             (gemini-2.5-flash, used for the corpus, was retired on 2026-12-01).
             Scored against the human labels with VADER and RoBERTa as baselines.
  E2  pipe   same instruction with meta-llama/llama-3.3-70b-instruct (open weights).
      panel  LLM-panel prompt (Appendix A) with gpt-4o-mini and llama-3.3-70b: how well
             the reference used in Table 2 agrees with human labels (Claude 3.5 Haiku,
             the third panel member, is no longer available).
  E3  repeated runs of `pipe`: Gemini runs 1-2 on subset C (150 of S, 60/60/30),
      Llama runs 1-4 on S. Fleiss' kappa, unanimity, score SD across runs.
  E4  explain  Gemini returns a score and the verbatim evidence span(s) for 150 polar
             sentences (subset X of S, 75/75). Spans are checked against the text;
             the sentence is then re-scored with the pipeline instruction after
             deleting (a) the evidence spans, (b) a random span of equal word length
             (control).
      log-odds  distinctive words of positive vs negative sentences in the Fig. 4
             corpus (Gemini 2.5 Flash labels; informative-Dirichlet log-odds, Monroe
             et al. 2008). No API calls.

Run from the code/ directory (needs OPENROUTER_API_KEY in .env):
    .venv/bin/python exp_hrast_validation.py --stage pilot|e1|e2|e3l|e3g|e4x|e4d
    HF_HUB_OFFLINE=1 .venv/bin/python exp_hrast_validation.py --analyse
Every stage checks the OpenRouter balance first and is skipped if the estimated
cost would leave less than BUDGET_RESERVE USD.
"""
import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from eval_agreement_vs_panel import scores

GEMINI, LLAMA, GPT = "google/gemini-3.5-flash", "meta-llama/llama-3.3-70b-instruct", "openai/gpt-4o-mini"
SEED, WORKERS = 42, 3
N_STRATA = {"positive": 200, "negative": 200, "neutral": 100}
N_C = {"positive": 60, "negative": 60, "neutral": 30}
N_X = {"positive": 75, "negative": 75}
MAX_TOKENS = {GEMINI: 8000, LLAMA: 1500, GPT: 1500}
PANEL_MAX_TOKENS = 120  # as in the original panel run (Appendix A)
SENT_THRESH = 0.2
BUDGET_RESERVE = 0.25
CATS = ["Room", "Staff", "Food", "Location", "Facilities", "Value", "Overall"]
LABELS = ["negative", "neutral", "positive"]
OUT = Path("outputs/hrast_validation")
CACHE = OUT / "raw.jsonl"
URL = "https://openrouter.ai/api/v1"

# Appendix B, verbatim from hotel_selection_from_515k.ipynb (leading newline included)
PIPELINE_INSTRUCTION = '''
You are an advanced language analysis engine designed to process
customer reviews about businesses.

Task: Identify specific strengths or weaknesses of a business
as reflected in each sentence of a review.

Step 1: Break the review into individual sentences.
Step 2: For each sentence, determine:
- language using ISO639-1 code
- sentiment score between -1 and 1
- translation if the sentence is not English
Step 3: Identify the business-related topic.
Step 4: Identify the business category using max 2 words.

Strict rules for topic extraction:
1. Emphasize business feature relationships.
2. Single topic only, no conjunctions.
3. Maximum 5 words.
4. Specific business features only.
5. Empty string if no topic exists.
6. Do not include subjective opinion words inside topic.

Return valid JSON only, with this exact schema:
{
  "data": [
    {
      "sentence": "string",
      "language": "string",
      "sentiment": 0.0,
      "translation": "string",
      "category": "string",
      "topic": "string"
    }
  ]
}
'''

# Appendix A, verbatim from sentiment_and_absa.ipynb
PANEL_PROMPT = """You are an expert hospitality review annotator.

For the given hotel review sentence, output ONLY a JSON object with:
{
  "sentiment": <float between -1.0 and 1.0>,
  "sentiment_label": <"positive" | "neutral" | "negative">,
  "category": <one of: Room | Staff | Food | Location | Facilities | Value | Overall>,
  "topic": <specific topic in max 5 words, e.g. "bed comfort", "breakfast quality">
}

Sentiment rules:
- Positive (> 0.2):       praise, satisfaction, compliment
- Negative (< -0.2):      complaint, dissatisfaction, criticism
- Neutral (-0.2 to 0.2):  factual, mixed, ambiguous

Category rules — pick the SINGLE best match:
- Room:       physical room features (bed, bathroom, noise, cleanliness, AC, decor)
- Staff:      any staff interaction (reception, concierge, housekeeping, check-in)
- Food:       food & beverage (breakfast, restaurant, bar, coffee, meals)
- Location:   geographic aspects (transport, proximity, parking, area)
- Facilities: hotel amenities (gym, pool, spa, wifi, lift, elevator)
- Value:      pricing & money (price, fees, charges, value for money)
- Overall:    general experience not fitting above categories

Output ONLY the JSON. No explanation, no markdown."""

EXPLAIN_PROMPT = (
    "You explain the sentiment of a hotel review sentence.\n"
    'Return only JSON: {"sentiment": <float in [-1, 1]>, "evidence": [<string>, ...]}\n'
    "sentiment: negative below -0.2, neutral between -0.2 and 0.2, positive above 0.2.\n"
    "evidence: the shortest word sequences, copied exactly from the sentence, that determine "
    "the sentiment. Use an empty list if the sentence is neutral."
)

# HRAST aspects -> the seven canonical categories (rules of Appendix A)
ASPECT_TO_CAT = {
    "Room": "Room", "Bed": "Room", "Bathroom/Shower (toilet)": "Room", "Comfort": "Room",
    "Noise": "Room", "Clean": "Room", "View (Balcony)": "Room",
    "Staff": "Staff", "Reception-checkin": "Staff",
    "Breakfast": "Food", "Restaurant (dinner)": "Food", "Bar": "Food",
    "Location": "Location", "Parking": "Location", "Beach": "Location",
    "Facilities/Amenities": "Facilities", "Pool": "Facilities", "Lift": "Facilities", "Wi-Fi": "Facilities",
    "Value for money": "Value", "Generic": "Overall",
}


# ---------------------------------------------------------------- sample
def load_hrast():
    d = pd.read_csv("data/absa/HRAST.csv")
    d["Location"] = pd.to_numeric(d["Location"], errors="coerce").fillna(0).astype(int)
    pol = d[["positive", "negative", "neutral"]]
    d = d[pol.sum(axis=1) == 1]
    d = d[~d["review"].duplicated(keep=False)].copy()
    d["gold"] = d[["positive", "negative", "neutral"]].idxmax(axis=1)
    d["gold_cats"] = d[list(ASPECT_TO_CAT)].apply(
        lambda r: sorted({ASPECT_TO_CAT[a] for a, v in r.items() if v == 1}), axis=1)
    return d.rename(columns={"id": "sid", "review": "sentence"})


def strat(df, n, seed):
    rng = np.random.default_rng(seed)
    parts = [df[df["gold"] == lab].iloc[rng.permutation(int((df["gold"] == lab).sum()))[:k]]
             for lab, k in n.items()]
    return pd.concat(parts).sort_values("sid")


def build_sample():
    d = load_hrast()
    s = strat(d, N_STRATA, SEED)
    s["in_C"] = s["sid"].isin(strat(s, N_C, SEED + 1)["sid"])
    s["in_X"] = s["sid"].isin(strat(s, N_X, SEED + 2)["sid"])
    population = (d["gold"].value_counts(normalize=True)).to_dict()
    return s.reset_index(drop=True), population, len(d)


# ---------------------------------------------------------------- API
def headers():
    return {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}


def balance():
    import requests
    d = requests.get(f"{URL}/credits", headers=headers(), timeout=30).json()["data"]
    return d["total_credits"] - d["total_usage"]


def call(model, messages, max_tokens, json_mode, retries=4):
    import requests
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "usage": {"include": True}}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    # Latency (R2.6): wall-clock seconds of each HTTP attempt, back-off sleeps excluded.
    attempts = []
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            resp = requests.post(f"{URL}/chat/completions", headers=headers(), json=body, timeout=180)
            dt = time.perf_counter() - t0
            if resp.status_code != 200:
                attempts.append({"attempt": attempt + 1, "latency_s": round(dt, 3), "status": resp.status_code})
                raise RuntimeError(f"{resp.status_code}: {resp.text[:300]}")
            out = resp.json()
            attempts.append({"attempt": attempt + 1, "latency_s": round(dt, 3), "status": 200})
            return {"content": out["choices"][0]["message"]["content"], "model": out.get("model"),
                    "provider": out.get("provider"), "usage": out.get("usage"), "id": out.get("id"),
                    "latency_s": round(dt, 3), "attempts": attempts,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "workers": WORKERS}
        except Exception as exc:  # noqa: BLE001
            if not attempts or attempts[-1]["attempt"] != attempt + 1:
                attempts.append({"attempt": attempt + 1, "latency_s": round(time.perf_counter() - t0, 3),
                                 "status": "exception"})
            if attempt == retries - 1:
                return {"error": str(exc), "attempts": attempts}
            time.sleep(2 ** attempt)


def messages_for(task, text):
    if task == "pipe":
        return [{"role": "user", "content": f"{PIPELINE_INSTRUCTION}\n\nReview:\n{text}"}], False
    if task == "panel":
        return [{"role": "system", "content": PANEL_PROMPT}, {"role": "user", "content": f"Sentence: {text}"}], False
    if task == "explain":
        return [{"role": "system", "content": EXPLAIN_PROMPT}, {"role": "user", "content": f"Sentence: {text}"}], True
    raise ValueError(task)


def read_cache():
    recs = []
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            try:
                recs.append(json.loads(line))
            except ValueError:
                continue  # an interrupted write; the job is simply re-run
    return recs


def key(j):
    return (j["task"], j["model"], j["run"], j["sid"], j["variant"], j["text"])


def unit_cost(model, task, default):
    c = [r["response"]["usage"]["cost"] for r in read_cache()
         if r["model"] == model and r["task"] == task and "usage" in r["response"]
         and (r["response"]["usage"] or {}).get("cost") is not None]
    return float(np.mean(c)) if len(c) >= 5 else default


def run_jobs(jobs, label):
    OUT.mkdir(parents=True, exist_ok=True)
    done = {key(r) for r in read_cache() if "error" not in r["response"]}
    jobs = [j for j in jobs if key(j) not in done]
    if not jobs:
        print(f"[{label}] nothing to do")
        return
    est = sum(unit_cost(j["model"], j["task"], 0.005 if j["model"] == GEMINI else 0.0005) for j in jobs)
    bal = balance()
    print(f"[{label}] {len(jobs)} calls, estimated {est:.2f} USD, balance {bal:.2f} USD")
    if bal - est < BUDGET_RESERVE:
        print(f"[{label}] SKIPPED: not enough credit")
        return

    def work(j):
        msgs, js = messages_for(j["task"], j["text"])
        mt = PANEL_MAX_TOKENS if j["task"] == "panel" else MAX_TOKENS[j["model"]]
        return {**j, "response": call(j["model"], msgs, mt, js)}

    with ThreadPoolExecutor(WORKERS) as ex, CACHE.open("a") as f:
        for n, rec in enumerate(ex.map(work, jobs), 1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)}")
    print(f"[{label}] done, balance {balance():.2f} USD")


def job(task, model, run, row, text=None, variant="orig"):
    return {"task": task, "model": model, "run": run, "sid": int(row["sid"]), "variant": variant,
            "text": row["sentence"] if text is None else text}


def stage_jobs(stage, s):
    rows = list(s.to_dict("records"))
    if stage == "pilot":
        return [job("pipe", m, 0, r) for m in (GEMINI, LLAMA) for r in rows[:10]]
    if stage == "e1":
        return [job("pipe", GEMINI, 0, r) for r in rows]
    if stage == "e2":
        return ([job("pipe", LLAMA, 0, r) for r in rows]
                + [job("panel", m, 0, r) for m in (GPT, LLAMA) for r in rows])
    if stage == "e3l":
        return [job("pipe", LLAMA, k, r) for k in range(1, 5) for r in rows]
    if stage == "e3g":
        return [job("pipe", GEMINI, k, r) for k in (1, 2) for r in rows if r["in_C"]]
    if stage == "e4x":
        return [job("explain", GEMINI, 0, r) for r in rows if r["in_X"]]
    if stage == "e4d":
        return deletion_jobs(s)
    if stage == "lat":
        return latency_review_jobs()
    raise ValueError(stage)


# ---------------------------------------------------------------- parsing
def parse_json(text):
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, re.S)
        return json.loads(m.group(0)) if m else None


def lab(x):
    if x is None or pd.isna(x):
        return None
    return "positive" if x > SENT_THRESH else ("negative" if x < -SENT_THRESH else "neutral")


def parse_record(r):
    """One cached record -> dict with score/label/topic (pipe), or score/label/category (panel),
    or score/evidence (explain). Returns None on failure."""
    if "error" in r["response"]:
        return None
    try:
        j = parse_json(r["response"]["content"])
        if r["task"] == "pipe":
            segs = [x for x in j["data"] if x.get("sentiment") is not None]
            if not segs:
                return None
            sc = [float(x["sentiment"]) for x in segs]
            main = max(segs, key=lambda x: abs(float(x["sentiment"])))
            topic = main.get("topic") or next((x.get("topic") for x in segs if x.get("topic")), "")
            return {"score": float(np.mean(sc)), "n_segments": len(segs), "topic": topic}
        if r["task"] == "panel":
            lbl = str(j.get("sentiment_label", "")).lower() or lab(float(j["sentiment"]))
            return {"score": float(j["sentiment"]), "label_model": lbl, "category": j.get("category")}
        if r["task"] == "explain":
            ev = j.get("evidence") or []
            return {"score": float(j["sentiment"]), "evidence": [str(e) for e in ev if str(e).strip()]}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def parsed_table():
    rows = []
    for r in read_cache():
        p = parse_record(r)
        rows.append({k: r[k] for k in ("task", "model", "run", "sid", "variant")}
                    | {"ok": p is not None, "cost": ((r["response"].get("usage") or {}).get("cost")),
                       "provider": r["response"].get("provider")} | (p or {}))
    df = pd.DataFrame(rows)
    # keep the last successful record per key
    df = df.sort_values("ok").drop_duplicates(["task", "model", "run", "sid", "variant"], keep="last")
    df["label"] = df["score"].map(lab) if "score" in df else None
    return df


# ---------------------------------------------------------------- deletion test (E4)
def strip_spans(sentence, spans):
    out = sentence
    for sp in sorted(spans, key=len, reverse=True):
        i = out.lower().find(sp.lower())
        if i >= 0:
            out = out[:i] + " " + out[i + len(sp):]
    return re.sub(r"\s+", " ", out).strip(" ,.;:-")


def random_span_deletion(sentence, spans, seed):
    """Delete a random contiguous run of words with the same total word count as the
    evidence, avoiding evidence words where possible."""
    words = sentence.split()
    k = sum(len(sp.split()) for sp in spans)
    if k == 0 or k >= len(words):
        return None
    ev_words = {w.lower().strip(".,!?;:") for sp in spans for w in sp.split()}
    rng = np.random.default_rng(seed)
    starts = list(range(0, len(words) - k + 1))
    clean = [i for i in starts if not ({w.lower().strip(".,!?;:") for w in words[i:i + k]} & ev_words)]
    i = int(rng.choice(clean if clean else starts))
    return re.sub(r"\s+", " ", " ".join(words[:i] + words[i + k:])).strip(" ,.;:-")


def deletion_inputs(s):
    p = parsed_table()
    ex = p[(p["task"] == "explain") & p["ok"]].set_index("sid")
    out = []
    for r in s[s["in_X"]].to_dict("records"):
        if r["sid"] not in ex.index:
            continue
        e = ex.loc[r["sid"]]
        if lab(e["score"]) == "neutral" or not e["evidence"]:
            continue
        found = [sp for sp in e["evidence"] if sp.lower() in r["sentence"].lower()]
        if not found:
            continue
        ev = strip_spans(r["sentence"], found)
        ctl = random_span_deletion(r["sentence"], found, SEED + int(r["sid"]))
        out.append({**r, "evidence": found, "del_evidence": ev, "del_random": ctl})
    return out


def deletion_jobs(s):
    jobs = []
    for r in deletion_inputs(s):
        if r["del_evidence"] and len(r["del_evidence"].split()) >= 1:
            jobs.append(job("pipe", GEMINI, 0, r, r["del_evidence"], "del_evidence"))
        if r["del_random"]:
            jobs.append(job("pipe", GEMINI, 0, r, r["del_random"], "del_random"))
    return jobs


# ---------------------------------------------------------------- latency (R2.6)
N_LAT_REVIEWS = 50


def latency_review_jobs():
    """Timing-only run: whole reviews of the London corpus (outputs/reviews.csv, the
    text the pipeline received) sent with the Appendix B instruction, as in the pipeline."""
    r = pd.read_csv("outputs/reviews.csv")
    r = r[r["review_text"].notna() & (r["review_text"].astype(str).str.strip() != "")]
    pick = r.iloc[np.random.default_rng(SEED).permutation(len(r))[:N_LAT_REVIEWS]]
    return [{"task": "pipe", "model": GEMINI, "run": 0, "sid": int(str(x["review_id"])[1:]),
             "variant": "whole_review", "text": str(x["review_text"])} for x in pick.to_dict("records")]


def latency_summary():
    rows = []
    for r in read_cache():
        resp = r["response"]
        if "latency_s" not in resp:
            continue
        kind = ("whole review" if r["variant"] == "whole_review"
                else "single sentence, explanation prompt" if r["task"] == "explain"
                else "single sentence, Liska instruction" if r["task"] == "pipe"
                else "single sentence, panel prompt")
        u = resp.get("usage") or {}
        rows.append({"kind": kind, "model": r["model"], "latency": resp["latency_s"], "chars": len(r["text"]),
                     "completion": u.get("completion_tokens"),
                     "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                     "retried": len(resp.get("attempts", [])) > 1, "date": resp.get("timestamp", "")[:10],
                     "workers": resp.get("workers")})
    if not rows:
        return None
    d = pd.DataFrame(rows)
    out = {}
    for (kind, model), g in d.groupby(["kind", "model"]):
        out[f"{kind} | {model}"] = {
            "n": int(len(g)), "median_s": round(float(g["latency"].median()), 2),
            "p90_s": round(float(g["latency"].quantile(0.9)), 2), "mean_s": round(float(g["latency"].mean()), 2),
            "max_s": round(float(g["latency"].max()), 2),
            "median_input_chars": int(g["chars"].median()),
            "median_completion_tokens": float(g["completion"].median()),
            "median_reasoning_tokens": float(g["reasoning"].dropna().median()) if g["reasoning"].notna().any() else None,
            "n_with_retries": int(g["retried"].sum()), "dates": sorted(g["date"].unique().tolist()),
            "concurrent_requests": sorted(g["workers"].dropna().unique().tolist())}
    return out


# ---------------------------------------------------------------- analysis helpers
def fleiss_kappa(table):
    """table: n_items x n_categories counts (equal raters per item)."""
    table = np.asarray(table, float)
    n = table.sum(axis=1)[0]
    p_j = table.sum(axis=0) / table.sum()
    P_i = (np.sum(table ** 2, axis=1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), np.sum(p_j ** 2)
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else 1.0


def consistency(p, model, sids, runs):
    q = p[(p["task"] == "pipe") & (p["model"] == model) & (p["variant"] == "orig") & p["run"].isin(runs)
          & p["sid"].isin(sids) & p["ok"]]
    w = q.pivot_table(index="sid", columns="run", values="score", aggfunc="first").dropna()
    if w.shape[1] < 2 or w.empty:
        return {"model": model, "runs": int(w.shape[1]), "n_sentences": 0}
    labs = w.map(lab)
    counts = np.stack([(labs == l).sum(axis=1).values for l in LABELS], axis=1)
    pair = [cohen_kappa_score(labs[a], labs[b]) for a, b in combinations(w.columns, 2)]
    return {"model": model, "runs": len(runs), "n_sentences": int(len(w)),
            "fleiss_kappa": round(fleiss_kappa(counts), 3),
            "mean_pairwise_cohen_kappa": round(float(np.mean(pair)), 3),
            "min_pairwise_cohen_kappa": round(float(np.min(pair)), 3),
            "unanimous_label_pct": round(100 * float((labs.nunique(axis=1) == 1).mean()), 1),
            "identical_score_pct": round(100 * float((w.nunique(axis=1) == 1).mean()), 1),
            "mean_score_sd": round(float(w.std(axis=1, ddof=0).mean()), 4),
            "max_score_range": round(float((w.max(axis=1) - w.min(axis=1)).max()), 3)}


def weighted_accuracy(y_true, y_pred, population):
    y_true, y_pred = pd.Series(list(y_true)), pd.Series(list(y_pred))
    rec = {c: float((y_pred[y_true == c] == c).mean()) for c in population if (y_true == c).any()}
    return round(sum(population[c] * rec[c] for c in rec) / sum(population[c] for c in rec), 3)


def topic_to_category(topics):
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    model = SentenceTransformer("BAAI/bge-small-en")
    uniq = sorted({t for t in topics if isinstance(t, str) and t.strip()})
    if not uniq:
        return {}
    sim = cosine_similarity(model.encode(uniq, normalize_embeddings=True),
                            model.encode(CATS, normalize_embeddings=True))
    return {t: CATS[i] for t, i in zip(uniq, sim.argmax(axis=1))}


def baselines(sentences):
    from transformers import pipeline as hf_pipeline
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader = SentimentIntensityAnalyzer()
    rob = hf_pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                      truncation=True, max_length=512)
    return ([lab(vader.polarity_scores(t)["compound"]) for t in sentences],
            [rob(t)[0]["label"].lower() for t in sentences])


STOP = set("""a an the and or but if of to in on at for with from by as is are was were be been being it its
this that these those there here i we you he she they me us our your my his her their them do does did
done have has had not no so very too also just than then into out up down over all any some such only
own same can will would could should may might must one two s t room hotel stay""".split())
KEEP_NEG = {"not", "no"}  # negators are kept as tokens


def tokens(text):
    return [w for w in re.findall(r"[a-z']+", str(text).lower()) if (w not in STOP or w in KEEP_NEG) and len(w) > 1]


def log_odds(pos_texts, neg_texts, top=15, min_count=10):
    """Informative-Dirichlet log-odds with z-scores (Monroe, Colaresi & Quinn 2008)."""
    cp, cn = Counter(), Counter()
    for t in pos_texts:
        cp.update(tokens(t))
    for t in neg_texts:
        cn.update(tokens(t))
    prior = cp + cn
    a0 = sum(prior.values())
    npos, nneg = sum(cp.values()), sum(cn.values())
    res = []
    for w, a in prior.items():
        if a < min_count:
            continue
        lp = np.log((cp[w] + a) / (npos + a0 - cp[w] - a))
        ln = np.log((cn[w] + a) / (nneg + a0 - cn[w] - a))
        var = 1 / (cp[w] + a) + 1 / (cn[w] + a)
        res.append((w, (lp - ln) / np.sqrt(var), cp[w], cn[w]))
    res.sort(key=lambda x: x[1])
    fmt = lambda xs: [{"term": w, "z": round(float(z), 2), "n_pos": a, "n_neg": b} for w, z, a, b in xs]
    return {"positive": fmt(res[::-1][:top]), "negative": fmt(res[:top])}


# ---------------------------------------------------------------- analysis
def analyse(s, population, n_pool):
    p = parsed_table()
    res = {"gold": "HRAST human labels (Kaggle, CC BY-NC 4.0)", "n_pool_after_cleaning": int(n_pool),
           "population_share": {k: round(v, 4) for k, v in population.items()},
           "sample": s["gold"].value_counts().to_dict(), "threshold": SENT_THRESH}
    res["calls"] = {f"{t}|{m}": {"n": int(len(g)), "parsed": int(g["ok"].sum()),
                                 "mean_cost_usd": round(float(g["cost"].dropna().mean()), 5) if g["cost"].notna().any() else None,
                                 "total_cost_usd": round(float(g["cost"].dropna().sum()), 3)}
                    for (t, m), g in p.groupby(["task", "model"])}

    df = s.copy()
    def col(task, model, run=0, field="label"):
        q = p[(p["task"] == task) & (p["model"] == model) & (p["run"] == run) & (p["variant"] == "orig") & p["ok"]]
        return df["sid"].map(q.set_index("sid")[field]) if len(q) else pd.Series(None, index=df.index)

    systems = {"Liska (Gemini 3.5 Flash)": col("pipe", GEMINI), "Liska (Llama 3.3 70B)": col("pipe", LLAMA),
               "Panel prompt: GPT-4o-mini": col("panel", GPT), "Panel prompt: Llama 3.3 70B": col("panel", LLAMA)}
    vl, rl = baselines(df["sentence"].tolist())
    systems["VADER"], systems["RoBERTa"] = pd.Series(vl, index=df.index), pd.Series(rl, index=df.index)
    for name, ser in systems.items():
        df[name] = ser

    sent = {}
    for name in systems:
        m = df[name].notna()
        if m.sum() == 0:
            continue
        r = scores(df.loc[m, "gold"], df.loc[m, name], LABELS)
        r["coverage"] = int(m.sum())
        r["prevalence_weighted_accuracy"] = weighted_accuracy(df.loc[m, "gold"], df.loc[m, name], population)
        r["confusion"] = pd.crosstab(df.loc[m, "gold"], df.loc[m, name]).to_dict()
        sent[name] = r
    res["sentiment_vs_human"] = sent

    # two-member panel: agreement between the reproducible panel members
    g, l = df["Panel prompt: GPT-4o-mini"], df["Panel prompt: Llama 3.3 70B"]
    m = g.notna() & l.notna()
    if m.any():
        res["panel_gpt_vs_llama_kappa"] = round(float(cohen_kappa_score(g[m], l[m])), 3)
        agree = m & (g == l)
        res["panel_agreed_subset_vs_human"] = {"n": int(agree.sum()),
                                               "accuracy": round(float((g[agree] == df.loc[agree, "gold"]).mean()), 3)}

    # category (secondary): hit if predicted category is one of the gold categories
    cats = {}
    for name, task, model in (("Liska (Gemini 3.5 Flash)", "pipe", GEMINI), ("Liska (Llama 3.3 70B)", "pipe", LLAMA)):
        t = col(task, model, field="topic")
        mp = topic_to_category(t.dropna().tolist())
        df[f"{name} category"] = t.map(mp)
    for name, task, model in (("Panel prompt: GPT-4o-mini", "panel", GPT), ("Panel prompt: Llama 3.3 70B", "panel", LLAMA)):
        df[f"{name} category"] = col(task, model, field="category")
    has_gold = df["gold_cats"].map(len) > 0
    for name in systems:
        c = f"{name} category"
        if c not in df:
            continue
        m = df[c].notna() & has_gold
        if m.any():
            hit = [pc in gc for pc, gc in zip(df.loc[m, c], df.loc[m, "gold_cats"])]
            single = m & (df["gold_cats"].map(len) == 1)
            hit1 = [pc in gc for pc, gc in zip(df.loc[single, c], df.loc[single, "gold_cats"])]
            cats[name] = {"n": int(m.sum()), "hit_rate": round(float(np.mean(hit)), 3),
                          "n_single_aspect": int(single.sum()),
                          "hit_rate_single_aspect": round(float(np.mean(hit1)), 3) if hit1 else None}
    res["category_hit_rate_vs_human_aspects"] = cats

    # E3 self-consistency
    cons = []
    if (p["model"] == GEMINI).any():
        cons.append(consistency(p, GEMINI, s.loc[s["in_C"], "sid"], [0, 1, 2]))
    if (p["model"] == LLAMA).any():
        cons.append(consistency(p, LLAMA, s["sid"], [0, 1, 2, 3, 4]))
    res["self_consistency"] = [c for c in cons if c["n_sentences"] > 0]
    acc_runs = {}
    for model, runs, sids in ((GEMINI, [0, 1, 2], s.loc[s["in_C"], "sid"]), (LLAMA, range(5), s["sid"])):
        accs = []
        for k in runs:
            ser = col("pipe", model, k)
            m = ser.notna() & df["sid"].isin(sids)
            if m.sum():
                accs.append(round(float((ser[m] == df.loc[m, "gold"]).mean()), 3))
        acc_runs[model] = accs
    res["accuracy_per_run"] = acc_runs

    # segmentation: single HRAST sentence returned as several segments
    q = p[(p["task"] == "pipe") & (p["variant"] == "orig") & p["ok"]]
    res["pipe_multi_segment_pct"] = {m: round(100 * float((g["n_segments"] > 1).mean()), 1) for m, g in q.groupby("model")}

    # E4 explainability
    res["explain"] = explain_analysis(s, p, df)
    res["log_odds_fig4_corpus"] = fig4_log_odds()
    res["latency"] = latency_summary()

    keep = ["sid", "sentence", "gold", "gold_cats", "in_C", "in_X"] + list(systems) + [c for c in df if c.endswith(" category")]
    df[keep].to_csv(OUT / "labels.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


def explain_analysis(s, p, df):
    ex = p[(p["task"] == "explain") & p["ok"]].set_index("sid")
    if ex.empty:
        return None
    X = s[s["in_X"]].set_index("sid")
    out = {"n_requested": int(len(X)), "n_parsed": int(len(ex))}
    sents = X.loc[ex.index, "sentence"]
    exl = ex["score"].map(lab)
    pipe = df.set_index("sid")["Liska (Gemini 3.5 Flash)"]
    out["explain_label_vs_pipeline_label_agreement"] = round(float((exl == pipe.loc[ex.index]).mean()), 3)
    out["explain_label_vs_human"] = round(float((exl == X.loc[ex.index, "gold"]).mean()), 3)
    spans = [(sid, sp) for sid, ev in ex["evidence"].items() for sp in ev]
    exact = [sp in sents[sid] for sid, sp in spans]
    ci = [sp.lower() in sents[sid].lower() for sid, sp in spans]
    out["n_spans"] = len(spans)
    out["spans_verbatim_pct"] = round(100 * float(np.mean(exact)), 1) if spans else None
    out["spans_verbatim_case_insensitive_pct"] = round(100 * float(np.mean(ci)), 1) if spans else None
    polar = ex[exl.isin(["positive", "negative"])]
    out["polar_with_evidence_pct"] = round(100 * float((polar["evidence"].map(len) > 0).mean()), 1)
    share = [sum(len(sp.split()) for sp in ev) / max(1, len(sents[sid].split())) for sid, ev in polar["evidence"].items() if ev]
    out["evidence_word_share_median"] = round(float(np.median(share)), 3) if share else None
    out["evidence_words_median"] = float(np.median([sum(len(sp.split()) for sp in ev) for ev in polar["evidence"] if ev]))
    # most frequent evidence words per polarity
    for pol in ("positive", "negative"):
        c = Counter(w for ev in ex.loc[exl == pol, "evidence"] for sp in ev for w in tokens(sp))
        out[f"top_evidence_words_{pol}"] = c.most_common(20)
    neg_marker = sum(any(re.search(r"\b(not|no|never|n't|nothing|without)\b", sp.lower()) for sp in ev)
                     for ev in ex.loc[exl == "negative", "evidence"])
    out["negative_evidence_with_negator_pct"] = round(100 * neg_marker / max(1, int((exl == "negative").sum())), 1)

    # deletion test
    d = p[(p["task"] == "pipe") & (p["model"] == GEMINI) & (p["run"] == 0) & p["ok"]]
    orig = d[d["variant"] == "orig"].set_index("sid")
    dt = {}
    for v in ("del_evidence", "del_random"):
        q = d[d["variant"] == v].set_index("sid")
        both = q.index.intersection(orig.index)
        both = [i for i in both if orig.at[i, "label"] in ("positive", "negative")]
        if not both:
            continue
        o, n = orig.loc[both], q.loc[both]
        dt[v] = {"n": len(both),
                 "label_changed_pct": round(100 * float((o["label"] != n["label"]).mean()), 1),
                 "to_neutral_pct": round(100 * float((n["label"] == "neutral").mean()), 1),
                 "flipped_polarity_pct": round(100 * float(((o["label"] != n["label"]) & (n["label"] != "neutral")).mean()), 1),
                 "mean_abs_score_drop": round(float((o["score"].abs() - n["score"].abs()).mean()), 3)}
    if "del_evidence" in dt and "del_random" in dt:
        a = d[d["variant"] == "del_evidence"].set_index("sid")
        b = d[d["variant"] == "del_random"].set_index("sid")
        both = [i for i in a.index.intersection(b.index).intersection(orig.index) if orig.at[i, "label"] in ("positive", "negative")]
        dt["paired"] = {"n": len(both),
                        "evidence_changed_pct": round(100 * float((a.loc[both, "label"] != orig.loc[both, "label"]).mean()), 1),
                        "random_changed_pct": round(100 * float((b.loc[both, "label"] != orig.loc[both, "label"]).mean()), 1)}
    out["deletion_test"] = dt
    return out


def fig4_log_odds():
    from make_real_figures import HOTEL_NAME, DROP_FROM, DROP_TO  # same subset as Fig. 4
    reviews = pd.read_csv("outputs/reviews.csv", parse_dates=["Review_Date"])
    sents = pd.read_csv("outputs/sentences.csv")
    reviews = reviews[(reviews["Hotel_Name"] == HOTEL_NAME) & ~reviews["Review_Date"].between(DROP_FROM, DROP_TO)]
    sents = sents[sents["review_id"].isin(reviews["review_id"])].copy()
    sents["label"] = sents["sentiment"].map(lab)
    text = sents["translation"].where(sents["translation"].notna() & (sents["translation"].astype(str).str.strip() != ""),
                                      sents["sentence"])
    r = log_odds(text[sents["label"] == "positive"], text[sents["label"] == "negative"])
    r["n"] = sents["label"].value_counts().to_dict()
    # aspect (topic -> canonical category) x polarity, from the same subset
    mp = topic_to_category(sents["topic"].dropna().astype(str).tolist())
    sents["cat"] = sents["topic"].map(mp)
    ct = pd.crosstab(sents["cat"], sents["label"], normalize="index").round(3)
    r["category_polarity_share"] = ct.to_dict(orient="index")
    r["category_n"] = sents["cat"].value_counts().to_dict()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "e1", "e2", "e3l", "e3g", "e4x", "e4d", "lat"])
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--dry", action="store_true", help="print job count and estimate only")
    ap.add_argument("--workers", type=int, help="parallel requests (default 3; the latency run uses 1)")
    args = ap.parse_args()
    if args.workers:
        global WORKERS
        WORKERS = args.workers
    from dotenv import load_dotenv
    load_dotenv(".env")
    s, population, n_pool = build_sample()
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "sample.csv", index=False)
    print(f"sample: {len(s)} sentences {s['gold'].value_counts().to_dict()}, C={int(s['in_C'].sum())}, X={int(s['in_X'].sum())}")
    if args.stage:
        jobs = stage_jobs(args.stage, s)
        if args.dry:
            print(f"{args.stage}: {len(jobs)} jobs")
        else:
            run_jobs(jobs, args.stage)
    if args.analyse:
        analyse(s, population, n_pool)


if __name__ == "__main__":
    main()
