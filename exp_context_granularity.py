"""
Liska — granularity vs. context experiment (CIT R1, Referee 3 item R3.3).

Question: how much does the context available to the model change sentence-level
labels? The segmentation is held fixed (Gemini's original sentences in
outputs/sentences.csv); only the context given to the model changes.

Conditions (same model, temperature 0, same instructions):
  A  isolated   each sentence alone, no review text
  B  review     the whole review as the pipeline built it (liked + disliked fields
                joined with ". ", no markers), then the list of its sentences
  C  fields     the whole review with explicit "Liked:" / "Disliked:" markers,
                then the list of its sentences

Sample (seed 42):
  * every review that contains a panel-annotated sentence whose text is unique in
    the corpus (88 reviews; links the experiment to Table 1/2), and
  * N_EXTRA further reviews drawn at random from reviews that contain at least one
    short (<= 3 words) fragment traceable to one Booking field.

Metrics: label distribution, neutral share of short fragments by source field,
field consistency of short fragments (liked -> positive, disliked -> negative; a
proxy, not a gold label), Cohen's kappa between conditions and against the
original Gemini 2.5 Flash labels and the panel majority, category share of
"Overall".

Run from the code/ directory (needs OPENROUTER_API_KEY in .env):
    .venv/bin/python exp_context_granularity.py            # calls the API, caches raw output
    .venv/bin/python exp_context_granularity.py --analyse  # analysis only, from the cache
"""
import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

MODEL = os.getenv("CTX_MODEL", "google/gemini-3.5-flash")
N_EXTRA, SEED, WORKERS = 62, 42, 3
MAX_TOKENS = 8000  # cap on output incl. reasoning (observed use: ~1,000); limits the credit reserved per call
SENT_THRESH = 0.2
CATS = ["Room", "Staff", "Food", "Location", "Facilities", "Value", "Overall"]
OUT = Path("outputs/context_experiment")
URL = "https://openrouter.ai/api/v1/chat/completions"

INSTRUCTIONS = (
    "You annotate sentences from hotel reviews.\n"
    "For each sentence give:\n"
    "  sentiment: a score in [-1, 1] (negative below -0.2, neutral between -0.2 and 0.2, positive above 0.2)\n"
    f"  category: exactly one of {CATS}\n"
    'Return only JSON: {"items": [{"id": <int>, "sentiment": <float>, "category": <str>}]}'
)


def norm(x):
    return re.sub(r"[^a-z0-9 ]", "", str(x).lower()).strip()


def clean(text):
    """clean_review_text() of 01_build_corpus_from_515k.ipynb."""
    if pd.isna(text):
        return ""
    t = str(text).strip()
    return "" if t.lower() in {"no negative", "no positive", "nothing", "none", "n/a", "na"} else t


def source_field(sentence, pos, neg):
    t = norm(sentence)
    if not t:
        return "unk"
    inp, inn = t in norm(pos), t in norm(neg)
    return "liked" if inp and not inn else ("disliked" if inn and not inp else "unk")


def build_sample():
    s = pd.read_csv("outputs/sentences.csv")
    r = pd.read_csv("outputs/reviews.csv").set_index("review_id")
    a = pd.read_csv("outputs/annotated.csv")
    s["n_words"] = s["sentence"].astype(str).str.split().str.len()
    s["field"] = [source_field(x, r.at[i, "Positive_Review"], r.at[i, "Negative_Review"])
                  for x, i in zip(s["sentence"], s["review_id"])]

    vc = s["sentence"].value_counts()
    panel = a[a["sentence"].map(vc) == 1].merge(s[["sentence", "review_id"]], on="sentence")
    panel_reviews = set(panel["review_id"])

    short = s[(s["n_words"] <= 3) & (s["field"] != "unk")]["review_id"].unique()
    pool = sorted(set(short) - panel_reviews)
    extra = set(np.random.default_rng(SEED).choice(pool, N_EXTRA, replace=False))

    keep = panel_reviews | extra
    sample = s[s["review_id"].isin(keep)].copy()
    sample["in_panel_set"] = sample["review_id"].isin(panel_reviews)
    reviews = r.loc[sorted(keep), ["Positive_Review", "Negative_Review", "review_text", "Reviewer_Score"]]
    return sample, reviews, panel


def call(messages, retries=4):
    import requests
    key = os.environ["OPENROUTER_API_KEY"]
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"}}
    for attempt in range(retries):
        try:
            resp = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=120)
            if resp.status_code != 200:
                raise RuntimeError(f"{resp.status_code}: {resp.text[:300]}")
            out = resp.json()
            return {"content": out["choices"][0]["message"]["content"], "model": out.get("model"),
                    "usage": out.get("usage")}
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                return {"error": str(exc)}
            time.sleep(2 ** attempt)


def sentence_list(rows):
    return "\n".join(f"{i}. {t}" for i, t in zip(rows["sentence_index"], rows["sentence"]))


def prompts(sample, reviews):
    jobs = []
    for rid, rows in sample.groupby("review_id"):
        rv = reviews.loc[rid]
        for i, t in zip(rows["sentence_index"], rows["sentence"]):
            jobs.append(("A", rid, f"Sentence:\n{i}. {t}"))
        jobs.append(("B", rid, f"Review:\n{rv['review_text']}\n\nSentences of this review:\n{sentence_list(rows)}"))
        # Same cleaning as the pipeline (empty/"No Positive"/"Nothing" fields dropped),
        # so condition C differs from B only by the field markers.
        fields = [f"{name}: {clean(rv[col])}" for name, col in (("Liked", "Positive_Review"),
                                                                ("Disliked", "Negative_Review")) if clean(rv[col])]
        jobs.append(("C", rid, "Review:\n" + "\n".join(fields)
                     + f"\n\nSentences of this review:\n{sentence_list(rows)}"))
    return jobs


def run(sample, reviews):
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"raw_{MODEL.replace('/', '_')}.jsonl"
    done = set()
    if cache.exists():
        for line in cache.read_text().splitlines():
            j = json.loads(line)
            if "error" not in j["response"]:
                done.add((j["condition"], j["review_id"], j["prompt"]))
    jobs = [j for j in prompts(sample, reviews) if j not in done]
    print(f"{len(jobs)} calls to {MODEL} ({len(done)} cached)")

    def work(job):
        cond, rid, text = job
        res = call([{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": text}])
        return {"condition": cond, "review_id": rid, "prompt": text, "response": res}

    with ThreadPoolExecutor(WORKERS) as ex, cache.open("a") as f:
        for n, rec in enumerate(ex.map(work, jobs), 1):
            f.write(json.dumps(rec) + "\n")
            if n % 50 == 0:
                print(n)
    return cache


def parse(cache):
    rows = []
    for line in cache.read_text().splitlines():
        j = json.loads(line)
        if "error" in j["response"]:
            continue
        try:
            items = json.loads(j["response"]["content"])["items"]
        except (ValueError, KeyError, TypeError):
            continue
        if j["condition"] == "A" and len(items) == 1:
            # one sentence per call: some responses renumber it as 1; take the id from the prompt
            items[0]["id"] = int(j["prompt"].split("\n")[1].split(".")[0])
        for it in items:
            rows.append({"condition": j["condition"], "review_id": j["review_id"],
                         "sentence_index": int(it["id"]), "sentiment": float(it["sentiment"]),
                         "category": it.get("category")})
    df = pd.DataFrame(rows).drop_duplicates(["condition", "review_id", "sentence_index"], keep="last")
    wide = df.pivot_table(index=["review_id", "sentence_index"], columns="condition",
                          values=["sentiment", "category"], aggfunc="first")
    wide.columns = [f"{v}_{c}" for v, c in wide.columns]
    return wide


def lab(x):
    x = pd.to_numeric(x, errors="coerce")
    return pd.Series(np.where(x > SENT_THRESH, "positive", np.where(x < -SENT_THRESH, "negative", "neutral")),
                     index=x.index).where(x.notna())


def kappa(a, b):
    m = a.notna() & b.notna()
    return round(float(cohen_kappa_score(a[m], b[m])), 3), int(m.sum())


def analyse(sample, panel, wide):
    df = sample.set_index(["review_id", "sentence_index"]).join(wide, how="left")
    df["orig"] = lab(df["sentiment"])
    for c in "ABC":
        df[f"lab_{c}"] = lab(df.get(f"sentiment_{c}", pd.Series(np.nan, index=df.index)))
        df[f"cat_{c}"] = df.get(f"category_{c}")
    pm = panel.copy()
    for m in ("claude", "gpt", "llama"):
        pm[f"{m}_sentiment_label"] = pm[f"{m}_sentiment_label"].str.lower()
    pm["panel"] = pm[[f"{m}_sentiment_label" for m in ("claude", "gpt", "llama")]].apply(
        lambda r: (lambda l, c: l if c >= 2 else None)(*Counter(r).most_common(1)[0]), axis=1)
    df = df.reset_index().merge(pm[["sentence", "panel"]], on="sentence", how="left")

    res = {"model": MODEL, "n_reviews": int(df["review_id"].nunique()), "n_sentences": int(len(df)),
           "coverage": {c: int(df[f"lab_{c}"].notna().sum()) for c in "ABC"}}
    res["label_share"] = {c: (df[col].value_counts(normalize=True) * 100).round(1).to_dict()
                          for c, col in [("orig_gemini25", "orig"), ("A", "lab_A"), ("B", "lab_B"), ("C", "lab_C")]}

    short = df[(df["n_words"] <= 3) & (df["field"] != "unk")]
    sf = {}
    for c, col in [("orig_gemini25", "orig"), ("A", "lab_A"), ("B", "lab_B"), ("C", "lab_C")]:
        sf[c] = {}
        for fld, want in (("liked", "positive"), ("disliked", "negative")):
            x = short[short["field"] == fld][col].dropna()
            sf[c][fld] = {"n": int(len(x)), "neutral_pct": round(100 * (x == "neutral").mean(), 1),
                          "consistent_pct": round(100 * (x == want).mean(), 1)}
    res["short_fragments_by_field"] = sf

    res["kappa_between"] = {
        "A_vs_B": kappa(df["lab_A"], df["lab_B"]), "B_vs_C": kappa(df["lab_B"], df["lab_C"]),
        "A_vs_C": kappa(df["lab_A"], df["lab_C"]),
        **{f"orig_vs_{c}": kappa(df["orig"], df[f"lab_{c}"]) for c in "ABC"}}
    res["flip_pct"] = {k: round(100 * float(((df[a] != df[b]) & df[a].notna() & df[b].notna()).sum()
                                             / (df[a].notna() & df[b].notna()).sum()), 1)
                       for k, a, b in (("A_vs_B", "lab_A", "lab_B"), ("B_vs_C", "lab_B", "lab_C"))}
    p = df[df["panel"].notna()]
    res["vs_panel_majority"] = {c: kappa(p["panel"], p[col]) for c, col in
                                [("orig_gemini25", "orig"), ("A", "lab_A"), ("B", "lab_B"), ("C", "lab_C")]}
    res["overall_category_pct"] = {c: round(100 * float((df[f"cat_{c}"] == "Overall").mean()), 1) for c in "ABC"}
    res["kappa_category"] = {"A_vs_B": kappa(df["cat_A"], df["cat_B"]), "B_vs_C": kappa(df["cat_B"], df["cat_C"])}

    flips = df[(df["lab_A"] != df["lab_B"]) & df["lab_A"].notna() & df["lab_B"].notna()]
    flips[["review_id", "sentence", "field", "lab_A", "lab_B", "lab_C", "orig", "panel"]].to_csv(
        OUT / "flips_A_vs_B.csv", index=False)
    df.to_csv(OUT / "labels.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse", action="store_true", help="skip API calls, analyse the cache")
    args = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(".env")
    sample, reviews, panel = build_sample()
    print(f"sample: {sample['review_id'].nunique()} reviews, {len(sample)} sentences")
    cache = OUT / f"raw_{MODEL.replace('/', '_')}.jsonl"
    if not args.analyse:
        cache = run(sample, reviews)
    analyse(sample, panel, parse(cache))


if __name__ == "__main__":
    main()
