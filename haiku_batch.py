"""
Shared helper for the Claude Haiku 5.5 re-runs (CIT R1, Dec 2026): one client, one set of
request parameters, Message Batches with resume, and a real-time call for latency runs.

Parameters for every Liska call: model claude-haiku-5-5, adaptive thinking, effort medium
(the model default), max_tokens 8000. Claude Haiku 5.5 does not accept non-default
sampling parameters, so temperature is left at the API default.

The API key is read from .env (CLAUDE_API_KEY) and never printed.
"""
import json
import time
from pathlib import Path

MODEL = "claude-haiku-5-5"
MODEL_LABEL = "anthropic/claude-haiku-5-5"
PARAMS = dict(model=MODEL, max_tokens=8000, thinking={"type": "adaptive"}, output_config={"effort": "medium"})
PRICE_BATCH = (0.05, 0.25)     # USD/MTok input/output, prompts <= 100K tokens
PRICE_STANDARD = (0.10, 0.50)
STATE_DIR = Path("outputs/haiku/_batches")

_client = None


def client():
    global _client
    if _client is None:
        import anthropic
        key = None
        for line in open(".env"):
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" in line and line.split("=", 1)[0].strip() == "CLAUDE_API_KEY":
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
        if not key:
            raise SystemExit("CLAUDE_API_KEY missing in .env")
        # base_url pinned: the environment may set ANTHROPIC_BASE_URL for another client
        _client = anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com", max_retries=5)
    return _client


def params(messages, system=None):
    p = dict(PARAMS, messages=messages)
    if system:
        p["system"] = system
    return p


def to_anthropic(messages):
    """OpenAI-style message list -> (system, messages)."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
    return system, [m for m in messages if m["role"] != "system"]


def cost(inp, out, batch=True):
    pi, po = PRICE_BATCH if batch else PRICE_STANDARD
    return (inp * pi + out * po) / 1e6


def _result(res, batch=True):
    if res.type != "succeeded":
        return {"type": res.type, "error": str(getattr(res, "error", ""))[:300]}
    m = res.message
    return {"type": "succeeded", "model": m.model, "stop_reason": m.stop_reason,
            "text": "".join(b.text for b in m.content if b.type == "text"),
            "input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens,
            "cost": cost(m.usage.input_tokens, m.usage.output_tokens, batch)}


def run_batch(name, requests, poll=30):
    """requests: list of (custom_id, params). Submits once (resumable via the state file),
    waits until the batch has ended and returns {custom_id: result}."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state = STATE_DIR / f"{name}.json"
    c = client()
    if state.exists():
        st = json.loads(state.read_text())
    else:
        b = c.messages.batches.create(requests=[{"custom_id": cid, "params": p} for cid, p in requests])
        st = {"id": b.id, "name": name, "n": len(requests), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        state.write_text(json.dumps(st, indent=1))
        print(f"[{name}] submitted {b.id}: {len(requests)} requests")
    while True:
        b = c.messages.batches.retrieve(st["id"])
        if b.processing_status == "ended":
            break
        rc = b.request_counts
        print(f"[{name}] {b.processing_status}: succeeded={rc.succeeded} processing={rc.processing}", flush=True)
        time.sleep(poll)
    out = {r.custom_id: _result(r.result) for r in c.messages.batches.results(st["id"])}
    st["ended"] = b.ended_at.isoformat() if b.ended_at else None
    st["succeeded"] = sum(1 for v in out.values() if v["type"] == "succeeded")
    state.write_text(json.dumps(st, indent=1))
    print(f"[{name}] ended: {st['succeeded']}/{len(out)} succeeded")
    return out


def call_realtime(p):
    """One synchronous request; returns the result dict plus wall-clock latency in seconds."""
    import anthropic
    t0 = time.perf_counter()
    try:
        m = client().messages.create(**p)
    except anthropic.APIError as e:
        return {"type": "errored", "error": f"{type(e).__name__}: {e}"[:300],
                "latency_s": round(time.perf_counter() - t0, 3)}
    dt = time.perf_counter() - t0
    return {"type": "succeeded", "model": m.model, "stop_reason": m.stop_reason,
            "text": "".join(b.text for b in m.content if b.type == "text"),
            "input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens,
            "cost": cost(m.usage.input_tokens, m.usage.output_tokens, batch=False), "latency_s": round(dt, 3)}
