"""Run LLM calls for RT1 experiments through the Claude Code CLI (headless, no tools).

Each job = (case, model alias, repetition). Results are appended to a JSONL file and
the run can be resumed: jobs already in the results file are skipped.
A global budget cap stops new jobs once the summed cost exceeds it.

Usage:
  python llm_runner.py <cases.jsonl> <plan.json> <results.jsonl> [--workers 12] [--budget 150]

plan.json: list of {"model": "haiku|sonnet|opus", "view": ..., "ctx": ..., "reps": n,
                    optional "where": {"fault": [...]}}
"""
import argparse
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

LOCK = threading.Lock()
SPENT = [0.0]


def _env_key(name):
    import os
    from pathlib import Path
    env = Path(os.environ.get("PHD_ENV_FILE", Path(__file__).resolve().parents[2] / ".env"))
    for line in open(env):
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise KeyError(name)


def call_deepseek(model, system, user, timeout=180):
    """DeepSeek OpenAI-compatible chat API. Cost is not known per token here: tokens are recorded."""
    import urllib.request
    body = json.dumps({"model": model, "temperature": 1.0, "response_format": {"type": "json_object"},
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=body.encode(),
                                 headers={"Authorization": "Bearer " + _env_key("PHD_CHICONG_DEEPSEEK_KEY"),
                                          "Content-Type": "application/json"})
    err = ""
    for attempt in range(4):
        try:
            j = json.load(urllib.request.urlopen(req, timeout=timeout))
            u = j.get("usage", {})
            return {"result": j["choices"][0]["message"]["content"], "total_cost_usd": 0.0,
                    "modelUsage": {j.get("model", model): {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}},
                    "tokens": u}
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(5 * (attempt + 1))
    return {"error": err}


def call_openrouter(spec, system, user, timeout=240):
    """OpenRouter chat API. spec = '<model id>[@t0]'; temperature 1 by default, 0 with '@t0'.
    Seed is fixed per call key upstream (passed in spec as '#seed'). Cost comes from usage.cost."""
    import urllib.request
    model, _, seed = spec.partition("#")
    model, _, tflag = model.partition("@")
    temp = 0.0 if tflag == "t0" else 1.0
    body = {"model": model, "temperature": temp, "response_format": {"type": "json_object"},
            "usage": {"include": True}, "max_tokens": 6000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if seed:
        body["seed"] = int(seed)
    import subprocess
    key = _env_key("Phd_PDX_OpenRoute_NEW")
    err = ""
    for attempt in range(3):
        try:
            # curl with a hard wall-clock limit: OpenRouter keep-alives can hold a socket open past a read timeout
            r = subprocess.run(["curl", "-s", "--max-time", "150", "https://openrouter.ai/api/v1/chat/completions",
                                "-H", "Authorization: Bearer " + key, "-H", "Content-Type: application/json",
                                "--data-binary", "@-"], input=json.dumps(body), capture_output=True, text=True, timeout=170)
            j = json.loads(r.stdout)
            if "error" in j:
                raise RuntimeError(str(j["error"])[:300])
            u = j.get("usage", {})
            return {"result": j["choices"][0]["message"].get("content") or "", "total_cost_usd": u.get("cost", 0.0) or 0.0,
                    "modelUsage": {f'{j.get("model", model)}|{j.get("provider", "")}': {}}, "tokens": u}
        except Exception as e:  # noqa: BLE001
            err = str(e)[:200]
            time.sleep(3 * (attempt + 1))
    return {"error": err}


def call(model, system, user, timeout=180):
    if model.startswith("or:"):
        return call_openrouter(model[3:], system, user)
    if model.startswith("ds:"):
        return call_deepseek(model[3:], system, user, timeout)
    cmd =["claude", "-p", "--model", model, "--tools", "", "--system-prompt", system,
           "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config",
           "--max-turns", "1", "--output-format", "json"]
    for attempt in range(3):
        try:
            r = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout)
            j = json.loads(r.stdout)
            return j
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(5 * (attempt + 1))
    return {"error": err}


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
        d = str(o.get("decision", "")).lower()
        p = float(o.get("p_dry"))
        return {"decision": d, "p_dry": min(max(p, 0.0), 1.0),
                "suspect": o.get("suspect_sensors", []), "evidence": o.get("evidence", [])}
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases"); ap.add_argument("plan"); ap.add_argument("results")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--budget", type=float, default=150.0)
    a = ap.parse_args()

    cases = [json.loads(l) for l in open(a.cases)]
    plan = json.load(open(a.plan))
    done = set()
    try:
        for l in open(a.results):
            r = json.loads(l)
            done.add(r["key"])
            SPENT[0] += r.get("cost", 0.0)
    except FileNotFoundError:
        pass

    jobs = []
    for p in plan:
        where = p.get("where", {})
        for c in cases:
            if c["view"] != p["view"] or c["ctx"] != p["ctx"]:
                continue
            if any(c.get(k) not in v for k, v in where.items()):
                continue
            for rep in range(p["reps"]):
                key = f'{c["pid"]}|{c["fault"]}|{c["view"]}|{c["ctx"]}|{p["model"]}|{rep}'
                if key not in done:
                    jobs.append((key, p["model"], rep, c))
    print(f"jobs to run: {len(jobs)}, already done: {len(done)}, spent so far: ${SPENT[0]:.2f}", flush=True)

    out = open(a.results, "a")
    n = [0]

    def work(job):
        key, model, rep, c = job
        if SPENT[0] > a.budget:
            return
        j = call(model + (f"#{rep + 1}" if model.startswith("or:") and "@t0" not in model else ""), c["system"], c["user"])
        rec = {"key": key, "pid": c["pid"], "fault": c["fault"], "view": c["view"], "ctx": c["ctx"],
               "model": model, "rep": rep, "cost": j.get("total_cost_usd", 0.0),
               "model_id": ",".join(j.get("modelUsage", {}).keys()), "error": j.get("error") or j.get("is_error"),
               "raw": (j.get("result") or "")[:2000], "parsed": parse(j.get("result")), "tokens": j.get("tokens")}
        with LOCK:
            SPENT[0] += rec["cost"]
            out.write(json.dumps(rec) + "\n"); out.flush()
            n[0] += 1
            if n[0] % 200 == 0:
                print(f"{n[0]}/{len(jobs)} done, spent ${SPENT[0]:.2f}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(work, j) for j in jobs]):
            f.result()
    print(f"finished. total spent ${SPENT[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
