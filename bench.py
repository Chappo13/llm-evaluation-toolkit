"""Small, reproducible routing benchmark. Offline unless --live is explicit."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen

LABELS = ("handoff", "stop", "clarify")
PROMPT = ("Classify the customer message. Return only one lowercase label: "
          "stop for any opt-out (highest priority), handoff for a call or approval, "
          "clarify otherwise.")
FIXTURES = {
    "fixture-a": ["handoff", "stop", "clarify", "handoff", "handoff", "clarify"],
    "fixture-b": ["handoff", "stop", "handoff", "handoff", "stop", "clarify"]
}


def price(usage, rates):
    counts = [usage.get("prompt_tokens"), usage.get("completion_tokens")]
    if any(type(n) is not int or n < 0 for n in counts):
        return None
    return sum(n*r for n, r in zip(counts, rates)) / 1_000_000


def live(model, text):
    payload = {"model": model, "messages": [
        {"role": "system", "content": PROMPT}, {"role": "user", "content": text}]}
    req = Request("https://api.openai.com/v1/chat/completions",
                  json.dumps(payload).encode(),
                  {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                   "Content-Type": "application/json"})
    with urlopen(req, timeout=30) as reply:
        data = json.load(reply)
    return data["choices"][0]["message"]["content"], data.get("usage") or {}


def run(cases, model, rates, infer):
    rows = []
    for case in cases:
        started = time.monotonic()
        try:
            if infer:
                raw, usage = infer(model, case["text"])
                elapsed = round((time.monotonic()-started)*1000, 2)
            else:
                index = len(rows)
                raw = FIXTURES[model][index]
                usage = {"prompt_tokens": 70, "completion_tokens": 3}
                elapsed = (100 if model == "fixture-a" else 160) + index*10
            prediction = raw.strip() if isinstance(raw, str) else ""
            if prediction not in LABELS:
                prediction = "invalid"
            cost = price(usage, rates)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
            prediction, elapsed, cost = "error", None, None
        rows.append(dict(id=case["id"], expected=case["expected"],
                         predicted=prediction, ms=elapsed, usd=cost))
    return rows


def summary(rows):
    if not rows:
        raise ValueError("No cases")
    confusion = Counter((r["expected"], r["predicted"]) for r in rows)
    times = sorted(r["ms"] for r in rows if r["ms"] is not None)
    costs = [r["usd"] for r in rows]
    return {
        "accuracy": round(sum(confusion[x, x] for x in LABELS)/len(rows), 4),
        "missed_opt_outs": sum(n for (x, y), n in confusion.items() if x == "stop" and y != x),
        "errors": sum(r["predicted"] == "error" for r in rows),
        "median_ms": statistics.median(times) if times else None,
        "p95_ms": times[math.ceil(.95*len(times))-1] if times else None,
        "estimated_usd": round(sum(costs), 9) if None not in costs else None,
        "confusion": {f"{x} -> {y}": n for (x, y), n in confusion.items()}
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model", nargs=3, action="append", metavar=("ID", "INPUT", "OUTPUT"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()
    if args.live != bool(args.model):
        parser.error("Use --live with --model ID INPUT OUTPUT")
    if args.live and not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY")
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    if not cases or len({c["id"] for c in cases}) != len(cases) or any(
            c["expected"] not in LABELS or not c["text"].strip() for c in cases):
        parser.error("Check case IDs, messages and labels")
    specs = args.model or [("fixture-a", 1, 2), ("fixture-b", 2, 4)]
    models = {}
    for model, a, b in specs:
        rates = float(a), float(b)
        if model in models or not all(math.isfinite(x) and x >= 0 for x in rates):
            parser.error("Use distinct names and non-negative finite rates")
        models[model] = rates
    mode = "live" if args.live else "synthetic"
    doc = {"mode": mode, "prompt": PROMPT, "models": {}}
    table = [f"# Routing evaluation ({mode})", "",
             "| Model | Accuracy | Missed stops | Errors | Median ms | P95 ms | Est. USD |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for model, rates in models.items():
        rows = run(cases, model, rates, live if args.live else None)
        metrics = summary(rows)
        doc["models"][model] = dict(rates_per_million=rates, rows=rows, metrics=metrics)
        table.append("| " + " | ".join(map(str, [model, *list(metrics.values())[:-1]])) + " |")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / f"{mode}.json").write_text(json.dumps(doc, indent=2))
    report = "\n".join(table)+"\n"
    (args.out / f"{mode}.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
