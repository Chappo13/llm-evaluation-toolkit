# LLM Evaluation Toolkit
**Python 3.11+ · deterministic fixtures · optional live evaluation**

Two classifiers score 5/6. Only one misses a request to stop contact. Which one would you deploy?

[Example results](example/synthetic.md) · [Per-case trace](example/synthetic.json) · [Six labeled messages](cases.json)

```mermaid
flowchart LR
 A[Cases] --> B[Fixture or model]
 B --> C[Strict label check]
 C --> D[Confusion counts]
 C --> E[Latency and cost]
 D --> F[Markdown + JSON]
 E --> F
```

### Offline replay
```sh
python3 bench.py
python3 -m unittest -v
```
All offline predictions, timings, token counts and rates are **synthetic**. They illustrate a tradeoff and have no connection to vendor performance or client metrics. Fixture predictions follow the bundled case order. Keep the fixture set fixed for replay.

### Live comparison
Inject OPENAI_API_KEY. Choose two distinct OpenAI Chat Completions model IDs and supply current USD rates per million input and output tokens. The following command makes 12 sequential paid requests on the bundled dataset.
```sh
python3 bench.py --live \
  --model "${MODEL_A:?}" "${INPUT_A:?}" "${OUTPUT_A:?}" \
  --model "${MODEL_B:?}" "${INPUT_B:?}" "${OUTPUT_B:?}"
```
The model sees the prompt and the message only. Use synthetic messages. Output goes to out/live.json and out/live.md. Choose --out with a new directory to preserve previous runs.

### Reading the results
- Accuracy counts invalid labels and request errors as failures. A missed stop includes any response other than stop on an opt-out case.
- Median and nearest-rank p95 use elapsed client time for completed responses, including invalid labels. No automatic retries.
- Cost uses token counts and supplied flat rates. Missing usage or a failed call yields an unknown total. Discounts and other provider charges are excluded.
- Six examples make this a smoke test. Before release, expand the labeled set, repeat live runs, and inspect class-specific mistakes.

Inspired by comparing models for a dealership assistant. AI-assisted implementation with new examples.
