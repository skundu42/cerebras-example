# Cerebras Inference

A teaching demo (Jupyter notebook + smoke scripts) for building with [Cerebras Inference](https://inference-docs.cerebras.ai/). Choose any model available on your account (default: `zai-glm-4.7`).

## What is Cerebras?

[Cerebras](https://cerebras.ai/) is an AI hardware and cloud company built around the **Wafer-Scale Engine (WSE)** — effectively an entire silicon wafer used as one giant AI processor, instead of stitching together many small GPUs.

That design is aimed at **very fast inference**: generating tokens with low latency so chat, coding assistants, voice, and agents feel interactive. Cerebras says their systems can be up to ~15× faster than typical GPU inference for supported workloads (real speed depends on model and traffic).

**Cerebras Inference** is the developer-facing API/cloud product:

- OpenAI-compatible chat APIs (`https://api.cerebras.ai/v1`)
- Hosted frontier / open models (e.g. `zai-glm-4.7`, `gpt-oss-120b`, `gemma-4-31b`)
- Features you’ll use in apps: streaming, tool calling, structured outputs, reasoning controls
- Get a key at [cloud.cerebras.ai](https://cloud.cerebras.ai/) · docs at [inference-docs.cerebras.ai](https://inference-docs.cerebras.ai/)


## What you'll learn

| Notebook section | API concept |
| --- | --- |
| Setup | Auth, **model selection**, client |
| One-shot chat | `chat.completions.create` |
| Streaming | `stream=True` + reasoning deltas |
| Reasoning controls | `reasoning_effort`, `clear_thinking` (when supported) |
| Multi-turn | Message history |
| Tool calling | Strict function tools + tool loop |
| Structured output | `response_format` JSON schema |
| OpenAI-compat | `base_url=https://api.cerebras.ai/v1` |
| Mini-app | Tiny tool-using agent |

Official docs: [Models](https://inference-docs.cerebras.ai/models) · [GLM 4.7](https://inference-docs.cerebras.ai/models/zai-glm-47) · [Tool use](https://inference-docs.cerebras.ai/capabilities/tool-use) · [Structured outputs](https://inference-docs.cerebras.ai/capabilities/structured-outputs)

## Setup

```bash
cd cerebras
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env — set CEREBRAS_API_KEY and optionally CEREBRAS_MODEL
```

Get a key from [cloud.cerebras.ai](https://cloud.cerebras.ai/).

If the API returns **402 payment_required**, open the Cerebras console billing tab and add a payment method / raise quota, then re-run.

## Choose a model

List models for your key:

```bash
python scripts/run_demos.py --list-models
```

Pick one of:

1. **`.env`** — `CEREBRAS_MODEL=llama-3.3-70b` (or any id from the list)
2. **Notebook** — set `MODEL_CHOICE = "zai-glm-4.7"` (or a 1-based index) in the setup cell
3. **CLI** — `python scripts/run_demos.py --model gpt-oss-120b`  
   (also accepts an index: `--model 2`)

## Run the notebook

```bash
source .venv/bin/activate
jupyter notebook notebooks/cerebras_quickstart.ipynb
```

Or with VS Code / Cursor: open the notebook, set `MODEL_CHOICE`, then **Run All**.

Optional smoke test:

```bash
python scripts/run_demos.py --model zai-glm-4.7
```

## Security

- Keep keys in `.env` only (gitignored).
- Never paste keys into the notebook or commit them.
- If a key was shared in chat or a screenshot, rotate it in the Cerebras dashboard.

## Model notes

- Reasoning models (`zai-glm-*`, `gpt-oss-*`, `gemma-4-*`): reasoning is often on by default; disable with `reasoning_effort="none"`. `clear_thinking=False` keeps prior thinking for agents.
- Other models skip those knobs automatically in this demo.
- Do **not** send `tools` and `response_format` in the same request.
- Prefer modest `max_completion_tokens` in demos so runs stay snappy.
