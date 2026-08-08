#!/usr/bin/env python3
"""Non-interactive smoke test mirroring notebooks/cerebras_quickstart.ipynb."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from cerebras.cloud.sdk import Cerebras
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from cerebras_demo import (  # noqa: E402
    DEFAULT_MODEL,
    chat_options,
    list_model_ids,
    openai_extra_body,
    print_models,
    resolve_model,
    supports_reasoning,
)

MAX_TOKENS = 1200


def show_usage(resp: Any, elapsed_s: float) -> None:
    usage = getattr(resp, "usage", None)
    if usage is None:
        print(f"  ({elapsed_s:.2f}s)")
        return
    completion = getattr(usage, "completion_tokens", None)
    tps = (completion / elapsed_s) if completion and elapsed_s > 0 else None
    extra = f", ~{tps:.0f} tok/s" if tps is not None else ""
    print(f"  ({elapsed_s:.2f}s, completion={completion}{extra})")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def get_weather(location: str) -> str:
    catalog = {
        "toronto": {
            "location": "Toronto, Canada",
            "temperature_c": 22,
            "condition": "sunny",
        },
        "sf": {
            "location": "San Francisco, USA",
            "temperature_c": 18,
            "condition": "foggy",
        },
    }
    lower = location.lower()
    if "toronto" in lower:
        data = catalog["toronto"]
    elif "francisco" in lower or lower == "sf":
        data = catalog["sf"]
    else:
        data = {
            "location": location,
            "temperature_c": 20,
            "condition": "partly cloudy",
        }
    return json.dumps(data)


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "strict": True,
            "description": "Get current temperature for a location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City and country, e.g. Toronto, Canada",
                    }
                },
                "required": ["location"],
                "additionalProperties": False,
            },
        },
    }
]
TOOL_IMPL = {"get_weather": get_weather}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cerebras quickstart smoke demos")
    p.add_argument(
        "--model",
        "-m",
        help=f"Model id or 1-based index (default: $CEREBRAS_MODEL or {DEFAULT_MODEL})",
    )
    p.add_argument(
        "--list-models",
        action="store_true",
        help="List models available to this API key and exit",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("CEREBRAS_API_KEY")
    if not api_key:
        sys.exit("Missing CEREBRAS_API_KEY. Copy .env.example → .env and set your key.")

    client = Cerebras(api_key=api_key)
    available = list_model_ids(client)

    if args.list_models:
        print("Available Cerebras models:")
        print_models(available)
        return

    model = resolve_model(args.model, available)
    print(f"Using model: {model}")
    if supports_reasoning(model):
        print("Reasoning controls: supported")
    else:
        print("Reasoning controls: skipped for this model")

    section("1. One-shot chat")
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a concise coding assistant."},
            {
                "role": "user",
                "content": "In 3 bullets, why use Cerebras Inference for LLM apps?",
            },
        ],
        max_completion_tokens=MAX_TOKENS,
        temperature=0.7,
    )
    print(resp.choices[0].message.content)
    show_usage(resp, time.perf_counter() - t0)

    section("2. Streaming")
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Write a 4-line Python function that retries an HTTP GET with backoff.",
            }
        ],
        stream=True,
        max_completion_tokens=MAX_TOKENS,
        **chat_options(model, clear_thinking=False),
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None)
        if content:
            print(content, end="", flush=True)
    print()

    section("3. Reasoning off")
    if not supports_reasoning(model):
        print(f"Skipped — {model} has no reasoning_effort control.")
    else:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": "One sentence: rank Cerebras vs batch GPU for chat latency.",
                }
            ],
            max_completion_tokens=400,
            **chat_options(model, reasoning_effort="none"),
        )
        print(resp.choices[0].message.content)

    section("4. Multi-turn")
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "Keep answers under 40 words."},
        {"role": "user", "content": "What is Cerebras Inference?"},
    ]
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        max_completion_tokens=300,
        **chat_options(model, reasoning_effort="none"),
    )
    messages.append(
        {"role": "assistant", "content": resp.choices[0].message.content or ""}
    )
    messages.append(
        {"role": "user", "content": f"What model id am I talking to right now? Hint: {model}"}
    )
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        max_completion_tokens=200,
        **chat_options(model, reasoning_effort="none"),
    )
    print(resp.choices[0].message.content)

    section("5. Tool calling")
    messages_any: list[Any] = [
        {
            "role": "user",
            "content": "What's the weather in Toronto, Canada? One short sentence.",
        }
    ]
    resp = client.chat.completions.create(
        model=model,
        messages=messages_any,
        tools=tools,
        max_completion_tokens=MAX_TOKENS,
        **chat_options(model, clear_thinking=False),
    )
    msg = resp.choices[0].message
    tool_calls = getattr(msg, "tool_calls", None) or []
    if not tool_calls:
        raise RuntimeError("Expected tool_calls from model")
    messages_any.append(
        msg.model_dump(exclude_none=True)
        if hasattr(msg, "model_dump")
        else {
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        }
    )
    for tc in tool_calls:
        args = json.loads(tc.function.arguments or "{}")
        result = TOOL_IMPL[tc.function.name](**args)
        print(f"{tc.function.name}({args}) -> {result}")
        messages_any.append(
            {"role": "tool", "tool_call_id": tc.id, "content": result}
        )
    final = client.chat.completions.create(
        model=model,
        messages=messages_any,
        tools=tools,
        max_completion_tokens=300,
        **chat_options(model, reasoning_effort="none"),
    )
    print(final.choices[0].message.content)

    section("6. Structured output")
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "director": {"type": "string"},
            "year": {"type": "integer"},
            "why": {"type": "string"},
        },
        "required": ["title", "director", "year", "why"],
        "additionalProperties": False,
    }
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "Suggest one sci-fi movie from the 1990s."}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "movie_schema",
                "strict": True,
                "schema": schema,
            },
        },
        max_completion_tokens=400,
        **chat_options(model, reasoning_effort="none"),
    )
    movie = json.loads(completion.choices[0].message.content)
    print(json.dumps(movie, indent=2))
    assert set(schema["required"]).issubset(movie.keys())

    section("7. OpenAI-compat client")
    oai = OpenAI(api_key=api_key, base_url="https://api.cerebras.ai/v1")
    oai_resp = oai.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "One sentence: migrate an OpenAI chat app to Cerebras.",
            }
        ],
        max_completion_tokens=200,
        extra_body=openai_extra_body(model, clear_thinking=False),
        **chat_options(model, reasoning_effort="none"),
    )
    print(oai_resp.choices[0].message.content)

    section("8. Mini agent")
    agent_messages: list[Any] = [
        {
            "role": "system",
            "content": "Use get_weather when needed, then recommend one city.",
        },
        {
            "role": "user",
            "content": (
                "Compare Toronto vs San Francisco weather and recommend one "
                "for an outdoor meetup."
            ),
        },
    ]
    for _ in range(4):
        resp = client.chat.completions.create(
            model=model,
            messages=agent_messages,
            tools=tools,
            max_completion_tokens=MAX_TOKENS,
            **chat_options(model, clear_thinking=False),
        )
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            print(msg.content)
            break
        agent_messages.append(msg.model_dump(exclude_none=True))
        for tc in tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            result = TOOL_IMPL[tc.function.name](**args)
            print(f"tool {tc.function.name}({args})")
            agent_messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": result}
            )
    else:
        raise RuntimeError("Agent hit max steps")

    print("\nAll demos OK.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 — demo smoke test
        print(f"\nDemo failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        text = str(exc).lower()
        if "401" in text or "auth" in text:
            print("Check CEREBRAS_API_KEY in .env", file=sys.stderr)
        if "402" in text or "payment_required" in text:
            print(
                "Billing/quota required for this model. "
                "Add payment method at https://cloud.cerebras.ai/",
                file=sys.stderr,
            )
        if "429" in text or "rate" in text:
            print("Rate limited — wait and retry.", file=sys.stderr)
        raise
