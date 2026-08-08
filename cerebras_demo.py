"""Shared helpers for the Cerebras quickstart demo."""

from __future__ import annotations

import os
from typing import Any, Iterable, Sequence

# Models known to accept reasoning / thinking controls on Cerebras.
_REASONING_HINTS = ("zai-glm", "gpt-oss", "gemma-4")
DEFAULT_MODEL = "zai-glm-4.7"


def list_model_ids(client: Any) -> list[str]:
    return sorted(m.id for m in client.models.list().data)


def supports_reasoning(model: str) -> bool:
    lower = model.lower()
    return any(hint in lower for hint in _REASONING_HINTS)


def resolve_model(
    choice: str | int | None,
    available: Sequence[str],
    *,
    default: str = DEFAULT_MODEL,
) -> str:
    """Resolve a model id from an id string, 1-based index, or default."""
    if choice is None or choice == "":
        choice = os.environ.get("CEREBRAS_MODEL") or default

    if isinstance(choice, int) or (isinstance(choice, str) and choice.strip().isdigit()):
        idx = int(choice) - 1
        if idx < 0 or idx >= len(available):
            raise ValueError(
                f"Model index {choice} out of range (1–{len(available)})."
            )
        return available[idx]

    model = str(choice).strip()
    if available and model not in available:
        preview = ", ".join(available[:12])
        more = "…" if len(available) > 12 else ""
        raise ValueError(
            f"Unknown model {model!r}. Available: {preview}{more}"
        )
    return model


def print_models(available: Iterable[str], selected: str | None = None) -> None:
    for i, mid in enumerate(available, 1):
        mark = " ← selected" if selected and mid == selected else ""
        print(f"{i:2}. {mid}{mark}")


def pick_model_interactive(available: Sequence[str], default: str = DEFAULT_MODEL) -> str:
    """Prompt for a model id or index. Prefer env CEREBRAS_MODEL when set."""
    env_choice = os.environ.get("CEREBRAS_MODEL")
    if env_choice:
        model = resolve_model(env_choice, available, default=default)
        print(f"Using CEREBRAS_MODEL={model}")
        return model

    print("Available Cerebras models:")
    print_models(available)
    hint = default if default in available else (available[0] if available else default)
    raw = input(f"Choose model id or number [{hint}]: ").strip()
    return resolve_model(raw or hint, available, default=hint)


def chat_options(
    model: str,
    *,
    reasoning_effort: str | None = None,
    clear_thinking: bool | None = None,
) -> dict[str, Any]:
    """Return kwargs only valid for the selected model."""
    opts: dict[str, Any] = {}
    if not supports_reasoning(model):
        return opts
    if reasoning_effort is not None:
        opts["reasoning_effort"] = reasoning_effort
    if clear_thinking is not None:
        opts["clear_thinking"] = clear_thinking
    return opts


def openai_extra_body(model: str, *, clear_thinking: bool | None = None) -> dict[str, Any]:
    if not supports_reasoning(model) or clear_thinking is None:
        return {}
    return {"clear_thinking": clear_thinking}
