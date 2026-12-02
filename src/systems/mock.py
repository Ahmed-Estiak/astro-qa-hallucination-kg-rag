"""Offline provider for tests and dry runs (no network, no API key).

Plug into `LLMClient(config, transports={"gemini": mock, "openai": mock})`: every call goes through
`src/llm.py` as usual (cache, log, cost), only the provider call is replaced.
"""
from __future__ import annotations

from typing import Any, Callable


class MockProvider:
    """Deterministic fake transport. Records every prompt it receives in `calls`.

    `answer(prompt)` decides the reply text; the default is a fixed short answer.
    Usage is a fixed small token count so cost bookkeeping can be tested."""

    def __init__(self, answer: Callable[[str], str] | None = None, output_tokens: int = 3):
        self.answer = answer or (lambda prompt: "mock answer")
        self.output_tokens = output_tokens
        self.calls: list[dict[str, Any]] = []

    def __call__(self, *, model_spec: dict[str, Any], prompt: str, thinking_level: str,
                 max_output_tokens: int) -> dict[str, Any]:
        self.calls.append({"model": model_spec["name"], "prompt": prompt, "thinking_level": thinking_level,
                           "max_output_tokens": max_output_tokens})
        input_tokens = len(prompt.split())
        return {
            "text": self.answer(prompt),
            "model": model_spec["name"],
            "finish_reason": "STOP",
            "thought_summary": "",
            "usage": {
                "input_tokens": input_tokens,
                "cached_input_tokens": 0,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": 0,
                "total_tokens": input_tokens + self.output_tokens,
            },
        }
