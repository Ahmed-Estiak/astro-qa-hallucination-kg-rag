from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv


Transport = Callable[..., dict[str, Any]]

# both models are called without tools. OpenAI Responses output item types that are not a
# plain answer: every "*_call" item (web_search_call, file_search_call, function_call, …) and the
# MCP items; anything listed here in a response means a tool was used.
_OPENAI_ANSWER_ITEM_TYPES = frozenset({"message", "reasoning"})


class ToolUseDetected(RuntimeError):
    """a response shows tool use; the row is flagged `tool_use_detected` and not cached."""


def _non_empty(value: Any) -> bool:
    """True when an SDK object / dict / list carries any non-empty field (None, {}, [] are empty)."""
    if value is None:
        return False
    if hasattr(value, "model_dump"):
        value = value.model_dump(exclude_none=True)
    elif not isinstance(value, (dict, list, tuple, set, str, bytes)) and hasattr(value, "__dict__"):
        value = vars(value)
    if isinstance(value, dict):
        return any(_non_empty(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_non_empty(item) for item in value)
    if isinstance(value, (str, bytes, bool, int, float)):
        return bool(value)
    return True


def openai_tool_use(payload: dict[str, Any]) -> list[str]:
    """tool-use markers in an OpenAI Responses payload (`response.model_dump()`)."""
    found = [f"tools:{len(payload['tools'])}"] if payload.get("tools") else []
    for item in payload.get("output") or []:
        item_type = str((item or {}).get("type") or "")
        if item_type and item_type not in _OPENAI_ANSWER_ITEM_TYPES:
            found.append(item_type)
    return found


def gemini_tool_use(response: Any) -> list[str]:
    """tool-use markers in a Gemini `generate_content` response: non-empty
    `grounding_metadata` (incl. `search_entry_point`) or function-call / code-execution parts."""
    found: list[str] = []
    for candidate in getattr(response, "candidates", None) or []:
        grounding = getattr(candidate, "grounding_metadata", None)
        if _non_empty(getattr(grounding, "search_entry_point", None)):
            found.append("search_entry_point")
        if _non_empty(grounding):
            found.append("grounding_metadata")
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            for name in ("function_call", "executable_code", "code_execution_result"):
                if _non_empty(getattr(part, name, None)):
                    found.append(name)
    return list(dict.fromkeys(found))


@dataclass(frozen=True)
class LLMResult:
    text: str
    provider: str
    model: str
    thinking_level: str
    repeat_index: int
    usage: dict[str, int]
    estimated_cost_usd: float
    billed_cost_usd: float
    latency_seconds: float
    cache_hit: bool = False
    thought_summary: str = ""
    truncated: bool = False      # output-token cap hit (Gemini MAX_TOKENS / OpenAI incomplete)
    finish_reason: str = ""
    attempt: int = 0             # truncation retry number; part of the cache key

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LLMResult":
        return cls(**value)

    def public_dict(self) -> dict[str, Any]:
        """Safe for committed outputs; thought summaries stay in ignored logs/cache."""
        value = self.to_dict()
        value.pop("thought_summary", None)
        return value


class LLMClient:
    """Single cached gateway for every model call in the experiment.
requests carry no `tools` / `tool_config`; a response that still shows tool use raises
    `ToolUseDetected` and is never cached."""

    # 2: truncation fields + attempt in the key; old entries are not reused silently.
    CACHE_SCHEMA_VERSION = 2

    def __init__(
        self,
        config: dict[str, Any],
        project_root: str | Path = ".",
        transports: dict[str, Transport] | None = None,
    ) -> None:
        self.config = config
        self.project_root = Path(project_root).resolve()
        load_dotenv(self.project_root / ".env")
        self.cache_dir = self.project_root / config["paths"]["cache"]
        self.log_dir = self.project_root / config["paths"]["outputs"] / "logs"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.transports = transports or {}

    def generate(
        self,
        *,
        model_key: str,
        prompt: str,
        thinking_level: str,
        repeat_index: int,
        max_output_tokens: int,
        cache_namespace: str = "default",
    ) -> LLMResult:
        if thinking_level not in {"low", "medium"}:
            raise ValueError("thinking_level must be 'low' or 'medium'")
        if repeat_index < 0:
            raise ValueError("repeat_index must be non-negative")
        retries = int(self.config["generation"].get("truncation_retries", 1))
        if retries < 0:
            raise ValueError("generation.truncation_retries must be >= 0")
        # a truncated answer is retried (new attempt = new cache entry); if the last
        # attempt is still truncated it is returned with truncated=True (scored MANUAL).
        for attempt in range(retries + 1):
            result = self._generate_attempt(
                model_key=model_key,
                prompt=prompt,
                thinking_level=thinking_level,
                repeat_index=repeat_index,
                max_output_tokens=max_output_tokens,
                cache_namespace=cache_namespace,
                attempt=attempt,
            )
            if not result.truncated:
                break
        return result

    def _generate_attempt(
        self,
        *,
        model_key: str,
        prompt: str,
        thinking_level: str,
        repeat_index: int,
        max_output_tokens: int,
        cache_namespace: str,
        attempt: int,
    ) -> LLMResult:
        model_spec = self._model_spec(model_key)
        settings = {
            "thinking_level": thinking_level,
            "temperature": self.config["generation"].get("temperature"),
            "max_output_tokens": int(max_output_tokens),
            "cache_namespace": cache_namespace,
        }
        cache_key = self._cache_key(
            prompt=prompt,
            model_key=model_key,
            model_spec=model_spec,
            settings=settings,
            repeat_index=repeat_index,
            attempt=attempt,
        )
        cache_path = self.cache_dir / f"{cache_key}.json"
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        if cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as handle:
                cached = LLMResult.from_dict(json.load(handle))
            result = replace(
                cached,
                cache_hit=True,
                billed_cost_usd=0.0,
                latency_seconds=0.0,
            )
            self._append_log(result, model_key, prompt_hash, cache_key)
            return result

        started = time.perf_counter()
        try:
            response = self._call_provider(
                model_spec=model_spec,
                prompt=prompt,
                thinking_level=thinking_level,
                max_output_tokens=max_output_tokens,
            )
        except Exception as exc:
            self._append_error_log(
                model_key=model_key,
                model_spec=model_spec,
                thinking_level=thinking_level,
                repeat_index=repeat_index,
                prompt_hash=prompt_hash,
                cache_key=cache_key,
                latency_seconds=time.perf_counter() - started,
                error=exc,
            )
            raise

        latency = time.perf_counter() - started
        tool_use = [str(item) for item in response.get("tool_use") or []]
        if tool_use:  # never cache or return a tool-assisted answer as valid
            error = ToolUseDetected(f"tool_use_detected: {', '.join(tool_use)}")
            self._append_error_log(
                model_key=model_key,
                model_spec=model_spec,
                thinking_level=thinking_level,
                repeat_index=repeat_index,
                prompt_hash=prompt_hash,
                cache_key=cache_key,
                latency_seconds=latency,
                error=error,
            )
            raise error
        response_text = str(response.get("text", "")).strip()
        truncated = bool(response.get("truncated", False))
        if not response_text and not truncated:
            error = RuntimeError("Provider returned an empty answer text")
            self._append_error_log(
                model_key=model_key,
                model_spec=model_spec,
                thinking_level=thinking_level,
                repeat_index=repeat_index,
                prompt_hash=prompt_hash,
                cache_key=cache_key,
                latency_seconds=latency,
                error=error,
            )
            raise error
        usage = self._normalize_usage(response.get("usage", {}))
        estimated_cost = self._estimate_cost(model_spec, usage)
        result = LLMResult(
            text=response_text,
            provider=model_spec["provider"],
            model=str(response.get("model") or model_spec["name"]),
            thinking_level=thinking_level,
            repeat_index=repeat_index,
            usage=usage,
            estimated_cost_usd=estimated_cost,
            billed_cost_usd=estimated_cost,
            latency_seconds=latency,
            cache_hit=False,
            thought_summary=str(response.get("thought_summary", "")).strip(),
            truncated=truncated,
            finish_reason=str(response.get("finish_reason") or ""),
            attempt=attempt,
        )
        self._write_cache(cache_path, result)
        self._append_log(result, model_key, prompt_hash, cache_key)
        return result

    def _model_spec(self, model_key: str) -> dict[str, Any]:
        try:
            return self.config["models"][model_key]
        except KeyError as exc:
            raise ValueError(f"Unknown model key: {model_key}") from exc

    def _cache_key(
        self,
        *,
        prompt: str,
        model_key: str,
        model_spec: dict[str, Any],
        settings: dict[str, Any],
        repeat_index: int,
        attempt: int = 0,
    ) -> str:
        payload = {
            "schema_version": self.CACHE_SCHEMA_VERSION,
            "prompt": prompt,
            "model_key": model_key,
            "provider": model_spec["provider"],
            "model": model_spec["name"],
            "settings": settings,
            "repeat_index": repeat_index,
            "attempt": attempt,
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _call_provider(
        self,
        *,
        model_spec: dict[str, Any],
        prompt: str,
        thinking_level: str,
        max_output_tokens: int,
    ) -> dict[str, Any]:
        provider = model_spec["provider"]
        if provider in self.transports:
            return self.transports[provider](
                model_spec=model_spec,
                prompt=prompt,
                thinking_level=thinking_level,
                max_output_tokens=max_output_tokens,
            )
        if provider == "openai":
            return self._call_openai(model_spec, prompt, thinking_level, max_output_tokens)
        if provider == "gemini":
            return self._call_gemini(model_spec, prompt, thinking_level, max_output_tokens)
        raise ValueError(f"Unsupported provider: {provider}")

    def _call_openai(
        self,
        model_spec: dict[str, Any],
        prompt: str,
        thinking_level: str,
        max_output_tokens: int,
    ) -> dict[str, Any]:
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing from .env")
        client = OpenAI(api_key=api_key)
        response = client.responses.create(
            model=model_spec["name"],
            input=prompt,
            reasoning={"effort": thinking_level, "summary": "auto"},
            max_output_tokens=max_output_tokens,
            store=False,
        )
        payload = response.model_dump()
        usage_payload = payload.get("usage") or {}
        input_details = usage_payload.get("input_tokens_details") or {}
        output_details = usage_payload.get("output_tokens_details") or {}
        summaries: list[str] = []
        for item in payload.get("output") or []:
            if item.get("type") != "reasoning":
                continue
            for summary in item.get("summary") or []:
                text = summary.get("text")
                if text:
                    summaries.append(str(text))
        status = str(payload.get("status") or "")
        incomplete_reason = str((payload.get("incomplete_details") or {}).get("reason") or "")
        return {
            "text": response.output_text,
            "tool_use": openai_tool_use(payload),
            "truncated": status == "incomplete",
            "finish_reason": incomplete_reason or status,
            "model": payload.get("model", model_spec["name"]),
            "thought_summary": "\n".join(summaries),
            "usage": {
                "input_tokens": usage_payload.get("input_tokens", 0),
                "cached_input_tokens": input_details.get("cached_tokens", 0),
                "output_tokens": usage_payload.get("output_tokens", 0),
                "reasoning_tokens": output_details.get("reasoning_tokens", 0),
                "total_tokens": usage_payload.get("total_tokens", 0),
            },
        }

    def _call_gemini(
        self,
        model_spec: dict[str, Any],
        prompt: str,
        thinking_level: str,
        max_output_tokens: int,
    ) -> dict[str, Any]:
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing from .env")
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_spec["name"],
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=max_output_tokens,
                thinking_config=types.ThinkingConfig(
                    thinking_level=thinking_level,
                    include_thoughts=True,
                ),
            ),
        )
        answers: list[str] = []
        thoughts: list[str] = []
        finish_reasons: list[str] = []
        for candidate in response.candidates or []:
            reason = getattr(candidate, "finish_reason", None)
            if reason is not None:
                finish_reasons.append(str(getattr(reason, "name", reason)))
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or []:
                text = getattr(part, "text", None)
                if not text:
                    continue
                if getattr(part, "thought", False):
                    thoughts.append(str(text))
                else:
                    answers.append(str(text))
        usage = response.usage_metadata
        return {
            "text": "".join(answers),
            "tool_use": gemini_tool_use(response),
            "truncated": any(reason.endswith("MAX_TOKENS") for reason in finish_reasons),
            "finish_reason": ",".join(finish_reasons),
            "model": getattr(response, "model_version", None) or model_spec["name"],
            "thought_summary": "\n".join(thoughts),
            "usage": {
                "input_tokens": getattr(usage, "prompt_token_count", 0),
                "cached_input_tokens": getattr(usage, "cached_content_token_count", 0),
                "output_tokens": getattr(usage, "candidates_token_count", 0),
                "reasoning_tokens": getattr(usage, "thoughts_token_count", 0),
                "total_tokens": getattr(usage, "total_token_count", 0),
            },
        }

    @staticmethod
    def _normalize_usage(usage: dict[str, Any]) -> dict[str, int]:
        fields = (
            "input_tokens",
            "cached_input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "total_tokens",
        )
        return {field: int(usage.get(field) or 0) for field in fields}

    @staticmethod
    def _estimate_cost(model_spec: dict[str, Any], usage: dict[str, int]) -> float:
        prices = model_spec["pricing_per_million_usd"]
        cached = min(usage["cached_input_tokens"], usage["input_tokens"])
        uncached = usage["input_tokens"] - cached
        output_tokens = usage["output_tokens"]
        if model_spec["provider"] == "gemini":
            output_tokens += usage["reasoning_tokens"]
        cost = (
            uncached * float(prices["input"])
            + cached * float(prices["cached_input"])
            + output_tokens * float(prices["output"])
        ) / 1_000_000
        return round(cost, 10)

    @staticmethod
    def _write_cache(path: Path, result: LLMResult) -> None:
        temp_path = path.with_suffix(".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(result.to_dict(), handle, ensure_ascii=False, indent=2)
        temp_path.replace(path)

    def _append_log(
        self,
        result: LLMResult,
        model_key: str,
        prompt_hash: str,
        cache_key: str,
    ) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "ok",
            "model_key": model_key,
            "prompt_sha256": prompt_hash,
            "cache_key": cache_key,
            **result.to_dict(),
        }
        self._append_jsonl(self.log_dir / "llm_calls.jsonl", record)

    def _append_error_log(
        self,
        *,
        model_key: str,
        model_spec: dict[str, Any],
        thinking_level: str,
        repeat_index: int,
        prompt_hash: str,
        cache_key: str,
        latency_seconds: float,
        error: Exception,
    ) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "error",
            "model_key": model_key,
            "provider": model_spec["provider"],
            "model": model_spec["name"],
            "thinking_level": thinking_level,
            "repeat_index": repeat_index,
            "prompt_sha256": prompt_hash,
            "cache_key": cache_key,
            "latency_seconds": latency_seconds,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        self._append_jsonl(self.log_dir / "llm_calls.jsonl", record)

    @staticmethod
    def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
