"""Single gateway for Gemini API calls with schema validation, caching, retries, and counting."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests
from pydantic import BaseModel, ValidationError

import config


class LLMError(RuntimeError):
    """Base error for LLM client failures."""


class LLMRateLimitError(LLMError):
    """Raised when rate limits or transient server errors persist past max retries."""


class LLMValidationError(LLMError):
    """Raised when the model response is not valid JSON or fails schema validation."""


HttpPostFn = Callable[..., Any]


def compute_hash(text: str) -> str:
    """Return SHA-256 hex digest of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def validate_against_schema(data: Any, schema: dict[str, Any], path: str = "$") -> None:
    """Validate parsed JSON data against a lightweight JSON Schema / OpenAPI-style dict."""
    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        t = expected_type.lower()
        if t == "object":
            if not isinstance(data, dict):
                raise LLMValidationError(f"{path}: expected object, got {type(data).__name__}")
            for req in schema.get("required", []):
                if req not in data:
                    raise LLMValidationError(f"{path}: missing required key '{req}'")
            props = schema.get("properties", {})
            for key, sub_schema in props.items():
                if key in data:
                    validate_against_schema(data[key], sub_schema, f"{path}.{key}")
        elif t == "array":
            if not isinstance(data, list):
                raise LLMValidationError(f"{path}: expected array, got {type(data).__name__}")
            min_items = schema.get("minItems")
            max_items = schema.get("maxItems")
            if min_items is not None and len(data) < min_items:
                raise LLMValidationError(f"{path}: expected at least {min_items} items, got {len(data)}")
            if max_items is not None and len(data) > max_items:
                raise LLMValidationError(f"{path}: expected at most {max_items} items, got {len(data)}")
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for idx, item in enumerate(data):
                    validate_against_schema(item, item_schema, f"{path}[{idx}]")
        elif t == "string":
            if not isinstance(data, str):
                raise LLMValidationError(f"{path}: expected string, got {type(data).__name__}")
            if "minLength" in schema and len(data) < schema["minLength"]:
                raise LLMValidationError(f"{path}: string shorter than minLength {schema['minLength']}")
            if "maxLength" in schema and len(data) > schema["maxLength"]:
                raise LLMValidationError(f"{path}: string longer than maxLength {schema['maxLength']}")
        elif t == "integer":
            if isinstance(data, bool) or not isinstance(data, int):
                raise LLMValidationError(f"{path}: expected integer, got {type(data).__name__}")
            if "minimum" in schema and data < schema["minimum"]:
                raise LLMValidationError(f"{path}: integer {data} < minimum {schema['minimum']}")
            if "maximum" in schema and data > schema["maximum"]:
                raise LLMValidationError(f"{path}: integer {data} > maximum {schema['maximum']}")
        elif t == "number":
            if isinstance(data, bool) or not isinstance(data, (int, float)):
                raise LLMValidationError(f"{path}: expected number, got {type(data).__name__}")
            if "minimum" in schema and data < schema["minimum"]:
                raise LLMValidationError(f"{path}: number {data} < minimum {schema['minimum']}")
            if "maximum" in schema and data > schema["maximum"]:
                raise LLMValidationError(f"{path}: number {data} > maximum {schema['maximum']}")
        elif t == "boolean":
            if not isinstance(data, bool):
                raise LLMValidationError(f"{path}: expected boolean, got {type(data).__name__}")

    if "enum" in schema and data not in schema["enum"]:
        raise LLMValidationError(f"{path}: value {data!r} not in allowed enum {schema['enum']}")


def _normalize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON schema types to Gemini REST OpenAPI uppercase style and strip unsupported keys."""
    allowed_keys = {
        "type",
        "properties",
        "required",
        "items",
        "enum",
        "description",
        "nullable",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
    }
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k not in allowed_keys:
            continue
        if k == "type" and isinstance(v, str):
            out[k] = v.upper()
        elif k == "properties" and isinstance(v, dict):
            out[k] = {pk: _normalize_gemini_schema(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out[k] = _normalize_gemini_schema(v)
        else:
            out[k] = v
    return out


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _extract_response_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates")
    if not candidates:
        block = payload.get("promptFeedback", {})
        raise LLMValidationError(f"Gemini returned no candidates (promptFeedback={block}).")
    parts = candidates[0].get("content", {}).get("parts", [])
    texts = [p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
    if not texts:
        finish = candidates[0].get("finishReason", "UNKNOWN")
        raise LLMValidationError(f"Gemini candidate contained no text parts (finishReason={finish}).")
    return "".join(texts)


def _parse_retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(raw)
        return max(0.0, val)
    except (TypeError, ValueError):
        return None


def _parse_duration_seconds(raw: Any) -> float | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if not cleaned.endswith("s"):
        return None
    try:
        val = float(cleaned[:-1])
        return max(0.0, val)
    except ValueError:
        return None


def _classify_429(resp: Any) -> tuple[bool, float | None]:
    """Inspect a 429 response. Returns (is_daily_quota, suggested_retry_seconds)."""
    retry_after = _parse_retry_after(getattr(resp, "headers", None))
    raw_text = str(getattr(resp, "text", "") or "")

    daily_markers = ("perday", "per day", "daily", "requestsperday", "tokensperday")
    texts_to_check: list[str] = [raw_text]

    parsed_body: Any = None
    if raw_text:
        try:
            parsed_body = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed_body = None

    if isinstance(parsed_body, dict):
        err = parsed_body.get("error") or {}
        if isinstance(err, dict):
            msg = str(err.get("message") or "")
            texts_to_check.append(msg)
            details = err.get("details")
            if isinstance(details, list):
                for detail in details:
                    if not isinstance(detail, dict):
                        continue
                    dtype = str(detail.get("@type") or "")
                    if "RetryInfo" in dtype and retry_after is None:
                        retry_after = _parse_duration_seconds(detail.get("retryDelay"))
                    if "QuotaFailure" in dtype:
                        violations = detail.get("violations")
                        if isinstance(violations, list):
                            for v in violations:
                                if isinstance(v, dict):
                                    texts_to_check.append(str(v.get("quotaId") or ""))
                                    texts_to_check.append(str(v.get("quotaMetric") or ""))
                                    texts_to_check.append(str(v.get("description") or ""))

    combined = " ".join(texts_to_check).lower()
    is_daily = any(marker in combined for marker in daily_markers)
    return is_daily, retry_after


@dataclass
class LLMStats:
    total_requests: int = 0
    cache_hits: int = 0
    live_calls: int = 0
    retries: int = 0
    calls_by_model: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "live_calls": self.live_calls,
            "retries": self.retries,
            "calls_by_model": dict(self.calls_by_model),
        }


class LLMClient:
    """Gemini REST API client with caching, rate limiting, retries, and strict JSON validation."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        prompt_log_dir: Path | None = None,
        min_delay_seconds: float | None = None,
        max_retries: int | None = None,
        backoff_base: float | None = None,
        max_backoff: float | None = None,
        timeout_seconds: int | None = None,
        http_post: HttpPostFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.monotonic,
        jitter: bool = True,
    ) -> None:
        self._api_key = api_key
        self.cache_dir = Path(cache_dir) if cache_dir is not None else config.LLM_CACHE_DIR
        self.prompt_log_dir = Path(prompt_log_dir) if prompt_log_dir is not None else None
        self.min_delay_seconds = (
            config.LLM_MIN_DELAY_SECONDS if min_delay_seconds is None else float(min_delay_seconds)
        )
        self.max_retries = config.LLM_MAX_RETRIES if max_retries is None else int(max_retries)
        self.backoff_base = (
            config.LLM_BACKOFF_BASE_SECONDS if backoff_base is None else float(backoff_base)
        )
        self.max_backoff = (
            config.LLM_MAX_BACKOFF_SECONDS if max_backoff is None else float(max_backoff)
        )
        self.timeout_seconds = (
            config.LLM_TIMEOUT_SECONDS if timeout_seconds is None else int(timeout_seconds)
        )
        self._http_post = http_post or requests.post
        self._sleep = sleep_fn
        self._time = time_fn
        self._jitter = jitter
        self._last_call_ts: float | None = None
        self.stats = LLMStats()

    def _get_api_key(self) -> str:
        if self._api_key is not None:
            key = self._api_key.strip()
            if not key:
                raise RuntimeError("GEMINI_API_KEY is empty.")
            return key
        return config.get_gemini_api_key()

    def build_cache_key(
        self,
        *,
        model: str,
        prompt: str,
        temperature: float,
        repeat: int,
        schema: dict[str, Any] | None = None,
        system_instruction: str | None = None,
    ) -> str:
        """Build deterministic cache key from model, prompt, temperature, repeat, system, and schema."""
        canonical = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "temperature": float(temperature),
                "repeat": int(repeat),
                "system_instruction": system_instruction or "",
                "schema": schema or {},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return compute_hash(canonical)

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _enforce_delay(self) -> None:
        if self.min_delay_seconds <= 0 or self._last_call_ts is None:
            return
        elapsed = self._time() - self._last_call_ts
        remaining = self.min_delay_seconds - elapsed
        if remaining > 0:
            self._sleep(remaining)

    def _log_prompt(self, *, tag: str, model: str, cache_key: str, prompt: str, cache_hit: bool) -> None:
        if self.prompt_log_dir is None:
            return
        self.prompt_log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.prompt_log_dir / f"{tag}.jsonl"
        entry = {
            "ts": time.time(),
            "model": model,
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "prompt_sha256": compute_hash(prompt),
            "prompt_chars": len(prompt),
            "prompt": prompt,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def reset_stats(self) -> None:
        self.stats = LLMStats()

    def get_stats(self) -> dict[str, Any]:
        return self.stats.to_dict()

    def generate_json(
        self,
        *,
        model: str,
        prompt: str,
        schema: dict[str, Any] | type[BaseModel],
        temperature: float = 0.0,
        repeat: int = 0,
        system_instruction: str | None = None,
        use_cache: bool = True,
        log_tag: str = "calls",
    ) -> Any:
        """Call Gemini and return parsed JSON validated against a dict schema or Pydantic model."""
        pydantic_model: type[BaseModel] | None = None
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            pydantic_model = schema
            dict_schema: dict[str, Any] = schema.model_json_schema()
        elif isinstance(schema, dict):
            dict_schema = schema
        else:
            raise TypeError("schema must be a dict JSON schema or a Pydantic BaseModel subclass.")

        cache_key = self.build_cache_key(
            model=model,
            prompt=prompt,
            temperature=temperature,
            repeat=repeat,
            schema=dict_schema,
            system_instruction=system_instruction,
        )
        self.stats.total_requests += 1

        cache_path = self._cache_path(cache_key)
        if use_cache and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            parsed = cached["response"]
            self._validate(parsed, dict_schema, pydantic_model)
            self.stats.cache_hits += 1
            self._log_prompt(tag=log_tag, model=model, cache_key=cache_key, prompt=prompt, cache_hit=True)
            return parsed

        api_key = self._get_api_key()
        url = f"{config.GEMINI_API_BASE}/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": float(temperature),
                "responseMimeType": "application/json",
                "responseSchema": _normalize_gemini_schema(dict_schema),
            },
        }
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        last_err: str = "Unknown error"
        for attempt in range(self.max_retries + 1):
            self._enforce_delay()
            try:
                resp = self._http_post(url, headers=headers, json=body, timeout=self.timeout_seconds)
            except requests.RequestException as exc:
                self._last_call_ts = self._time()
                last_err = f"Network error calling Gemini ({type(exc).__name__})."
                if attempt < self.max_retries:
                    self.stats.retries += 1
                    self._sleep(self._backoff_seconds(attempt, None))
                    continue
                raise LLMRateLimitError(last_err) from exc

            self._last_call_ts = self._time()
            self.stats.live_calls += 1
            self.stats.calls_by_model[model] = self.stats.calls_by_model.get(model, 0) + 1

            status = int(resp.status_code)
            if status == 200:
                payload = resp.json()
                raw_text = _extract_response_text(payload)
                try:
                    parsed = json.loads(_strip_code_fences(raw_text))
                except json.JSONDecodeError as exc:
                    raise LLMValidationError(
                        f"Gemini returned invalid JSON for model {model}: {exc.msg}"
                    ) from exc

                self._validate(parsed, dict_schema, pydantic_model)

                if use_cache:
                    _atomic_write_json(
                        cache_path,
                        {
                            "model": model,
                            "temperature": float(temperature),
                            "repeat": int(repeat),
                            "cache_key": cache_key,
                            "response": parsed,
                        },
                    )
                self._log_prompt(tag=log_tag, model=model, cache_key=cache_key, prompt=prompt, cache_hit=False)
                return parsed

            safe_msg = self._safe_error_message(resp, api_key)
            if status == 429:
                is_daily, retry_after = _classify_429(resp)
                last_err = f"Gemini HTTP 429 for model {model}: {safe_msg}"
                if is_daily:
                    raise LLMRateLimitError(
                        f"Daily quota exceeded (stopping immediately without retry). {last_err}"
                    )
                if attempt < self.max_retries:
                    self.stats.retries += 1
                    self._sleep(self._backoff_seconds(attempt, retry_after))
                    continue
                raise LLMRateLimitError(f"Exceeded max retries ({self.max_retries}). Last error: {last_err}")
            if 500 <= status <= 599:
                last_err = f"Gemini HTTP {status} for model {model}: {safe_msg}"
                if attempt < self.max_retries:
                    self.stats.retries += 1
                    retry_after = _parse_retry_after(getattr(resp, "headers", None))
                    self._sleep(self._backoff_seconds(attempt, retry_after))
                    continue
                raise LLMRateLimitError(f"Exceeded max retries ({self.max_retries}). Last error: {last_err}")

            raise LLMError(f"Gemini HTTP {status} for model {model}: {safe_msg}")

        raise LLMRateLimitError(last_err)

    def _backoff_seconds(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, max(self.max_backoff, 120.0))
        delay = min(self.backoff_base * (2 ** attempt), self.max_backoff)
        if self._jitter:
            delay += random.uniform(0.0, min(1.0, delay * 0.25))
        return delay

    @staticmethod
    def _validate(
        parsed: Any,
        dict_schema: dict[str, Any],
        pydantic_model: type[BaseModel] | None,
    ) -> None:
        if pydantic_model is not None:
            try:
                pydantic_model.model_validate(parsed)
            except ValidationError as exc:
                raise LLMValidationError(f"Response failed Pydantic schema validation: {exc}") from exc
        else:
            validate_against_schema(parsed, dict_schema)

    @staticmethod
    def _safe_error_message(resp: Any, api_key: str) -> str:
        text = str(getattr(resp, "text", "") or "")
        if api_key and api_key in text:
            text = text.replace(api_key, "[REDACTED]")
        return text[:300].strip()
