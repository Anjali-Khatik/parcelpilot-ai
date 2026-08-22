"""Groq ChatGroq client factory for ParcelPilot LangGraph nodes.

This module creates model instances only; prompts live in ``prompts.py`` and
business grounding must come from ParcelPilot application tools/data. It does
not enable Groq browser search, code interpreter, or external web tools.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import os
from threading import Lock
from typing import Any


GROQ_API_KEY_ENV = "GROQ_API_KEY"
GROQ_MODEL_ENV = "GROQ_MODEL"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TIMEOUT_SECONDS = 45.0
DEFAULT_MAX_RETRIES = 2

FORBIDDEN_TOOL_NAME_PARTS: frozenset[str] = frozenset(
    {
        "browser",
        "browser_search",
        "code_interpreter",
        "external_search",
        "google_search",
        "search_web",
        "web",
        "web_search",
    }
)
"""External capabilities that must not be bound to the ParcelPilot LLM."""


class GroqClientError(Exception):
    """Base error for Groq client configuration and invocation failures."""


class MissingGroqAPIKeyError(GroqClientError):
    """Raised when ``GROQ_API_KEY`` is not configured."""


class GroqDependencyError(GroqClientError):
    """Raised when required Groq/LangChain dependencies are unavailable."""


class ForbiddenToolBindingError(GroqClientError):
    """Raised when an external/web/code tool is passed to the LLM binder."""


@dataclass(frozen=True, slots=True)
class GroqLLMConfig:
    """Configuration for reliable support-oriented Groq chat models."""

    api_key: str
    model: str = DEFAULT_GROQ_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES

    @classmethod
    def from_env(cls) -> GroqLLMConfig:
        """Build configuration from environment variables."""

        _load_dotenv_if_available()
        api_key = os.getenv(GROQ_API_KEY_ENV, "").strip()
        if not api_key:
            raise MissingGroqAPIKeyError(
                f"{GROQ_API_KEY_ENV} is required to initialize the Groq LLM client."
            )

        model = os.getenv(GROQ_MODEL_ENV, DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        return cls(api_key=api_key, model=model)

    def cache_key(self) -> tuple[str, str, float, float, int]:
        """Return a cache key that does not expose the raw API key."""

        key_digest = sha256(self.api_key.encode("utf-8")).hexdigest()
        return (
            key_digest,
            self.model,
            self.temperature,
            self.timeout_seconds,
            self.max_retries,
        )

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise MissingGroqAPIKeyError(
                f"{GROQ_API_KEY_ENV} is required to initialize the Groq LLM client."
            )
        if not self.model.strip():
            raise GroqClientError("Groq model name must not be empty.")
        if not 0 <= self.temperature <= 2:
            raise GroqClientError("Groq temperature must be between 0 and 2.")
        if self.timeout_seconds <= 0:
            raise GroqClientError("Groq timeout_seconds must be greater than zero.")
        if self.max_retries < 0:
            raise GroqClientError("Groq max_retries must not be negative.")


_LLM_CACHE: dict[tuple[str, str, float, float, int], Any] = {}
_LLM_CACHE_LOCK = Lock()


def get_groq_llm(
    config: GroqLLMConfig | None = None,
    *,
    force_new: bool = False,
) -> Any:
    """Return a reusable ChatGroq instance."""

    resolved_config = config or GroqLLMConfig.from_env()
    if force_new:
        return create_groq_llm(resolved_config)

    cache_key = resolved_config.cache_key()
    with _LLM_CACHE_LOCK:
        llm = _LLM_CACHE.get(cache_key)
        if llm is None:
            llm = create_groq_llm(resolved_config)
            _LLM_CACHE[cache_key] = llm
        return llm


def create_groq_llm(config: GroqLLMConfig | None = None) -> Any:
    """Create a new ChatGroq model instance without caching it."""

    resolved_config = config or GroqLLMConfig.from_env()
    ChatGroq = _import_chat_groq()

    kwargs = {
        "model": resolved_config.model,
        "temperature": resolved_config.temperature,
        "timeout": resolved_config.timeout_seconds,
        "max_retries": resolved_config.max_retries,
        "api_key": resolved_config.api_key,
    }
    try:
        return ChatGroq(**kwargs)
    except TypeError:
        # Older langchain-groq releases used groq_api_key instead of api_key.
        kwargs.pop("api_key")
        kwargs["groq_api_key"] = resolved_config.api_key
        return ChatGroq(**kwargs)


def bind_tools(
    tools: Sequence[Any],
    *,
    llm: Any | None = None,
    config: GroqLLMConfig | None = None,
    tool_choice: str | dict[str, Any] | None = None,
) -> Any:
    """Bind safe application tools to a ChatGroq model."""

    _reject_forbidden_tools(tools)
    model = llm or get_groq_llm(config)
    if not hasattr(model, "bind_tools"):
        raise GroqClientError("Configured LLM does not support tool binding.")

    if tool_choice is None:
        return model.bind_tools(list(tools))
    return model.bind_tools(list(tools), tool_choice=tool_choice)


def with_structured_output(
    schema: type[Any],
    *,
    llm: Any | None = None,
    config: GroqLLMConfig | None = None,
    method: str | None = None,
    include_raw: bool = False,
) -> Any:
    """Return an LLM wrapper that parses responses into a Pydantic schema."""

    model = llm or get_groq_llm(config)
    if not hasattr(model, "with_structured_output"):
        raise GroqClientError("Configured LLM does not support structured output.")

    kwargs: dict[str, Any] = {"include_raw": include_raw}
    if method is not None:
        kwargs["method"] = method

    try:
        return model.with_structured_output(schema, **kwargs)
    except TypeError:
        if method is not None:
            kwargs.pop("method", None)
        return model.with_structured_output(schema, **kwargs)


def invoke_with_retry(
    messages: Any,
    *,
    llm: Any | None = None,
    config: GroqLLMConfig | None = None,
    **invoke_kwargs: Any,
) -> Any:
    """Invoke the model with tenacity retries for transient failures."""

    model = llm or get_groq_llm(config)
    retry, stop_after_attempt, wait_exponential, retry_if_exception_type = _import_tenacity()
    attempts = (config.max_retries + 1) if config is not None else (DEFAULT_MAX_RETRIES + 1)

    @retry(
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _invoke() -> Any:
        return model.invoke(messages, **invoke_kwargs)

    return _invoke()


def clear_groq_llm_cache() -> None:
    """Clear cached model instances, mainly for tests."""

    with _LLM_CACHE_LOCK:
        _LLM_CACHE.clear()


def _reject_forbidden_tools(tools: Sequence[Any]) -> None:
    for tool in tools:
        tool_name = _tool_name(tool)
        normalized = tool_name.lower().replace("-", "_")
        if any(part in normalized for part in FORBIDDEN_TOOL_NAME_PARTS):
            raise ForbiddenToolBindingError(
                f"Tool {tool_name!r} is not allowed for ParcelPilot Groq binding."
            )


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        for key in ("name", "title"):
            value = tool.get(key)
            if value:
                return str(value)
        function = tool.get("function")
        if isinstance(function, dict) and function.get("name"):
            return str(function["name"])

    for attribute in ("name", "__name__"):
        value = getattr(tool, attribute, None)
        if value:
            return str(value)

    return type(tool).__name__


def _import_chat_groq() -> Any:
    try:
        from langchain_groq import ChatGroq
    except ImportError as exc:
        raise GroqDependencyError(
            "langchain-groq is required to initialize ChatGroq."
        ) from exc

    return ChatGroq


def _import_tenacity() -> tuple[Any, Any, Any, Any]:
    try:
        from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
    except ImportError as exc:
        raise GroqDependencyError("tenacity is required for retryable LLM invocation.") from exc

    return retry, stop_after_attempt, wait_exponential, retry_if_exception_type


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    load_dotenv()


__all__ = [
    "DEFAULT_GROQ_MODEL",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TIMEOUT_SECONDS",
    "FORBIDDEN_TOOL_NAME_PARTS",
    "ForbiddenToolBindingError",
    "GROQ_API_KEY_ENV",
    "GROQ_MODEL_ENV",
    "GroqClientError",
    "GroqDependencyError",
    "GroqLLMConfig",
    "MissingGroqAPIKeyError",
    "bind_tools",
    "clear_groq_llm_cache",
    "create_groq_llm",
    "get_groq_llm",
    "invoke_with_retry",
    "with_structured_output",
]
