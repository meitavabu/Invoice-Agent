"""Single-request OpenAI-compatible model adapter (Cloudflare Workers AI default; Google AI Studio / Groq fallback)."""
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent.settings import GEMINI_ENDPOINT, Settings
from contracts.contract import Fault, ModelOption, Success

ENDPOINT = GEMINI_ENDPOINT
DEFAULT_MAX_TOKENS = 4096


class FunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    type: str
    function: FunctionCall
    extra_content: dict[str, Any] | None = None


class AssistantMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)

    def history_entry(self) -> dict:
        message: dict[str, Any] = {"role": self.role, "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                tc.model_dump(exclude_none=True) for tc in self.tool_calls
            ]
        extra = getattr(self, "extra_content", None)
        if extra is not None:
            message["extra_content"] = extra
        return message


class Choice(BaseModel):
    message: AssistantMessage


class Completion(BaseModel):
    choices: list[Choice] = Field(min_length=1)


class ProviderError(Exception):
    def __init__(self, fault: Fault):
        self.fault = fault
        super().__init__(fault.message)


def _provider_detail(response: httpx.Response, limit: int = 240) -> str:
    """Return the provider's structured error message, shortened, or "" if there is none.

    Without this a failed request is only "HTTP 400", which hides whether the cause
    was a malformed tool call, a bad model name or a quota. Only the `message` field
    of a JSON error body is used; a raw response body is never passed on.
    """
    def find_message(node: Any) -> str | None:
        if isinstance(node, dict):
            message = node.get("message")
            if isinstance(message, str) and message.strip():
                return message
            children = list(node.values())
        elif isinstance(node, list):
            children = node
        else:
            return None
        for child in children:
            found = find_message(child)
            if found:
                return found
        return None

    try:
        detail = find_message(response.json())
    except Exception:
        return ""
    return " ".join((detail or "").split())[:limit]


def list_models(settings: Settings) -> Success[list[ModelOption]]:
    return Success[list[ModelOption]](ok=True, data=settings.model_options())


class ModelCheckResult(BaseModel):
    """Summary of tool-call probe attempts for a single configured model."""

    model_id: str
    successes: int
    attempts: int
    error: str | None = None

    @property
    def passed(self) -> bool:
        """Return True when at least one attempt ran and every attempt succeeded."""
        return self.attempts > 0 and self.successes == self.attempts


def probe_models(
    settings: Settings,
    messages: list[dict],
    tools: list[dict],
    validator: Callable[[AssistantMessage], bool],
    *,
    attempts: int = 1,
    client: httpx.Client | None = None,
) -> list[ModelCheckResult]:
    """Run the same prompt, tools, and validator across all configured models."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    results: list[ModelCheckResult] = []
    for option in list_models(settings).data:
        successes = 0
        error: str | None = None
        for _ in range(attempts):
            try:
                result = complete(
                    settings,
                    messages,
                    tools,
                    model_id=option.model_id,
                    client=client,
                )
                if validator(result):
                    successes += 1
            except ProviderError as exc:
                error = exc.fault.message
            except ValidationError:
                error = "Invalid tool arguments."
        results.append(
            ModelCheckResult(
                model_id=option.model_id,
                successes=successes,
                attempts=attempts,
                error=error,
            )
        )
    return results


def complete(settings: Settings, messages: list[dict], tools: list[dict], *,
             model_id: str | None = None, client: httpx.Client | None = None) -> AssistantMessage:
    model = settings.primary_model if model_id is None else model_id
    if model not in (settings.primary_model, settings.comparison_model):
        raise ProviderError(Fault(code="invalid_input", message="המודל המבוקש אינו מוגדר.", retryable=False))
    key = settings.live_key()
    endpoint = settings.active_endpoint()
    provider = settings.active_provider_name()
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": DEFAULT_MAX_TOKENS,
    }
    if tools:
        payload.update(tools=tools, tool_choice="auto")
    post = client.post if client else httpx.post
    try:
        response = post(endpoint, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=45)
    except httpx.RequestError:
        raise ProviderError(Fault(code="model_unavailable", message=f"החיבור ל־{provider} נכשל.", retryable=True)) from None
    if response.status_code == 429:
        detail = _provider_detail(response)
        suffix = f" ({detail})" if detail else ""
        raise ProviderError(Fault(code="rate_limited", message=f"מכסת {provider} הושגה. נסו שוב מאוחר יותר.{suffix}", retryable=True))
    if not response.is_success:
        status = response.status_code
        detail = _provider_detail(response)
        suffix = f" {detail}" if detail else ""
        raise ProviderError(Fault(code="model_unavailable", message=f"בקשת {provider} נכשלה (HTTP {status}).{suffix}", retryable=status >= 500))
    try:
        return Completion.model_validate_json(response.content).choices[0].message
    except ValidationError:
        raise ProviderError(Fault(code="model_unavailable", message=f"התקבלה תשובה לא תקינה מ־{provider}.", retryable=False)) from None
