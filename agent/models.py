"""Single-request OpenAI-compatible model adapter (Google AI Studio default, Groq fallback)."""
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent.settings import GEMINI_ENDPOINT, Settings
from contracts.contract import Fault, ModelOption, Success

ENDPOINT = GEMINI_ENDPOINT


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
        message = self.model_dump()
        if not self.tool_calls:
            del message["tool_calls"]
        else:
            message["tool_calls"] = [
                tc.model_dump(exclude_none=True) for tc in self.tool_calls
            ]
        return message


class Choice(BaseModel):
    message: AssistantMessage


class Completion(BaseModel):
    choices: list[Choice] = Field(min_length=1)


class ProviderError(Exception):
    def __init__(self, fault: Fault):
        self.fault = fault
        super().__init__(fault.message)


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
    payload = {"model": model, "messages": messages, "temperature": 0}
    if tools:
        payload.update(tools=tools, tool_choice="auto")
    post = client.post if client else httpx.post
    try:
        response = post(endpoint, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=45)
    except httpx.RequestError:
        raise ProviderError(Fault(code="model_unavailable", message=f"החיבור ל־{provider} נכשל.", retryable=True)) from None
    if response.status_code == 429:
        raise ProviderError(Fault(code="rate_limited", message=f"מכסת {provider} הושגה. נסו שוב מאוחר יותר.", retryable=True))
    if not response.is_success:
        status = response.status_code
        raise ProviderError(Fault(code="model_unavailable", message=f"בקשת {provider} נכשלה (HTTP {status}).", retryable=status >= 500))
    try:
        return Completion.model_validate_json(response.content).choices[0].message
    except ValidationError:
        raise ProviderError(Fault(code="model_unavailable", message=f"התקבלה תשובה לא תקינה מ־{provider}.", retryable=False)) from None
