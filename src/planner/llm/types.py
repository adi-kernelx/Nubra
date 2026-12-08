from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class Completion(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str
    latency_ms: float
    usage_estimated: bool = False


@dataclass(frozen=True)
class AttemptLog:
    step: str
    model_id: str
    outcome: str
    latency_ms: float


class LLMError(Exception):
    def __init__(self, model_id: str, message: str = "") -> None:
        self.model_id = model_id
        super().__init__(message or f"{type(self).__name__}({model_id})")


class RateLimitedError(LLMError):
    def __init__(self, model_id: str, retry_after_s: float | None = None, message: str = "") -> None:
        self.retry_after_s = retry_after_s
        super().__init__(model_id, message or f"Rate limited on {model_id} (retry_after={retry_after_s})")


class ProviderTimeoutError(LLMError):
    pass


class ProviderServerError(LLMError):
    def __init__(self, model_id: str, status: int, message: str = "") -> None:
        self.status = status
        super().__init__(model_id, message or f"Server error {status} on {model_id}")


class ProviderClientError(LLMError):
    def __init__(self, model_id: str, status: int, message: str = "") -> None:
        self.status = status
        super().__init__(model_id, message or f"Client error {status} on {model_id}")


class RequestTooLargeError(LLMError):
    pass


class AllModelsFailedError(Exception):
    def __init__(
        self,
        step: str,
        last_error_type: str,
        attempts: list[AttemptLog] | None = None,
    ) -> None:
        self.step = step
        self.last_error_type = last_error_type
        self.attempts = attempts or []
        super().__init__(f"All models failed for step '{step}' (last={last_error_type})")


class LLMAdapter(Protocol):
    async def complete(
        self,
        messages: list[Message],
        max_tokens: int,
        json_mode: bool,
        timeout_s: float,
    ) -> Completion: ...
