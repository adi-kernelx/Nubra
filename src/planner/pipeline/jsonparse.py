from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class ParseError(Exception):
    pass


class BadModelOutputError(Exception):
    def __init__(self, step: str, message: str, model_id: str | None = None) -> None:
        self.step = step
        self.model_id = model_id
        super().__init__(f"Bad output on step '{step}': {message}")


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = FENCE_RE.sub("", s).strip()
    return s


def parse_json(text: str, schema: type[T]) -> T:
    cleaned = _strip_fences(text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ParseError("No JSON object found in model output")

    raw_obj = cleaned[start : end + 1]
    try:
        data = json.loads(raw_obj)
    except json.JSONDecodeError as exc:
        raise ParseError(f"Invalid JSON: {exc}") from exc

    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        raise ParseError(f"Schema validation failed: {exc}") from exc
