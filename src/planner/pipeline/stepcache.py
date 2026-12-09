from __future__ import annotations

import hashlib
import json
from pathlib import Path

from planner.llm.types import Completion


class StepCache:
    """Disk-backed per-step LLM completion cache keyed by sha256(step, model_id, prompt_text, max_tokens)."""

    def __init__(self, cache_dir: Path = Path("data/cache/steps")) -> None:
        self.cache_dir = cache_dir

    def key_for(self, step: str, model_id: str, prompt_text: str, max_tokens: int) -> str:
        """Compute deterministic SHA256 hex digest for a single step call."""
        payload = json.dumps(
            {
                "step": step,
                "model_id": model_id,
                "prompt_text": prompt_text,
                "max_tokens": max_tokens,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, step: str, model_id: str, prompt_text: str, max_tokens: int) -> Completion | None:
        """Return cached Completion if present on disk, else None."""
        path = self.cache_dir / f"{self.key_for(step, model_id, prompt_text, max_tokens)}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return Completion(
            text=str(data["text"]),
            input_tokens=int(data["input_tokens"]),
            output_tokens=int(data["output_tokens"]),
            model_id=str(data["model_id"]),
            latency_ms=float(data.get("latency_ms", 0.0)),
            usage_estimated=bool(data.get("usage_estimated", False)),
        )

    def put(self, step: str, model_id: str, prompt_text: str, max_tokens: int, comp: Completion) -> None:
        """Persist a Completion to disk under its step cache key."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{self.key_for(step, model_id, prompt_text, max_tokens)}.json"
        payload = {
            "text": comp.text,
            "input_tokens": comp.input_tokens,
            "output_tokens": comp.output_tokens,
            "model_id": comp.model_id,
            "latency_ms": comp.latency_ms,
            "usage_estimated": comp.usage_estimated,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
