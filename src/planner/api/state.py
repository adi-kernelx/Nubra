from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
from typing import Callable

from dotenv import load_dotenv
import yaml

from planner.api.schemas import PipelineConfig
from planner.budget.ledger import Ledger
from planner.config import ModelConfig, Settings, apply_judge_override, load_models
from planner.corpus import DocMeta, load_corpus
from planner.llm.breaker import CircuitBreaker
from planner.llm.gateway import LLMGateway, ReliabilityConfig
from planner.llm.ratelimit import SlidingWindowLimiter
from planner.llm.registry import ClientPool, build_adapters
from planner.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)


@dataclass
class AppState:
    settings: Settings
    models: dict[str, ModelConfig]
    selected: dict[str, list[str]]
    pipeline_cfg: PipelineConfig
    corpus: dict[str, DocMeta]
    prompts: dict[str, str]
    ledger: Ledger
    gateway: LLMGateway
    retriever: Retriever
    semaphore: asyncio.Semaphore
    pool: ClientPool
    ready: bool
    clock: Callable[[], float] = time.monotonic


def _load_prompts(prompts_dir: Path) -> dict[str, str]:
    prompts = {
        name: (prompts_dir / f"{name}.md").read_text(encoding="utf-8")
        for name in ("analyze", "draft", "verify", "repair")
    }
    for opt in ("oqcheck", "judge"):
        path = prompts_dir / f"{opt}.md"
        if path.exists():
            prompts[opt] = path.read_text(encoding="utf-8")
    return prompts



def _log_model_reference_problems(
    defined: set[str],
    available: set[str],
    raw_selected: dict[str, list[str]],
    required_steps: list[str],
    judge_chain: list[str],
    selected_path: str,
) -> None:
    """Log every model id in selected.yaml or eval.judge_chain that cannot be used, and why."""
    for step, chain in raw_selected.items():
        for mid in chain:
            if mid not in defined:
                logger.error("%s step '%s' names model '%s', which is not defined in models.yaml", selected_path, step, mid)
    for step in required_steps:
        chain = raw_selected.get(step, [])
        if not any(mid in available for mid in chain):
            logger.error(
                "No usable model for step '%s' (listed: %s). Add a model id from models.yaml whose API key is set "
                "to %s, or run `planner optimize` to write it.",
                step,
                chain or "none",
                selected_path,
            )
    if judge_chain and not any(mid in available for mid in judge_chain):
        logger.warning(
            "pipeline.yaml eval.judge_chain %s has no usable model; `planner eval` and `planner optimize` will fail "
            "until it names a model from models.yaml whose API key is set.",
            judge_chain,
        )

def build_app_state(
    settings: Settings | None = None,
    pipeline_path: Path | None = None,
    selected_path: Path | None = None,
    corpus_path: Path = Path("config/corpus.yaml"),
    prompts_dir: Path = Path("prompts"),
    warm_retriever: bool = True,
) -> AppState:
    cfg_settings = settings or Settings()
    eff_pipeline_path = pipeline_path or Path(cfg_settings.PIPELINE_CONFIG)
    eff_selected_path = selected_path or Path(cfg_settings.SELECTED_CONFIG)
    raw_pipeline = yaml.safe_load(eff_pipeline_path.read_text(encoding="utf-8"))
    if cfg_settings.MAX_IN_FLIGHT is not None:
        raw_pipeline["max_in_flight"] = cfg_settings.MAX_IN_FLIGHT
    apply_judge_override(raw_pipeline, cfg_settings.JUDGE_CHAIN)
    pipeline_cfg = PipelineConfig.model_validate(raw_pipeline)
    rel_cfg = ReliabilityConfig.model_validate(raw_pipeline.get("reliability", {}))
    raw_selected: dict[str, list[str]] = yaml.safe_load(eff_selected_path.read_text(encoding="utf-8")) or {}

    models_file = load_models(cfg_settings.MODELS_CONFIG)
    available: dict[str, ModelConfig] = {}
    for m in models_file.models:
        if os.environ.get(m.api_key_env):
            available[m.id] = m
        else:
            logger.warning("Dropping model %s: missing environment variable %s", m.id, m.api_key_env)

    selected = {
        step: [mid for mid in chain if mid in available]
        for step, chain in raw_selected.items()
    }
    required_steps = ["analyze", "draft"] + (["verify"] if pipeline_cfg.steps.verify.enabled else [])
    ready = all(len(selected.get(s, [])) > 0 for s in required_steps)
    _log_model_reference_problems(
        {m.id for m in models_file.models},
        set(available),
        raw_selected,
        required_steps,
        pipeline_cfg.eval.judge_chain if pipeline_cfg.eval else [],
        str(eff_selected_path),
    )

    pool = ClientPool()
    avail_list = list(available.values())
    adapters = build_adapters(avail_list, pool)
    limiters = {
        m.id: SlidingWindowLimiter(
            rpm=m.limits.requests_per_minute,
            tpm=m.limits.tokens_per_minute,
            safety=rel_cfg.limit_safety,
            requests_per_day=m.limits.requests_per_day,
            tokens_per_day=m.limits.tokens_per_day,
            model_id=m.id,
        )
        for m in avail_list
    }
    breakers = {
        m.id: CircuitBreaker(
            failure_threshold=rel_cfg.breaker_failure_threshold,
            window_s=rel_cfg.breaker_window_s,
            cooldown_s=rel_cfg.breaker_cooldown_s,
        )
        for m in avail_list
    }
    ledger = Ledger(cfg_settings.TOTAL_BUDGET_USD)
    gateway = LLMGateway(available, adapters, limiters, breakers, ledger, rel_cfg)

    retriever = Retriever()
    if warm_retriever:
        retriever._ensure_dense()
        retriever._ensure_reranker()

    return AppState(
        settings=cfg_settings,
        models=available,
        selected=selected,
        pipeline_cfg=pipeline_cfg,
        corpus=load_corpus(corpus_path),
        prompts=_load_prompts(prompts_dir),
        ledger=ledger,
        gateway=gateway,
        retriever=retriever,
        semaphore=asyncio.Semaphore(pipeline_cfg.max_in_flight),
        pool=pool,
        ready=ready,
    )
