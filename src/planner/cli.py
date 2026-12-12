import asyncio
import logging
from pathlib import Path
from dotenv import load_dotenv
import typer
import uvicorn

app = typer.Typer(help="Compliance Planner CLI.")
run_optimize_cli = None


@app.command()
def serve() -> None:
    """Start the FastAPI service with 1 worker on port 8000."""
    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run("planner.api.app:create_app", factory=True, host="0.0.0.0", port=8000, workers=1)


@app.command()
def ingest() -> None:
    """Ingest all corpus documents into chunks and report."""
    from planner.ingest.run import run_ingest

    chunks, report = run_ingest()
    typer.echo(f"Ingested {len(chunks)} chunks across {len(report)} documents.")


@app.command(name="retrieval-eval")
def retrieval_eval() -> None:
    """Evaluate retrieval configs on eval/retrieval_gold.jsonl."""
    from planner.retrieval.evaluate import run_retrieval_eval

    run_retrieval_eval()


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [x.strip() for x in raw.split(",") if x.strip()]
    return items or None


@app.command()
def optimize(
    eval_file: Path = typer.Option(Path("eval/scenarios.jsonl"), "--eval", help="Path to scenarios.jsonl"),
    min_quality: float = typer.Option(0.8, "--min-quality", help="Minimum required quality bar"),
    budget_usd: float = typer.Option(5.0, "--budget-usd", help="Max optimizer USD budget"),
    split: str = typer.Option("dev", "--split", help="Split: all|dev|holdout"),
    concurrency: int = typer.Option(2, "--concurrency", min=1, help="Max concurrent scenarios"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print optimization plan with no evaluations"),
    models: str | None = typer.Option(None, "--models", help="Comma-separated model ids to search"),
    screen_n: int = typer.Option(6, "--screen-n", min=1, help="Number of scenarios per model in screen phase"),
    rungs: str = typer.Option("6,12", "--rungs", help="Comma-separated successive halving rung sizes"),
    max_evals: int | None = typer.Option(None, "--max-evals", min=1, help="Stop starting new evals after N scenarios"),
    seed: int = typer.Option(7, "--seed", help="Random seed for representative scenario ordering"),
) -> None:
    """Run constrained model optimization."""
    fn = run_optimize_cli
    if fn is None:
        from planner.optimize.run import run_optimize_cli as fn

    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(
        fn(
            eval_file=eval_file,
            min_quality=min_quality,
            budget_usd=budget_usd,
            split=split,
            concurrency=concurrency,
            dry_run=dry_run,
            models_filter=_parse_str_list(models),
            screen_n=screen_n,
            rungs=_parse_int_list(rungs),
            max_evals=max_evals,
            seed=seed,
        )
    )


@app.command(name="eval")
def eval_cmd(
    eval_file: Path = typer.Option(Path("eval/scenarios.jsonl"), "--eval", help="Path to scenarios.jsonl"),
    split: str = typer.Option("all", "--split", help="Split: all|dev|holdout"),
    concurrency: int = typer.Option(2, "--concurrency", min=1, help="Max concurrent scenarios"),
) -> None:
    """Run evaluation."""
    from planner.evaluation.runner import run_eval

    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(run_eval(scenarios_path=eval_file, split=split, concurrency=concurrency))


def _optimize_cli(
    eval_file: Path = typer.Option(Path("eval/scenarios.jsonl"), "--eval", help="Path to scenarios.jsonl"),
    min_quality: float = typer.Option(0.8, "--min-quality", help="Minimum required quality bar"),
    budget_usd: float = typer.Option(5.0, "--budget-usd", help="Max optimizer USD budget"),
    split: str = typer.Option("dev", "--split", help="Split: all|dev|holdout"),
    concurrency: int = typer.Option(2, "--concurrency", min=1, help="Max concurrent scenarios"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print optimization plan with no evaluations"),
    models: str | None = typer.Option(None, "--models", help="Comma-separated model ids to search"),
    screen_n: int = typer.Option(6, "--screen-n", min=1, help="Number of scenarios per model in screen phase"),
    rungs: str = typer.Option("6,12", "--rungs", help="Comma-separated successive halving rung sizes"),
    max_evals: int | None = typer.Option(None, "--max-evals", min=1, help="Stop starting new evals after N scenarios"),
    seed: int = typer.Option(7, "--seed", help="Random seed for representative scenario ordering"),
) -> None:
    fn = run_optimize_cli
    if fn is None:
        from planner.optimize.run import run_optimize_cli as fn

    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(
        fn(
            eval_file=eval_file,
            min_quality=min_quality,
            budget_usd=budget_usd,
            split=split,
            concurrency=concurrency,
            dry_run=dry_run,
            models_filter=_parse_str_list(models),
            screen_n=screen_n,
            rungs=_parse_int_list(rungs),
            max_evals=max_evals,
            seed=seed,
        )
    )


def optimize_main() -> None:
    typer.run(_optimize_cli)


def _eval_cli(
    eval_file: Path = typer.Option(Path("eval/scenarios.jsonl"), "--eval", help="Path to scenarios.jsonl"),
    split: str = typer.Option("all", "--split", help="Split: all|dev|holdout"),
    concurrency: int = typer.Option(2, "--concurrency", min=1, help="Max concurrent scenarios"),
) -> None:
    from planner.evaluation.runner import run_eval

    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(run_eval(scenarios_path=eval_file, split=split, concurrency=concurrency))


def eval_main() -> None:
    typer.run(_eval_cli)
