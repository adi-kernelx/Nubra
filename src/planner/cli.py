import typer

from planner.ingest.run import run_ingest
from planner.retrieval.evaluate import run_retrieval_eval

app = typer.Typer(help="Compliance Planner CLI.")


@app.command()
def ingest() -> None:
    """Ingest all corpus documents into chunks and report."""
    chunks, report = run_ingest()
    typer.echo(f"Ingested {len(chunks)} chunks across {len(report)} documents.")


@app.command(name="retrieval-eval")
def retrieval_eval() -> None:
    """Evaluate retrieval configs on eval/retrieval_gold.jsonl."""
    run_retrieval_eval()


@app.command()
def optimize() -> None:
    """Run model optimization."""
    optimize_main()


@app.command(name="eval")
def eval_cmd() -> None:
    """Run evaluation."""
    eval_main()


def optimize_main() -> None:
    print("not implemented yet")


def eval_main() -> None:
    print("not implemented yet")
