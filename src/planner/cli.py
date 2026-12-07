import typer

app = typer.Typer(help="Compliance Planner CLI.")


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
