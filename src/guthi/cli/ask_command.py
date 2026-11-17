"""guthi ask: send one question to a running node and print the final answer."""

import httpx
import typer

DEFAULT_NODE_ADDRESS = "http://127.0.0.1:8100"
NETWORK_MARGIN_S = 10.0  # added to the deadline for the HTTP timeout


def ask_question(
    text: str = typer.Argument(..., help="The question."),
    node: str = typer.Option(DEFAULT_NODE_ADDRESS, "--node", help="Address of a running node."),
    deadline_s: float | None = typer.Option(None, "--deadline", help="Deadline in seconds."),
) -> None:
    """Ask a running swarm one question."""
    body: dict[str, object] = {"text": text}
    if deadline_s is not None:
        body["deadline_s"] = deadline_s
    timeout_s = (deadline_s or 20.0) + NETWORK_MARGIN_S
    try:
        response = httpx.post(node.rstrip("/") + "/v1/ask", json=body, timeout=timeout_s)
        response.raise_for_status()
    except httpx.HTTPError as error:
        typer.echo(f"Could not ask {node}: {error}", err=True)
        raise typer.Exit(code=1) from error
    answer = response.json()
    typer.echo(answer["text"])
    typer.echo(
        f"\n[{answer['method']} | asked: {', '.join(answer['experts_asked']) or '-'} | "
        f"answered: {', '.join(answer['experts_answered']) or '-'} | "
        f"{answer['latency_s']:.1f} s]",
        err=True,
    )
