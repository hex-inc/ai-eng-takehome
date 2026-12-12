#!/usr/bin/env python3
"""Interactive REPL for your agent framework.

This script provides a command-line interface to interact with your agent,
showing the agent's completed responses, tool calls and results.

When the agent submits an answer, the REPL runs the submitted SQL and shows the
result. If the question is one of the eval cases, the REPL also scores the answer
against that case's gold query, the same way `uv run evaluate` does. Type
`/eval 3` to ask hard case 3, or `/eval easy 3` for easy case 3.
"""

import argparse
import sys
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from evaluation.compare import loosely_compare_dataframes
from evaluation.evaluate import EvalCase, _dataframe_to_table, load_eval_cases
from framework.agent import ANSWER_SUBMITTED_PREFIX, Agent, AgentEvent, EventType, Tool
from framework.database import DatabaseNotReadyError, check_database, execute_query
from framework.llm import MissingApiKeyError, OpenRouterConfig, resolve_api_key
from framework.stream_printer import StreamPrinter
from tools.submit_answer import SUBMIT_ANSWER

EVAL_DATA_DIR = Path(__file__).parent / "evaluation" / "data"


def create_tools() -> dict[str, Tool]:
    """Create the tools for the agent.

    Returns:
        Dictionary mapping tool names to Tool instances.
    """
    return {
        SUBMIT_ANSWER.name: SUBMIT_ANSWER,
        # You can add your own tools here to test!
    }


def create_agent(api_key: str) -> Agent:
    """Create and configure the agent with default settings.

    Args:
        api_key: OpenRouter API key.

    Returns:
        Configured Agent instance.
    """
    config = OpenRouterConfig(api_key=api_key)
    tools = create_tools()
    return Agent(config=config, tools=tools)


def load_eval_splits() -> dict[str, list[EvalCase]]:
    """Load the easy and hard eval cases, keyed by split name."""
    splits: dict[str, list[EvalCase]] = {}
    for split in ("easy", "hard"):
        eval_file = EVAL_DATA_DIR / f"evals_{split}.json"
        if eval_file.exists():
            splits[split] = load_eval_cases(eval_file)
    return splits


def _normalize(prompt: str) -> str:
    return " ".join(prompt.lower().split())


def find_eval_case(prompt: str, splits: dict[str, list[EvalCase]]) -> EvalCase | None:
    """Return the eval case whose prompt matches the question, if there is one."""
    wanted = _normalize(prompt)
    for cases in splits.values():
        for case in cases:
            if _normalize(case.prompt) == wanted:
                return case
    return None


def parse_eval_command(
    user_input: str, splits: dict[str, list[EvalCase]]
) -> tuple[EvalCase | None, str | None, str | None]:
    """Parse `/eval <n>` or `/eval <easy|hard> <n>`.

    Returns:
        (case, label, None) if the command names a case, where label is a description
        such as "hard case 3"; (None, None, message) if it is malformed; or
        (None, None, None) if the input is not an eval command.
    """
    parts = user_input.strip().lower().split()
    if not parts or parts[0] != "/eval":
        return None, None, None
    usage = "Usage: /eval <n> for a hard case, or /eval easy <n>."
    if len(parts) == 2:
        split, number = "hard", parts[1]
    elif len(parts) == 3:
        split, number = parts[1], parts[2]
    else:
        return None, None, usage
    if split not in splits or not number.isdigit():
        return None, None, usage
    cases = splits[split]
    index = int(number)
    if not 1 <= index <= len(cases):
        return None, None, f"The {split} set has cases 1 to {len(cases)}."
    return cases[index - 1], f"{split} case {index}", None


def capture_submission(
    events: Iterator[AgentEvent], submitted: list[str]
) -> Iterator[AgentEvent]:
    """Pass events through, recording any SQL the agent submits into `submitted`."""
    for event in events:
        if (
            event.type == EventType.TOOL_EXECUTION_END
            and event.data.get("name") == SUBMIT_ANSWER.name
        ):
            result = str(event.data.get("result", ""))
            if result.startswith(ANSWER_SUBMITTED_PREFIX):
                submitted.append(result[len(ANSWER_SUBMITTED_PREFIX) :].strip())
        yield event


def show_submission(query: str, case: EvalCase | None, console: Console) -> None:
    """Run the submitted SQL, print its result, and score it if the question is an eval case."""
    result = execute_query(query)
    if not result.is_success or result.dataframe is None:
        console.print(f"[red]The submitted query failed:[/red] {result.error_message}")
        if case is not None:
            console.print("[bold red]FAIL[/bold red] (the submitted query did not run)")
        return

    df = result.dataframe
    console.print(_dataframe_to_table(df, f"Submitted result ({df.height} rows, {df.width} cols)"))

    if case is None:
        console.print("[dim]This question is not an eval case, so there is no score.[/dim]")
        return

    gold = execute_query(case.gold_query)
    if not gold.is_success or gold.dataframe is None:
        console.print(f"[red]The gold query failed:[/red] {gold.error_message}")
        return
    if loosely_compare_dataframes(gold.dataframe, df):
        console.print("[bold green]PASS[/bold green] (matches the gold result)")
    else:
        gold_df = gold.dataframe
        gold_title = f"Gold result ({gold_df.height} rows, {gold_df.width} cols)"
        console.print(_dataframe_to_table(gold_df, gold_title))
        console.print("[bold red]FAIL[/bold red] (does not match the gold result)")
        console.print(f"[dim]Gold query: {case.gold_query}[/dim]")


def print_welcome(console: Console) -> None:
    """Print a welcome message and usage instructions."""
    welcome_text = (
        "[bold cyan]Agent Interactive REPL[/bold cyan]\n\n"
        "Enter your prompts to interact with the agent.\n"
        "The agent has access to tools for answering questions.\n"
        "When the agent submits SQL, the REPL runs it and shows the result.\n\n"
        "[dim]Commands:[/dim]\n"
        "  [yellow]quit[/yellow] or [yellow]exit[/yellow] - Exit the REPL\n"
        "  [yellow]reset[/yellow] - Reset the conversation history\n"
        "  [yellow]/eval 3[/yellow] - Ask hard eval case 3 and score the answer\n"
        "  [yellow]help[/yellow] - Show this help message"
    )
    console.print(Panel(welcome_text, title="Welcome", border_style="blue"))


def print_help(console: Console) -> None:
    """Print help information."""
    help_text = (
        "[bold]Available Commands:[/bold]\n\n"
        "  [yellow]quit[/yellow] / [yellow]exit[/yellow] - Exit the interactive session\n"
        "  [yellow]reset[/yellow] - Clear conversation history and start fresh\n"
        "  [yellow]/eval <n>[/yellow] - Ask hard eval case n in a fresh conversation\n"
        "  [yellow]/eval easy <n>[/yellow] - Ask easy eval case n in a fresh conversation\n"
        "  [yellow]help[/yellow] - Display this help message\n\n"
        "[bold]Tips:[/bold]\n"
        "  - The REPL runs every submitted query and prints the result\n"
        "  - Questions that match an eval case are scored against the gold query\n"
        "  - Multi-line input is not supported; keep prompts on a single line"
    )
    console.print(Panel(help_text, title="Help", border_style="green"))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Interactive REPL for the agent framework"
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=(
            "OpenRouter API key (default: OPENROUTER_API_KEY from the environment "
            "or the .env file)"
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Run the interactive REPL."""
    args = parse_args()

    console = Console()
    try:
        api_key = resolve_api_key(args.api_key)
        check_database()
    except (MissingApiKeyError, DatabaseNotReadyError) as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    eval_splits = load_eval_splits()
    printer = StreamPrinter(
        show_thinking=True,
        show_tool_calls=True,
        show_tool_results=True,
        console=console,
    )

    print_welcome(console)

    agent = create_agent(api_key)
    with closing(agent.client):
        _run_session(agent, eval_splits, printer, console)


def _run_session(
    agent: Agent,
    eval_splits: dict[str, list[EvalCase]],
    printer: StreamPrinter,
    console: Console,
) -> None:
    """Read prompts and show each model turn and tool result until the user exits."""
    while True:
        try:
            # Get user input
            user_input = Prompt.ask("[bold blue]You[/bold blue]")

            # Handle empty input
            if not user_input.strip():
                continue

            # Handle special commands
            command = user_input.strip().lower()
            if command in ("quit", "exit"):
                console.print("\n[dim]Goodbye![/dim]")
                break
            elif command == "reset":
                agent.reset_conversation()
                console.print("[yellow]Conversation reset.[/yellow]\n")
                continue
            elif command == "help":
                print_help(console)
                continue

            # `/eval <n>` asks an eval case in a fresh conversation
            case, case_label, eval_message = parse_eval_command(user_input, eval_splits)
            if eval_message is not None:
                console.print(f"[yellow]{eval_message}[/yellow]\n")
                continue
            if case is not None:
                agent.reset_conversation()
                user_input = case.prompt
                console.print(
                    f"\n[dim]Starting a fresh conversation and asking {case_label}:[/dim]"
                )
                console.print(f"[bold blue]You[/bold blue]: {user_input}")
            else:
                case = find_eval_case(user_input, eval_splits)

            # Show model turns and tool events as the agent runs.
            console.print()
            submitted: list[str] = []
            events = capture_submission(agent.run(user_input), submitted)
            printer.print_stream(events)
            console.print()

            # Run whatever the agent submitted, and score it if this is an eval case
            if submitted:
                show_submission(submitted[-1], case, console)
                console.print()

        except KeyboardInterrupt:
            console.print("\n\n[dim]Interrupted. Type 'quit' to exit.[/dim]\n")
            continue
        except EOFError:
            console.print("\n[dim]Goodbye![/dim]")
            break


if __name__ == "__main__":
    main()
