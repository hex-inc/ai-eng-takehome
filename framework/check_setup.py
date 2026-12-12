#!/usr/bin/env python3
"""Check that this machine is ready to run the agent.

Run `uv run check-setup`. It confirms that the database opens and that your
OpenRouter API key works, and tells you how to fix whatever is missing.
"""

import sys
from contextlib import closing

import httpx
from openrouter.components import ChatUserMessage
from openrouter.errors import OpenRouterError
from rich.console import Console

from framework.database import DatabaseNotReadyError, check_database
from framework.llm import (
    CompletionError,
    MissingApiKeyError,
    OpenRouterClient,
    OpenRouterConfig,
    resolve_api_key,
)


def _check_api_key(api_key: str) -> str | None:
    """Send one small request to OpenRouter. Returns an error message, or None if it worked."""
    config = OpenRouterConfig(api_key=api_key, max_tokens=64)
    try:
        with closing(OpenRouterClient(config)) as client:
            client.chat_completion([ChatUserMessage(role="user", content="Reply with OK.")])
    except OpenRouterError as e:
        if e.status_code in (401, 403):
            return f"OpenRouter rejected the key (HTTP {e.status_code}). Check that you copied it."
        if e.status_code == 200:
            return "OpenRouter returned an invalid completion. Try again."
        return f"OpenRouter returned HTTP {e.status_code}."
    except httpx.HTTPError as e:
        return f"Could not reach OpenRouter ({e})."
    except CompletionError as e:
        return str(e)
    return None


def main() -> None:
    """Run the setup checks and exit non-zero if any of them fails."""
    console = Console()
    ok = True

    try:
        schema_count = check_database()
        console.print(f"[green]OK[/green]    Database opens ({schema_count} schemas).")
    except DatabaseNotReadyError as e:
        ok = False
        console.print(f"[red]FAIL[/red]  Database: {e}")

    try:
        api_key = resolve_api_key()
    except MissingApiKeyError as e:
        ok = False
        console.print(f"[red]FAIL[/red]  API key: {e}")
    else:
        error = _check_api_key(api_key)
        if error is None:
            console.print("[green]OK[/green]    OpenRouter API key works.")
        else:
            ok = False
            console.print(f"[red]FAIL[/red]  API key: {error}")

    if ok:
        console.print("\nYou are ready. Try `uv run interactive` or `uv run evaluate --limit 5`.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
