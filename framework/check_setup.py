#!/usr/bin/env python3
"""Check that this machine is ready to run the agent.

Run `uv run check-setup`. It confirms that the database opens and that your
OpenRouter API key works, and tells you how to fix whatever is missing.
"""

import sys

import httpx
from rich.console import Console

from framework.database import DatabaseNotReadyError, check_database
from framework.llm import (
    MissingApiKeyError,
    OpenRouterClient,
    OpenRouterConfig,
    resolve_api_key,
)


def _check_api_key(api_key: str) -> str | None:
    """Send one small request to OpenRouter. Returns an error message, or None if it worked."""
    client = OpenRouterClient(OpenRouterConfig(api_key=api_key, max_tokens=64))
    finish_reason: str | None = None
    try:
        for chunk in client.chat_completion_stream(
            [{"role": "user", "content": "Reply with OK."}]
        ):
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        if status in (401, 403):
            return f"OpenRouter rejected the key (HTTP {status}). Check that you copied all of it."
        return f"OpenRouter returned HTTP {status}."
    except httpx.HTTPError as e:
        return f"Could not reach OpenRouter ({e})."
    finally:
        client.close()
    # OpenRouter can report a provider error inside an HTTP 200 stream. The client
    # skips those packets, so a stream that never finishes normally is a failure.
    if finish_reason is None:
        return "OpenRouter accepted the request but returned no completion. Try again."
    if finish_reason == "error":
        return "OpenRouter's provider returned an error during the completion. Try again."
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
