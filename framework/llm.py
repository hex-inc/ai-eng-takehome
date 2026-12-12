"""Configuration and non-streaming chat completions for the OpenRouter agent."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from openrouter import OpenRouter
from openrouter.components import (
    ChatChoice,
    ChatFunctionToolTypedDict,
    ChatMessages,
    ChatRequestReasoningTypedDict,
    ProviderPreferencesTypedDict,
)
from openrouter.types import UNSET
from openrouter.utils import BackoffStrategy, RetryConfig

API_KEY_ENV_VAR = "OPENROUTER_API_KEY"
ENV_FILE = Path(__file__).parent.parent / ".env"


class MissingApiKeyError(Exception):
    """Raised when no OpenRouter API key can be found."""


def _read_env_file(path: Path) -> dict[str, str]:
    """Read KEY=VALUE pairs from a .env file. Returns {} if the file is missing."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def resolve_api_key(cli_value: str | None = None, env_file: Path = ENV_FILE) -> str:
    """Find the OpenRouter API key.

    Checks, in order: the --api-key flag, the OPENROUTER_API_KEY environment
    variable, and OPENROUTER_API_KEY in the .env file at the repository root.

    Raises:
        MissingApiKeyError: If none of those places has a key.
    """
    key = (
        cli_value
        or os.environ.get(API_KEY_ENV_VAR)
        or _read_env_file(env_file).get(API_KEY_ENV_VAR)
    )
    if not key:
        raise MissingApiKeyError(
            f"No OpenRouter API key found. Add a line `{API_KEY_ENV_VAR}=your-key` to "
            f"{env_file}, or export {API_KEY_ENV_VAR}, or pass --api-key."
        )
    return key


@dataclass
class OpenRouterConfig:
    """Model, routing and context settings shared by the interactive agent and evals."""

    model: str = "openai/gpt-oss-120b:nitro"
    api_key: str = field(default="", repr=False)
    max_tokens: int = 100000
    temperature: float = 0.6
    max_iterations: int = 30
    provider: ProviderPreferencesTypedDict = field(default_factory=ProviderPreferencesTypedDict)
    reasoning: ChatRequestReasoningTypedDict | None = None
    # A non-streaming request can wait for the entire completion before receiving data.
    response_timeout: float = 120.0
    # Context compression settings (reduces token usage on long conversations)
    compress_context: bool = False  # Enable context compression
    compress_keep_recent: int = 3  # Number of recent tool results to keep in full
    compress_max_chars: int = 150  # Max chars for truncated older results


@dataclass
class TokenUsage:
    """Token usage statistics from an API call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Total tokens used (prompt + completion)."""
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Add two TokenUsage instances together."""
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


class CompletionError(Exception):
    """Raised when OpenRouter returns no completed choice or reports a provider error."""


class OpenRouterClient:
    """Send complete chat turns through one reusable OpenRouter SDK client."""

    def __init__(self, config: OpenRouterConfig) -> None:
        """Configure separate timeouts for connecting and waiting for a model response."""
        if not config.api_key:
            raise ValueError("OpenRouter API key is required")

        self.config = config
        self._http = httpx.Client(timeout=httpx.Timeout(config.response_timeout, connect=10.0))
        self._client = OpenRouter(
            api_key=config.api_key,
            client=self._http,
            http_referer="https://github.com/hex-inc/ai-eng-takehome",
            x_open_router_title="Hex Takehome Agent",
            retry_config=RetryConfig(
                strategy="backoff",
                backoff=BackoffStrategy(
                    initial_interval=1_000,
                    max_interval=8_000,
                    exponent=2,
                    max_elapsed_time=30_000,
                ),
                retry_connection_errors=True,
                status_codes_override=["429", "5XX"],
            ),
        )

    def chat_completion(
        self,
        messages: list[ChatMessages],
        tools: list[ChatFunctionToolTypedDict] | None = None,
    ) -> tuple[ChatChoice, TokenUsage]:
        """Return the first completed choice and its request's token counts."""
        result = self._client.chat.send(
            model=self.config.model,
            messages=messages,
            tools=tools,
            tool_choice="auto" if tools else None,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            provider=self.config.provider or UNSET,
            reasoning=self.config.reasoning,
            stream=False,
        )
        if not result.choices or result.choices[0].finish_reason is None:
            raise CompletionError("OpenRouter returned no completed choice. Try again.")
        choice = result.choices[0]
        if choice.finish_reason == "error":
            raise CompletionError("OpenRouter's provider returned a completion error. Try again.")

        usage = TokenUsage()
        if result.usage:
            usage = TokenUsage(result.usage.prompt_tokens, result.usage.completion_tokens)
        return choice, usage

    def close(self) -> None:
        """Close the HTTP connection pool supplied to the SDK."""
        self._http.close()
