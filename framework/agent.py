"""Run an OpenRouter agent and report its model turns and tool calls as events."""

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from openrouter.components import (
    ChatAssistantMessage,
    ChatChoice,
    ChatContentText,
    ChatFunctionToolTypedDict,
    ChatMessages,
    ChatSystemMessage,
    ChatToolCall,
    ChatToolMessage,
    ChatUserMessage,
    ReasoningDetailText,
)

from framework.llm import OpenRouterClient, OpenRouterConfig, TokenUsage

# Prefix that indicates the agent should stop (answer was submitted)
# This avoids global state - the tool result signals completion
ANSWER_SUBMITTED_PREFIX = "ANSWER_SUBMITTED:"

type ToolFunction = Callable[..., str]


class EventType(Enum):
    """Types of events emitted during agent execution."""

    # Generation events
    GENERATION_START = auto()
    THINKING_START = auto()
    THINKING_CHUNK = auto()
    THINKING_END = auto()
    RESPONSE_CHUNK = auto()
    GENERATION_END = auto()

    # Tool events
    TOOL_CALL_START = auto()
    TOOL_CALL_PARSED = auto()
    TOOL_EXECUTION_START = auto()
    TOOL_EXECUTION_END = auto()

    # Agent loop events
    ITERATION_START = auto()
    ITERATION_END = auto()
    AGENT_COMPLETE = auto()
    AGENT_ERROR = auto()


@dataclass
class AgentEvent:
    """An event emitted during agent execution."""

    type: EventType
    data: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        """Format event for display."""
        return f"[{self.type.name}] {self.data}"


@dataclass
class Tool:
    """Represents a tool that can be called by the agent.

    Tool functions must return a string that will be shown to the LLM.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    function: ToolFunction


@dataclass
class ToolCall:
    """Represents a (parsed) tool call request from the agent."""

    id: str  # Required for OpenAI-compatible API
    name: str
    arguments: dict[str, Any]
    error: str | None = None


@dataclass
class ContextCompressionSettings:
    """Settings for context compression to reduce token usage."""

    enabled: bool = False
    keep_recent: int = 3  # Number of recent tool results to keep in full
    max_chars: int = 150  # Max chars for truncated older results


@dataclass
class Conversation:
    """Represents a conversation between the agent and the user."""

    messages: list[ChatMessages] = field(default_factory=list)

    def to_api_format(
        self, compression: ContextCompressionSettings | None = None
    ) -> list[ChatMessages]:
        """Return the conversation with optional compression of earlier tool results."""
        if not compression or not compression.enabled:
            return self.messages.copy()
        return _compress_messages(self.messages, compression.keep_recent, compression.max_chars)


def _truncate_tool_result(content: str, max_chars: int) -> str:
    """Truncate a tool result to max_chars with a summary prefix."""
    if len(content) <= max_chars:
        return content

    # Extract first line as summary (often contains row/column counts)
    first_line = content.split("\n")[0]
    if len(first_line) <= max_chars - 20:
        return f"[Truncated] {first_line}"

    return f"[Truncated] {content[:max_chars - 15]}..."


def _compress_messages(
    messages: list[ChatMessages],
    keep_recent: int,
    max_chars: int,
) -> list[ChatMessages]:
    """Truncate older text results and replace duplicate results from identical tool calls."""
    tool_indices = [i for i, msg in enumerate(messages) if isinstance(msg, ChatToolMessage)]
    recent = set(tool_indices[-keep_recent:])
    result: list[ChatMessages] = []
    calls: dict[str, tuple[str, str]] = {}
    seen_results: dict[tuple[str, str], str] = {}

    for i, msg in enumerate(messages):
        if isinstance(msg, ChatAssistantMessage):
            # Match each tool result to the function and arguments that produced it.
            for call in msg.tool_calls or []:
                calls[call.id] = (call.function.name, call.function.arguments)

        if isinstance(msg, ChatToolMessage) and isinstance(msg.content, str) and msg.content:
            key = calls.get(msg.tool_call_id)
            content = msg.content
            if key is not None and seen_results.get(key) == content:
                content = "[Duplicate call - see earlier result]"
            elif i not in recent:
                content = _truncate_tool_result(content, max_chars)
            if key is not None:
                seen_results[key] = msg.content
            # Keep the full result in the original conversation.
            msg = msg.model_copy(update={"content": content})
        result.append(msg)

    return result


class Agent:
    """Run a single model with an extensible set of tools through OpenRouter."""

    def __init__(self, config: OpenRouterConfig, tools: dict[str, Tool]) -> None:
        """Start a conversation with the configured model and tools."""
        self.config = config
        self.tools: dict[str, Tool] = tools  # mapping from tool name to tool object
        self.client: OpenRouterClient = OpenRouterClient(config)
        self.conversation: Conversation = Conversation()
        self._compression = ContextCompressionSettings(
            enabled=config.compress_context,
            keep_recent=config.compress_keep_recent,
            max_chars=config.compress_max_chars,
        )
        self.reset_conversation()

    def _get_tool_definitions(self) -> list[ChatFunctionToolTypedDict]:
        """Get tool definitions in OpenAI-compatible format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self.tools.values()
        ]

    def _execute_tool(self, tool_call: ToolCall) -> str:
        """Execute a tool call and return the result as a string.

        Guaranteed to return a string, swallowing exceptions.
        """
        if tool_call.error:
            return f"Error parsing arguments for tool '{tool_call.name}': {tool_call.error}"

        if tool_call.name not in self.tools:
            return f"Error: Unknown tool '{tool_call.name}'"
        tool = self.tools[tool_call.name]
        try:
            return tool.function(**tool_call.arguments)
        except Exception as e:
            return f"Error executing {tool_call.name}: {e}"

    def _response_events(
        self, choice: ChatChoice, content: str, usage: TokenUsage
    ) -> Iterator[AgentEvent]:
        """Emit a completed turn using the event format shared by the REPL and saved traces."""
        message = choice.message
        thinking = "".join(
            part.text
            for part in message.reasoning_details or []
            if isinstance(part, ReasoningDetailText) and isinstance(part.text, str)
        )
        if not thinking and isinstance(message.reasoning, str):
            thinking = message.reasoning
        if thinking:
            yield AgentEvent(type=EventType.THINKING_START)
            yield AgentEvent(type=EventType.THINKING_CHUNK, data={"chunk": thinking})
            yield AgentEvent(type=EventType.THINKING_END)
        if content:
            yield AgentEvent(type=EventType.RESPONSE_CHUNK, data={"chunk": content})

        yield AgentEvent(
            type=EventType.GENERATION_END,
            data={
                "full_response": content,
                "tool_calls": [call.model_dump() for call in message.tool_calls or []],
                "finish_reason": choice.finish_reason,
                "usage": usage,
            },
        )

    def _get_system_message(self) -> str:
        """Get the system message for the agent."""
        return (
            "You are an autonomous SQL agent. You must complete tasks independently "
            "without asking the user for clarification or additional information. "
            "Use the available tools to gather any information you need. "
            "If you're uncertain, make your best assumptions and proceed.\n\n"
            "CRITICAL: You MUST call the 'submit_answer' tool to complete EVERY task. "
            "NEVER stop without calling submit_answer. Even if you've computed the answer, "
            "you MUST submit it via submit_answer with a valid SQL query.\n\n"
            "Do not provide answers as plain text - always use the submit_answer tool "
            "with a valid SQL query that generates a dataframe with the intended answer."
        )

    def run(self, prompt: str) -> Iterator[AgentEvent]:
        """Run model turns and tools for the prompt, yielding events as each step completes."""
        # Add the new user message to the ongoing conversation
        self.conversation.messages.append(ChatUserMessage(role="user", content=prompt))

        # Track cumulative token usage across all iterations
        total_usage = TokenUsage()

        for iteration in range(self.config.max_iterations):
            yield AgentEvent(type=EventType.ITERATION_START, data={"iteration": iteration + 1})

            yield AgentEvent(type=EventType.GENERATION_START)
            choice, usage = self.client.chat_completion(
                self.conversation.to_api_format(self._compression),
                self._get_tool_definitions() or None,
            )
            total_usage += usage
            message = choice.message
            full_response = _response_text(message)
            yield from self._response_events(choice, full_response, usage)

            # Preserve provider-specific reasoning and tool call IDs across turns.
            self.conversation.messages.append(message)
            tool_calls = _parse_tool_calls_from_api(message.tool_calls or [])
            if not tool_calls:
                # Check if this is an empty response (model just stopped)
                is_empty_response = not full_response or not full_response.strip()

                # Check if response looks like a malformed tool call (JSON with "query" key)
                # This happens when the model outputs tool call arguments as plain text
                looks_like_failed_tool_call = (full_response and "{" in full_response)

                if is_empty_response or looks_like_failed_tool_call:
                    # Model returned empty response or malformed tool call
                    # Inject a continuation prompt to remind it to properly call submit_answer
                    if looks_like_failed_tool_call:
                        print("\n[DEBUG] Response looks like failed tool call "
                              "- injecting continuation prompt")
                    else:
                        print("\n[DEBUG] Empty response detected "
                              "- injecting continuation prompt")

                    self.conversation.messages.append(
                        ChatUserMessage(
                            role="user",
                            content=(
                                "You must use the submit_answer TOOL to submit your "
                                "answer - do not output JSON directly. "
                                "Call the submit_answer tool now with your SQL query."
                            ),
                        )
                    )
                    # Continue to next iteration instead of returning
                    continue

                # Non-empty response without tool calls - agent is done
                yield AgentEvent(
                    type=EventType.AGENT_COMPLETE,
                    data={"response": full_response, "usage": total_usage},
                )
                return

            yield AgentEvent(type=EventType.TOOL_CALL_START, data={"count": len(tool_calls)})

            for tool_call in tool_calls:
                yield AgentEvent(
                    type=EventType.TOOL_CALL_PARSED,
                    data={"name": tool_call.name, "arguments": tool_call.arguments},
                )
                yield AgentEvent(
                    type=EventType.TOOL_EXECUTION_START,
                    data={"name": tool_call.name},
                )
                tool_result = self._execute_tool(tool_call)
                yield AgentEvent(
                    type=EventType.TOOL_EXECUTION_END,
                    data={"name": tool_call.name, "result": tool_result},
                )

                # Add tool result message with tool_call_id
                self.conversation.messages.append(
                    ChatToolMessage(
                        role="tool",
                        content=tool_result,
                        tool_call_id=tool_call.id,
                    )
                )

                # Check if this tool signals agent completion (e.g., answer submitted)
                if tool_result.startswith(ANSWER_SUBMITTED_PREFIX):
                    yield AgentEvent(
                        type=EventType.AGENT_COMPLETE,
                        data={
                            "reason": "answer_submitted",
                            "tool": tool_call.name,
                            "usage": total_usage,
                        },
                    )
                    return

            yield AgentEvent(type=EventType.ITERATION_END, data={"iteration": iteration + 1})

        yield AgentEvent(
            type=EventType.AGENT_ERROR,
            data={"error": "Max iterations reached", "usage": total_usage},
        )

    def reset_conversation(self) -> None:
        """Reset the conversation to the initial state (with system message)."""
        self.conversation = Conversation()
        self.conversation.messages.append(
            ChatSystemMessage(role="system", content=self._get_system_message())
        )


def _response_text(message: ChatAssistantMessage) -> str:
    """Extract text from a plain or multipart assistant response."""
    if isinstance(message.content, str):
        return message.content
    if isinstance(message.content, list):
        return "".join(part.text for part in message.content if isinstance(part, ChatContentText))
    return ""


def _parse_tool_calls_from_api(tool_calls_data: list[ChatToolCall]) -> list[ToolCall]:
    """Decode function arguments and report invalid JSON to the model as a tool error."""
    tool_calls: list[ToolCall] = []

    for tc in tool_calls_data:
        try:
            arguments = json.loads(tc.function.arguments)
            error = None
        except json.JSONDecodeError as e:
            # Don't print to stdout, return error in ToolCall
            arguments = {}
            error = f"Invalid JSON arguments: {e}"

        tool_calls.append(
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=arguments,
                error=error,
            )
        )

    return tool_calls
