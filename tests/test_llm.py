"""Check that complete OpenRouter replies survive a multi-turn tool call."""

from contextlib import closing
from unittest.mock import patch

from openrouter.chat import Chat
from openrouter.components import ChatResult, ChatToolMessage

from framework.agent import Agent, EventType, Tool
from framework.llm import OpenRouterConfig, TokenUsage


def test_tool_turn_preserves_reasoning_and_usage() -> None:
    """Send the original assistant message with the tool result and count both turns."""
    lookup = Tool(name="lookup", description="Look up a value", parameters={}, function=lambda: "7")
    agent = Agent(OpenRouterConfig(api_key="test", max_iterations=2), {"lookup": lookup})
    call = {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    first = _reply(
        "tool_calls",
        tool_calls=[call],
        reasoning_details=[
            {"type": "reasoning.text", "text": "Look up the value", "signature": "signed"}
        ],
    )
    final = _reply("stop", content="Seven")

    with closing(agent.client), patch.object(Chat, "send", side_effect=[first, final]) as send:
        events = list(agent.run("What is the value?"))

    assert send.call_args.kwargs["stream"] is False
    messages = send.call_args.kwargs["messages"]
    assert messages[-2:] == [
        first.choices[0].message,
        ChatToolMessage(role="tool", tool_call_id="a", content="7"),
    ]
    assert events[-1].type == EventType.AGENT_COMPLETE
    assert events[-1].data == {"response": "Seven", "usage": TokenUsage(6, 4)}


def _reply(reason: str, **message: object) -> ChatResult:
    """Build a complete SDK response with token counts."""
    return ChatResult.model_validate(
        {
            "id": "test",
            "created": 0,
            "model": "test",
            "object": "chat.completion",
            "system_fingerprint": None,
            "choices": [
                {"index": 0, "finish_reason": reason, "message": {"role": "assistant", **message}}
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
    )
