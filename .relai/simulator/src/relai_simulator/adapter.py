from __future__ import annotations

from agents import Runner
from openai.types.responses import ResponseTextDeltaEvent

from airline_support.agent import _messages_to_agent_input, create_airline_agent
from airline_support.sessions import ChatMessage, utc_now

from relai_simulator.adapter_contract import AgentAdapter
from relai_simulator.adapter_contract import AgentTurnResult


class ProjectAgentAdapter:
    def __init__(self) -> None:
        self._agent = create_airline_agent()
        self._messages: list[ChatMessage] = []
        self.agent_or_tools: object | None = self._agent

    async def run_turn(self, user_input: object) -> AgentTurnResult:
        if not isinstance(user_input, str):
            raise TypeError(
                "airline support simulator expects each turn to be a plain string user message"
            )

        self._messages.append(
            ChatMessage(role="user", content=user_input, created_at=utc_now())
        )
        assistant_message = await _run_agent_turn(self._agent, self._messages)

        self._messages.append(
            ChatMessage(
                role="assistant",
                content=assistant_message,
                created_at=utc_now(),
            )
        )
        return AgentTurnResult(assistant_message=assistant_message)


def build_agent_adapter() -> AgentAdapter:
    return ProjectAgentAdapter()


async def _run_agent_turn(agent: object, messages: list[ChatMessage]) -> str:
    agent_input = _messages_to_agent_input(messages)

    run_async = getattr(Runner, "run", None)
    if callable(run_async):
        result = await run_async(agent, input=agent_input)
        return _stringify_output(getattr(result, "final_output", None))

    streamed_result = Runner.run_streamed(agent, input=agent_input)
    chunks: list[str] = []
    async for event in streamed_result.stream_events():
        if event.type != "raw_response_event":
            continue
        if not isinstance(event.data, ResponseTextDeltaEvent):
            continue
        if event.data.delta:
            chunks.append(event.data.delta)

    if chunks:
        return "".join(chunks)

    return _stringify_output(getattr(streamed_result, "final_output", None))


def _stringify_output(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)
