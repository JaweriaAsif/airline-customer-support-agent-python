from __future__ import annotations

from typing import Any

from agents import Runner

from airline_support.agent import create_airline_agent
from relai_simulator.adapter_contract import AgentAdapter, AgentTurnResult


class ProjectAgentAdapter:
    def __init__(self) -> None:
        self.agent = create_airline_agent()
        self.agent_or_tools = self.agent

    async def run_turn(self, user_input: Any) -> AgentTurnResult:
        if not isinstance(user_input, str):
            raise TypeError(
                "Airline support simulator turns must be plain user-message strings."
            )

        result = await Runner.run(self.agent, input=user_input)
        return AgentTurnResult(assistant_message=_coerce_assistant_message(result))


def _coerce_assistant_message(result: object) -> str | None:
    final_output = getattr(result, "final_output", None)
    if final_output is None:
        return None
    if isinstance(final_output, str):
        return final_output
    text = getattr(final_output, "text", None)
    if isinstance(text, str):
        return text
    return str(final_output)


def build_agent_adapter() -> AgentAdapter:
    return ProjectAgentAdapter()
