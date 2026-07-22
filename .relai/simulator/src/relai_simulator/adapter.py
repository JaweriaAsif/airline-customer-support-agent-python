from __future__ import annotations

from agents import Runner

from airline_support.agent import create_airline_agent
from relai_simulator.adapter_contract import AgentAdapter
from relai_simulator.adapter_contract import AgentTurnResult


class ProjectAgentAdapter:
    def __init__(self) -> None:
        self.agent = create_airline_agent()
        self.agent_or_tools = self.agent
        self._conversation: list[dict[str, str]] = []

    async def run_turn(self, user_input: object) -> AgentTurnResult:
        if not isinstance(user_input, str):
            raise TypeError(
                "The airline support simulator expects FixedTurn.content to be a string."
            )

        self._conversation.append({"role": "user", "content": user_input})
        result = await Runner.run(self.agent, input=list(self._conversation))
        assistant_message = _stringify_output(getattr(result, "final_output", None))
        if assistant_message is not None:
            self._conversation.append({"role": "assistant", "content": assistant_message})
        return AgentTurnResult(assistant_message=assistant_message)


def build_agent_adapter() -> AgentAdapter:
    return ProjectAgentAdapter()


def _stringify_output(value: object) -> str | None:
    if value is None:
        return None
    return str(value)
