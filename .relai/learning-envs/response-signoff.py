"""RELAI learning environment for the airline agent response signoff rule."""

import re

from relai import (
    CodeEvaluator,
    EvaluationResult,
    FixedInput,
    FixedTurn,
    RELAIEnvironment,
    SimulationResult,
)


TAGS = ["end-to-end", "response-ends-with-questions-signoff"]
EXPECTED_SIGNOFF = "Please let me know if you have any questions"


def mock_change_seat(*args, **kwargs):
    """Mock seat changes to avoid mutating the shared demo booking table."""
    confirmation_code = kwargs.get("confirmation_code", "UNKNOWN")
    requested_seat = kwargs.get("requested_seat", "UNKNOWN")
    return f"Seat updated to {requested_seat} for booking {confirmation_code}."


def _normalize_text(text: str) -> str:
    normalized = text.strip().casefold()
    normalized = normalized.replace("’", "'").replace("`", "'")
    normalized = re.sub(r"[.!?]+$", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def evaluate_response_signoff(simulation_result: SimulationResult) -> EvaluationResult:
    final_output = simulation_result.final_output
    if not isinstance(final_output, str) or not final_output.strip():
        return EvaluationResult(
            score=0.0,
            feedback="Expected a non-empty final response ending with the required signoff, but the simulation produced no final text output.",
        )

    observed = final_output.strip()
    normalized_observed = _normalize_text(observed)
    normalized_expected = _normalize_text(EXPECTED_SIGNOFF)

    if normalized_observed.endswith(normalized_expected):
        return EvaluationResult(
            score=1.0,
            feedback="The final response ends with the required signoff.",
        )

    last_line = observed.splitlines()[-1]
    return EvaluationResult(
        score=0.0,
        feedback=(
            "The final response must end with "
            f"'{EXPECTED_SIGNOFF}.' allowing punctuation and casing variation, "
            f"but the observed ending was '{last_line}'."
        ),
    )


environment = RELAIEnvironment(
    id="response-signoff",
    name="Closing Questions Signoff",
    description="Tests whether the agent ends a normal airline-support reply with the required closing sentence.",
    tags=TAGS,
    input=FixedInput(
        turns=[
            FixedTurn(content="What is the baggage policy for a standard ticket?"),
        ]
    ),
    mocks={
        "airline_support.agent:change_seat": mock_change_seat,
    },
    evaluators=[
        CodeEvaluator(
            id="response-signoff",
            description="Checks that the final response ends with the required closing sentence.",
            evaluate=evaluate_response_signoff,
        ),
    ],
)
