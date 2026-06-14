from dataclasses import dataclass
from typing import Iterable

from .debate import DebateMessage, DebateProblemTrace


RUNTIME_FEATURE_COLUMNS = [
    "round_index",
    "cumulative_token_estimate",
    "unique_numeric_answers",
    "consensus_ratio",
    "answer_changed",
    "same_answer_repeat_count",
    "verifier_disagreement",
    "valid_numeric_answer_present",
    "reasoning_length",
    "reasoning_length_delta",
]


@dataclass(frozen=True)
class RoundFeatureRecord:
    """Feature row for one partial trajectory ending at a debate round."""

    problem_id: str
    round_index: int
    features: dict[str, float]
    current_answer: str | None
    gold_answer: str | None
    final_answer: str | None
    current_correct: bool
    final_correct: bool
    low_value_continue: bool

    def model_features(self) -> list[float]:
        return [self.features[column] for column in RUNTIME_FEATURE_COLUMNS]


def extract_round_features(trace: DebateProblemTrace) -> list[RoundFeatureRecord]:
    messages = sorted(trace.messages, key=lambda message: (message.round_index, message.agent_role))
    if not messages:
        return []

    max_round = max(message.round_index for message in messages)
    gold_answer = trace.normalized_gold_answer
    final_answer = _consensus_answer(_solver_answers(_messages_through_round(messages, max_round)))
    final_correct = final_answer is not None and final_answer == gold_answer

    rows = []
    previous_answer = None
    previous_reasoning_length = 0
    same_answer_repeat_count = 0

    for round_index in range(1, max_round + 1):
        partial_messages = _messages_through_round(messages, round_index)
        current_round_messages = [m for m in messages if m.round_index == round_index]
        solver_answers = _solver_answers(partial_messages)
        current_answer = _consensus_answer(solver_answers)
        consensus_ratio = _consensus_ratio(solver_answers)

        answer_changed = previous_answer is not None and current_answer != previous_answer
        if current_answer is not None and current_answer == previous_answer:
            same_answer_repeat_count += 1
        elif current_answer is not None:
            same_answer_repeat_count = 0

        reasoning_length = sum(message.reasoning_length for message in partial_messages)
        reasoning_length_delta = reasoning_length - previous_reasoning_length
        verifier_disagreement = _verifier_disagrees(current_round_messages, current_answer)
        current_correct = current_answer is not None and current_answer == gold_answer

        # Continuation is useful only if the current partial answer is wrong or absent
        # and later fixed-round execution eventually reaches the correct answer.
        future_improves_quality = (not current_correct) and final_correct

        rows.append(
            RoundFeatureRecord(
                problem_id=trace.problem_id,
                round_index=round_index,
                features={
                    "round_index": float(round_index),
                    "cumulative_token_estimate": float(
                        sum(message.estimated_tokens for message in partial_messages)
                    ),
                    "unique_numeric_answers": float(len(set(solver_answers))),
                    "consensus_ratio": consensus_ratio,
                    "answer_changed": float(answer_changed),
                    "same_answer_repeat_count": float(same_answer_repeat_count),
                    "verifier_disagreement": float(verifier_disagreement),
                    "valid_numeric_answer_present": float(current_answer is not None),
                    "reasoning_length": float(reasoning_length),
                    "reasoning_length_delta": float(reasoning_length_delta),
                },
                current_answer=current_answer,
                gold_answer=gold_answer,
                final_answer=final_answer,
                current_correct=current_correct,
                final_correct=final_correct,
                low_value_continue=not future_improves_quality,
            )
        )

        previous_answer = current_answer
        previous_reasoning_length = reasoning_length

    return rows


def _messages_through_round(messages: list[DebateMessage], round_index: int) -> list[DebateMessage]:
    return [message for message in messages if message.round_index <= round_index]


def _solver_answers(messages: Iterable[DebateMessage]) -> list[str]:
    return [
        answer
        for message in messages
        if message.agent_role.startswith("solver") and (answer := message.answer) is not None
    ]


def _consensus_answer(answers: list[str]) -> str | None:
    if not answers:
        return None
    counts = {answer: answers.count(answer) for answer in set(answers)}
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _consensus_ratio(answers: list[str]) -> float:
    if not answers:
        return 0.0
    counts = [answers.count(answer) for answer in set(answers)]
    return max(counts) / len(answers)


def _verifier_disagrees(messages: list[DebateMessage], current_answer: str | None) -> bool:
    disagreement_terms = ("disagree", "incorrect", "wrong", "not valid", "mistake")
    for message in messages:
        if message.agent_role != "verifier":
            continue
        text = message.content.lower()
        verifier_answer = message.answer
        if any(term in text for term in disagreement_terms):
            return True
        if current_answer is not None and verifier_answer is not None and verifier_answer != current_answer:
            return True
    return False
