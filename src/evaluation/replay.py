from dataclasses import dataclass
from statistics import mean

from observability.features import RoundFeatureRecord


@dataclass(frozen=True)
class ReplayDecision:
    problem_id: str
    stopped_round: int
    final_round: int
    stopped_early: bool
    replay_correct: bool
    final_correct: bool
    tokens_saved: float
    rounds_saved: int
    false_stop: bool
    failed_run_early_stop: bool


def replay_problem(
    records: list[RoundFeatureRecord],
    stop_scores: dict[int, float],
    *,
    threshold: float = 0.80,
    min_round: int = 1,
) -> ReplayDecision:
    if not records:
        raise ValueError("records must contain at least one round")

    ordered = sorted(records, key=lambda record: record.round_index)
    final_record = ordered[-1]
    selected = final_record

    for record in ordered:
        if record.round_index < min_round:
            continue
        if stop_scores.get(record.round_index, 0.0) >= threshold:
            selected = record
            break

    final_tokens = final_record.features["cumulative_token_estimate"]
    selected_tokens = selected.features["cumulative_token_estimate"]
    stopped_early = selected.round_index < final_record.round_index

    return ReplayDecision(
        problem_id=selected.problem_id,
        stopped_round=selected.round_index,
        final_round=final_record.round_index,
        stopped_early=stopped_early,
        replay_correct=selected.current_correct,
        final_correct=final_record.final_correct,
        tokens_saved=max(0.0, final_tokens - selected_tokens),
        rounds_saved=max(0, final_record.round_index - selected.round_index),
        false_stop=stopped_early and final_record.final_correct and not selected.current_correct,
        failed_run_early_stop=stopped_early and not final_record.final_correct,
    )


def summarize_replay(decisions: list[ReplayDecision]) -> dict[str, float]:
    if not decisions:
        return {}

    total_tokens_saved = sum(decision.tokens_saved for decision in decisions)
    total_rounds_saved = sum(decision.rounds_saved for decision in decisions)
    failed_runs = [decision for decision in decisions if not decision.final_correct]
    final_accuracy = mean(float(decision.final_correct) for decision in decisions)
    replay_accuracy = mean(float(decision.replay_correct) for decision in decisions)

    return {
        "problems": float(len(decisions)),
        "early_stop_rate": mean(float(decision.stopped_early) for decision in decisions),
        "rounds_saved": float(total_rounds_saved),
        "tokens_saved": float(total_tokens_saved),
        "final_fixed_round_accuracy": final_accuracy,
        "replay_accuracy": replay_accuracy,
        "accuracy_retained": 1.0 if final_accuracy == 0 else replay_accuracy / final_accuracy,
        "failed_run_early_stop_rate": 0.0
        if not failed_runs
        else mean(float(decision.failed_run_early_stop) for decision in failed_runs),
        "false_stop_rate": mean(float(decision.false_stop) for decision in decisions),
    }
