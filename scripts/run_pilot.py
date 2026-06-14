#!/usr/bin/env python3
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluation import replay_problem, summarize_replay  # noqa: E402
from observability import DebateMessage, DebateProblemTrace, extract_round_features  # noqa: E402


def main() -> int:
    traces = _synthetic_gsm8k_traces()
    records_by_problem = {
        trace.problem_id: extract_round_features(trace)
        for trace in traces
    }

    decisions = []
    feature_preview = []
    for problem_id, records in records_by_problem.items():
        stop_scores = {
            record.round_index: _lightweight_stop_score(record.features)
            for record in records
        }
        decisions.append(replay_problem(records, stop_scores, threshold=0.80))
        feature_preview.extend(records)

    output = {
        "pipeline": "gsm8k_trace_features_offline_replay",
        "feature_rows": len(feature_preview),
        "runtime_features": list(feature_preview[0].features.keys()) if feature_preview else [],
        "replay_summary": summarize_replay(decisions),
        "decisions": [decision.__dict__ for decision in decisions],
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


def _lightweight_stop_score(features: dict[str, float]) -> float:
    """Smoke-test scoring proxy; real experiments train RandomForestStopModel."""

    score = 0.15
    score += 0.45 * features["consensus_ratio"]
    score += 0.20 * features["valid_numeric_answer_present"]
    score += 0.10 * min(2.0, features["same_answer_repeat_count"])
    score -= 0.35 * features["verifier_disagreement"]
    return max(0.0, min(1.0, score))


def _synthetic_gsm8k_traces() -> list[DebateProblemTrace]:
    traces = [
        DebateProblemTrace(
            problem_id="toy_correct_stable",
            question="Mia has 2 apples and buys 2 more. How many apples?",
            gold_answer="4",
            messages=(
                DebateMessage("toy_correct_stable", 1, "solver_a", "2 + 2 = 4. #### 4"),
                DebateMessage("toy_correct_stable", 1, "solver_b", "The total is 4. #### 4"),
                DebateMessage("toy_correct_stable", 1, "verifier", "I agree with 4."),
                DebateMessage("toy_correct_stable", 2, "solver_a", "No change. #### 4"),
                DebateMessage("toy_correct_stable", 2, "solver_b", "Still 4. #### 4"),
                DebateMessage("toy_correct_stable", 2, "verifier", "The answer remains 4."),
            ),
        ),
        DebateProblemTrace(
            problem_id="toy_failed_stable",
            question="A box has 10 pens. Three are removed. How many remain?",
            gold_answer="7",
            messages=(
                DebateMessage("toy_failed_stable", 1, "solver_a", "10 + 3 = 13. #### 13"),
                DebateMessage("toy_failed_stable", 1, "solver_b", "I get 13. #### 13"),
                DebateMessage("toy_failed_stable", 1, "verifier", "I agree with 13."),
                DebateMessage("toy_failed_stable", 2, "solver_a", "Still 13. #### 13"),
                DebateMessage("toy_failed_stable", 2, "solver_b", "No revision. #### 13"),
                DebateMessage("toy_failed_stable", 2, "verifier", "The answer remains 13."),
            ),
        ),
        DebateProblemTrace(
            problem_id="toy_late_fix",
            question="Tom has 5 books and gives away 2. How many remain?",
            gold_answer="3",
            messages=(
                DebateMessage("toy_late_fix", 1, "solver_a", "5 + 2 = 7. #### 7"),
                DebateMessage("toy_late_fix", 1, "solver_b", "I think it is 7. #### 7"),
                DebateMessage("toy_late_fix", 1, "verifier", "Disagree: giving away means subtract."),
                DebateMessage("toy_late_fix", 2, "solver_a", "Revision: 5 - 2 = 3. #### 3"),
                DebateMessage("toy_late_fix", 2, "solver_b", "Corrected answer is 3. #### 3"),
                DebateMessage("toy_late_fix", 2, "verifier", "I agree with 3."),
            ),
        ),
    ]
    return traces


if __name__ == "__main__":
    raise SystemExit(main())
