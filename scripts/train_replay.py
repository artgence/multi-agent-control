#!/usr/bin/env python3
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from controller import RandomForestStopModel  # noqa: E402
from evaluation import replay_problem, summarize_replay  # noqa: E402
from observability import DebateMessage, DebateProblemTrace, extract_round_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RF stop model and run offline replay.")
    parser.add_argument("--traces", type=Path, required=True, help="JSONL debate traces.")
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--min-round", type=int, default=1)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    traces = load_traces(args.traces)
    train_traces, eval_traces = split_traces(traces, args.train_fraction)

    train_records = [
        record
        for trace in train_traces
        for record in extract_round_features(trace)
    ]
    eval_records_by_problem = {
        trace.problem_id: extract_round_features(trace)
        for trace in eval_traces
    }
    eval_records = [
        record
        for records in eval_records_by_problem.values()
        for record in records
    ]

    model = RandomForestStopModel().fit(train_records)
    predictions = model.predict_stop_scores(eval_records)
    scores_by_problem: dict[str, dict[int, float]] = defaultdict(dict)
    for prediction in predictions:
        scores_by_problem[prediction.problem_id][prediction.round_index] = prediction.stop_score

    decisions = [
        replay_problem(
            records,
            scores_by_problem[problem_id],
            threshold=args.threshold,
            min_round=args.min_round,
        )
        for problem_id, records in eval_records_by_problem.items()
    ]

    output = {
        "train_problems": len(train_traces),
        "eval_problems": len(eval_traces),
        "train_feature_rows": len(train_records),
        "eval_feature_rows": len(eval_records),
        "threshold": args.threshold,
        "summary": summarize_replay(decisions),
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


def load_traces(path: Path) -> list[DebateProblemTrace]:
    traces = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            messages = tuple(
                DebateMessage(
                    problem_id=payload["problem_id"],
                    round_index=int(message["round_index"]),
                    agent_role=message["agent_role"],
                    content=message["content"],
                    numeric_answer=message.get("numeric_answer"),
                    token_estimate=message.get("token_estimate"),
                )
                for message in payload["messages"]
            )
            if not messages:
                raise ValueError(f"trace on line {line_number} has no messages")
            traces.append(
                DebateProblemTrace(
                    problem_id=payload["problem_id"],
                    question=payload["question"],
                    gold_answer=payload["gold_answer"],
                    messages=messages,
                )
            )
    return traces


def split_traces(
    traces: list[DebateProblemTrace],
    train_fraction: float,
) -> tuple[list[DebateProblemTrace], list[DebateProblemTrace]]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("--train-fraction must be between 0 and 1")
    if len(traces) < 2:
        raise ValueError("at least two traces are required for train/eval split")

    ordered = sorted(traces, key=lambda trace: trace.problem_id)
    split_index = max(1, min(len(ordered) - 1, round(len(ordered) * train_fraction)))
    return ordered[:split_index], ordered[split_index:]


if __name__ == "__main__":
    raise SystemExit(main())
