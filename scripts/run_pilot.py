#!/usr/bin/env python3
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from controller import FailureGatedPolicy, FailureSignals  # noqa: E402


def main() -> int:
    policy = FailureGatedPolicy()
    examples = {
        "clean_start": FailureSignals(step_index=1, total_tokens=1200),
        "loop_warning": FailureSignals(step_index=3, total_tokens=6200, loop_warnings=1),
        "cost_pressure": FailureSignals(step_index=5, total_tokens=18_000),
        "persistent_failure": FailureSignals(
            step_index=7,
            total_tokens=19_000,
            loop_warnings=2,
            redirects_used=2,
        ),
    }

    decisions = {}
    for name, signals in examples.items():
        decision = policy.decide(signals)
        decisions[name] = {
            "action": decision.action.value,
            "reason": decision.reason,
            "metadata": decision.metadata,
        }
    print(json.dumps(decisions, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
