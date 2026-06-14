import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from controller import ControlAction, FailureGatedPolicy, FailureSignals  # noqa: E402


class FailureGatedPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = FailureGatedPolicy()

    def test_clean_trace_continues(self) -> None:
        decision = self.policy.decide(FailureSignals(step_index=1, total_tokens=1000))
        self.assertEqual(decision.action, ControlAction.CONTINUE)

    def test_loop_warning_redirects(self) -> None:
        decision = self.policy.decide(FailureSignals(step_index=3, total_tokens=5000, loop_warnings=1))
        self.assertEqual(decision.action, ControlAction.REDIRECT)
        self.assertEqual(decision.reason, "loop_warning")

    def test_warning_with_high_budget_pressure_stops(self) -> None:
        decision = self.policy.decide(
            FailureSignals(step_index=6, total_tokens=23_000, loop_warnings=1)
        )
        self.assertEqual(decision.action, ControlAction.STOP)

    def test_high_cost_without_warning_downgrades(self) -> None:
        decision = self.policy.decide(FailureSignals(step_index=5, total_tokens=17_000))
        self.assertEqual(decision.action, ControlAction.DOWNGRADE)

    def test_persistent_failure_after_redirects_stops(self) -> None:
        decision = self.policy.decide(
            FailureSignals(
                step_index=7,
                total_tokens=17_000,
                evidence_gaps=1,
                redirects_used=2,
            )
        )
        self.assertEqual(decision.action, ControlAction.STOP)


if __name__ == "__main__":
    unittest.main()
