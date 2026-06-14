import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluation import replay_problem, summarize_replay  # noqa: E402
from observability import (  # noqa: E402
    DebateMessage,
    DebateProblemTrace,
    extract_numeric_answer,
    extract_round_features,
)


class TracePipelineTest(unittest.TestCase):
    def test_extract_numeric_answer_prefers_gsm8k_marker(self) -> None:
        self.assertEqual(extract_numeric_answer("scratch has 12 but final is #### 9"), "9")

    def test_round_features_capture_consensus_and_label(self) -> None:
        trace = DebateProblemTrace(
            problem_id="p1",
            question="1 + 1?",
            gold_answer="2",
            messages=(
                DebateMessage("p1", 1, "solver_a", "1 + 1 = 2. #### 2"),
                DebateMessage("p1", 1, "solver_b", "The answer is 2. #### 2"),
                DebateMessage("p1", 1, "verifier", "I agree with 2."),
                DebateMessage("p1", 2, "solver_a", "Still 2. #### 2"),
                DebateMessage("p1", 2, "solver_b", "Still 2. #### 2"),
            ),
        )

        records = extract_round_features(trace)

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].current_answer, "2")
        self.assertTrue(records[0].current_correct)
        self.assertTrue(records[0].low_value_continue)
        self.assertEqual(records[0].features["consensus_ratio"], 1.0)

    def test_replay_reports_false_stop(self) -> None:
        trace = DebateProblemTrace(
            problem_id="p2",
            question="5 - 2?",
            gold_answer="3",
            messages=(
                DebateMessage("p2", 1, "solver_a", "5 + 2 = 7. #### 7"),
                DebateMessage("p2", 1, "solver_b", "It is 7. #### 7"),
                DebateMessage("p2", 2, "solver_a", "Fix: 5 - 2 = 3. #### 3"),
                DebateMessage("p2", 2, "solver_b", "Correct is 3. #### 3"),
            ),
        )
        records = extract_round_features(trace)

        decision = replay_problem(records, {1: 0.95, 2: 0.10}, threshold=0.80)

        self.assertTrue(decision.false_stop)
        self.assertEqual(summarize_replay([decision])["false_stop_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
