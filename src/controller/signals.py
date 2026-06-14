from dataclasses import dataclass


@dataclass(frozen=True)
class FailureSignals:
    """Runtime state summarized into policy-facing failure signals."""

    step_index: int = 0
    max_steps: int = 8
    total_tokens: int = 0
    token_budget: int = 25_000
    post_warning_tokens: int = 0
    loop_warnings: int = 0
    evidence_gaps: int = 0
    tool_errors: int = 0
    consecutive_tool_errors: int = 0
    redirects_used: int = 0
    downgrades_used: int = 0
    support_score: float | None = None
    final_answer_present: bool = False

    @property
    def budget_fraction(self) -> float:
        if self.token_budget <= 0:
            return 0.0
        return min(1.0, self.total_tokens / self.token_budget)

    @property
    def warning_count(self) -> int:
        return self.loop_warnings + self.evidence_gaps + self.tool_errors

    @property
    def has_warning(self) -> bool:
        return self.warning_count > 0

    @property
    def at_step_limit(self) -> bool:
        return self.max_steps > 0 and self.step_index >= self.max_steps

    @property
    def at_token_limit(self) -> bool:
        return self.token_budget > 0 and self.total_tokens >= self.token_budget
