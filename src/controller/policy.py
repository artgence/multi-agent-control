from dataclasses import dataclass, field
from typing import Any

from .actions import ControlAction
from .signals import FailureSignals


@dataclass(frozen=True)
class PolicyConfig:
    """Thresholds for the first deterministic failure-gated policy."""

    max_redirects: int = 2
    max_downgrades: int = 1
    stop_budget_fraction: float = 0.90
    downgrade_budget_fraction: float = 0.65
    loop_warning_redirect_threshold: int = 1
    evidence_gap_redirect_threshold: int = 1
    consecutive_tool_error_redirect_threshold: int = 2
    low_support_threshold: float = 0.20
    downgrade_max_tokens_scale: float = 0.50
    downgraded_model: str | None = None


@dataclass(frozen=True)
class ControlDecision:
    action: ControlAction
    reason: str
    max_tokens_scale: float = 1.0
    target_model: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class FailureGatedPolicy:
    """Deterministic controller for continue, redirect, downgrade, and stop decisions."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()

    def decide(self, signals: FailureSignals) -> ControlDecision:
        if signals.at_token_limit:
            return self._decision(ControlAction.STOP, "token_budget_exhausted", signals)

        if signals.at_step_limit:
            return self._decision(ControlAction.STOP, "step_budget_exhausted", signals)

        if self._should_stop_after_failed_redirects(signals):
            return self._decision(ControlAction.STOP, "persistent_failure_after_redirects", signals)

        if self._should_stop_under_budget_pressure(signals):
            return self._decision(ControlAction.STOP, "warning_with_high_budget_pressure", signals)

        redirect_reason = self._redirect_reason(signals)
        if redirect_reason is not None:
            return self._decision(ControlAction.REDIRECT, redirect_reason, signals)

        if self._should_downgrade(signals):
            return self._decision(
                ControlAction.DOWNGRADE,
                "high_cost_pressure_without_severe_warning",
                signals,
                max_tokens_scale=self.config.downgrade_max_tokens_scale,
                target_model=self.config.downgraded_model,
            )

        return self._decision(ControlAction.CONTINUE, "no_gate_triggered", signals)

    def _redirect_reason(self, signals: FailureSignals) -> str | None:
        if signals.redirects_used >= self.config.max_redirects:
            return None

        if signals.loop_warnings >= self.config.loop_warning_redirect_threshold:
            return "loop_warning"

        if signals.evidence_gaps >= self.config.evidence_gap_redirect_threshold:
            return "evidence_gap"

        if (
            signals.consecutive_tool_errors
            >= self.config.consecutive_tool_error_redirect_threshold
        ):
            return "consecutive_tool_errors"

        return None

    def _should_downgrade(self, signals: FailureSignals) -> bool:
        if signals.downgrades_used >= self.config.max_downgrades:
            return False

        if signals.budget_fraction < self.config.downgrade_budget_fraction:
            return False

        if self._has_severe_support_gap(signals):
            return False

        return not self._has_severe_failure_signal(signals)

    def _should_stop_after_failed_redirects(self, signals: FailureSignals) -> bool:
        return (
            signals.redirects_used >= self.config.max_redirects
            and self._has_severe_failure_signal(signals)
            and signals.budget_fraction >= self.config.downgrade_budget_fraction
        )

    def _should_stop_under_budget_pressure(self, signals: FailureSignals) -> bool:
        return signals.has_warning and signals.budget_fraction >= self.config.stop_budget_fraction

    def _has_severe_failure_signal(self, signals: FailureSignals) -> bool:
        return (
            signals.loop_warnings >= self.config.loop_warning_redirect_threshold
            or signals.evidence_gaps >= self.config.evidence_gap_redirect_threshold
            or signals.consecutive_tool_errors
            >= self.config.consecutive_tool_error_redirect_threshold
            or self._has_severe_support_gap(signals)
        )

    def _has_severe_support_gap(self, signals: FailureSignals) -> bool:
        return (
            signals.support_score is not None
            and signals.support_score < self.config.low_support_threshold
            and signals.has_warning
        )

    @staticmethod
    def _decision(
        action: ControlAction,
        reason: str,
        signals: FailureSignals,
        max_tokens_scale: float = 1.0,
        target_model: str | None = None,
    ) -> ControlDecision:
        return ControlDecision(
            action=action,
            reason=reason,
            max_tokens_scale=max_tokens_scale,
            target_model=target_model,
            metadata={
                "budget_fraction": round(signals.budget_fraction, 4),
                "warning_count": signals.warning_count,
                "redirects_used": signals.redirects_used,
                "downgrades_used": signals.downgrades_used,
            },
        )
