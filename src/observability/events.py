from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TraceEvent:
    """A normalized event emitted by the multi-agent runtime."""

    run_id: str
    step_index: int
    event_type: str
    agent: str | None = None
    tokens_prompt: int = 0
    tokens_completion: int = 0
    warning_label: str | None = None
    tool_error: bool = False
    support_score: float | None = None
    latency_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.tokens_prompt + self.tokens_completion
