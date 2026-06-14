from collections.abc import Iterable

from controller.signals import FailureSignals

from .events import TraceEvent


LOOP_LABELS = {"LOOPING_WARNING", "REPEATED_ACTION_LOOP", "SEARCH_REPEAT_BLOCKED"}
EVIDENCE_LABELS = {"EVIDENCE_GAP", "WEAK_SUPPORT", "INSUFFICIENT_EVIDENCE"}


def signals_from_events(
    events: Iterable[TraceEvent],
    *,
    max_steps: int = 8,
    token_budget: int = 25_000,
    redirects_used: int = 0,
    downgrades_used: int = 0,
) -> FailureSignals:
    event_list = list(events)
    total_tokens = sum(event.total_tokens for event in event_list)
    loop_warnings = sum(1 for event in event_list if event.warning_label in LOOP_LABELS)
    evidence_gaps = sum(1 for event in event_list if event.warning_label in EVIDENCE_LABELS)
    tool_errors = sum(1 for event in event_list if event.tool_error)
    consecutive_tool_errors = _trailing_tool_errors(event_list)
    support_scores = [event.support_score for event in event_list if event.support_score is not None]
    first_warning_index = _first_warning_index(event_list)

    post_warning_tokens = 0
    if first_warning_index is not None:
        post_warning_tokens = sum(event.total_tokens for event in event_list[first_warning_index + 1 :])

    return FailureSignals(
        step_index=max((event.step_index for event in event_list), default=0),
        max_steps=max_steps,
        total_tokens=total_tokens,
        token_budget=token_budget,
        post_warning_tokens=post_warning_tokens,
        loop_warnings=loop_warnings,
        evidence_gaps=evidence_gaps,
        tool_errors=tool_errors,
        consecutive_tool_errors=consecutive_tool_errors,
        redirects_used=redirects_used,
        downgrades_used=downgrades_used,
        support_score=support_scores[-1] if support_scores else None,
    )


def _trailing_tool_errors(events: list[TraceEvent]) -> int:
    count = 0
    for event in reversed(events):
        if event.tool_error:
            count += 1
        else:
            break
    return count


def _first_warning_index(events: list[TraceEvent]) -> int | None:
    for index, event in enumerate(events):
        if event.warning_label or event.tool_error:
            return index
    return None
