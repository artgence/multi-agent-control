import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


NUMBER_PATTERN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class DebateMessage:
    """One structured message from a GSM8K debate trajectory."""

    problem_id: str
    round_index: int
    agent_role: str
    content: str
    numeric_answer: str | None = None
    token_estimate: int | None = None

    @property
    def answer(self) -> str | None:
        return normalize_number(self.numeric_answer or extract_numeric_answer(self.content))

    @property
    def estimated_tokens(self) -> int:
        if self.token_estimate is not None:
            return self.token_estimate
        return estimate_tokens(self.content)

    @property
    def reasoning_length(self) -> int:
        return len(self.content.split())


@dataclass(frozen=True)
class DebateProblemTrace:
    problem_id: str
    question: str
    gold_answer: str
    messages: tuple[DebateMessage, ...]

    @property
    def normalized_gold_answer(self) -> str | None:
        return normalize_number(self.gold_answer)


def estimate_tokens(text: str) -> int:
    # A cheap proxy for local replay before provider token accounting is wired in.
    return max(1, round(len(text) / 4))


def extract_numeric_answer(text: str) -> str | None:
    marker_match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if marker_match:
        return normalize_number(marker_match.group(1))

    matches = NUMBER_PATTERN.findall(text)
    if not matches:
        return None
    return normalize_number(matches[-1])


def normalize_number(value: str | None) -> str | None:
    if value is None:
        return None
    compact = value.replace(",", "").strip()
    if not compact:
        return None
    try:
        number = Decimal(compact)
    except InvalidOperation:
        return None

    normalized = number.normalize()
    if normalized == normalized.to_integral():
        return str(normalized.quantize(Decimal(1)))
    return format(normalized, "f").rstrip("0").rstrip(".")
