from dataclasses import dataclass


@dataclass(frozen=True)
class CostProxyWeights:
    token: float = 1.0
    latency: float = 0.0
    gpu_second: float = 0.0
    energy_watt_second: float = 0.0


def cost_proxy(
    *,
    total_tokens: int,
    latency_s: float = 0.0,
    gpu_seconds: float = 0.0,
    energy_watt_seconds: float = 0.0,
    weights: CostProxyWeights | None = None,
) -> float:
    weights = weights or CostProxyWeights()
    return (
        weights.token * total_tokens
        + weights.latency * latency_s
        + weights.gpu_second * gpu_seconds
        + weights.energy_watt_second * energy_watt_seconds
    )


def cost_adjusted_success(success: bool, run_cost: float, baseline_cost: float = 1.0) -> float:
    if not success:
        return 0.0
    if run_cost <= 0:
        return float("inf")
    return baseline_cost / run_cost


def post_warning_token_fraction(total_tokens: int, post_warning_tokens: int) -> float:
    if total_tokens <= 0:
        return 0.0
    return post_warning_tokens / total_tokens
