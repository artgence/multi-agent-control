# Paper 2 Memory

Paper: **Failure-Gated Inference Control for Cost-Aware Multi-Agent LLM Systems**

Core question:

> Can runtime failure signals reduce wasted LLM inference in multi-agent systems while preserving answer quality?

## Positioning

This paper should extend the first paper from diagnosis to control.

* Paper 1 claim: failure-aware observability signals expose waste earlier than final-answer evaluation.
* Paper 2 claim: those signals can drive runtime decisions that reduce wasted inference while preserving answer quality.
* Keep the contribution as a runtime control framework, not a new benchmark, model, or generic agent architecture.
* Treat cost as measured proxies unless exact dollar, energy, or billing coefficients are added.

## Intended Contributions

1. A runtime control framework using failure-aware observability signals.
2. A policy that decides when to continue, redirect, downgrade, or stop.
3. A vLLM-based experiment measuring token, latency, throughput, and GPU-cost proxies.
4. Evidence that failure-gated control improves cost-adjusted success compared with fixed-budget baselines.

## Inherited Evidence From Paper 1

Use this as starting motivation, not as final Paper 2 evidence.

* Dataset snapshot: local deduplicated GAIA 2023 validation, 165 tasks.
  * Level 1: 53
  * Level 2: 86
  * Level 3: 26
* Baseline full-run limits:
  * `max_steps=8`
  * `max_tool_calls=8`
  * `timeout_s=30`
  * `temperature=0`
  * `budget_total_tokens=25000`
* Operational outcomes:
  * 98 usable finals
  * 67 failed/no-final runs
* Failure-related signals that predicted unusable outcomes:
  * any triage label: Pearson `r=0.550`
  * tool-error rate: Pearson `r=0.391`
  * total tokens: Pearson `r=0.267`
  * sentence-support mean: Pearson `r=-0.594`
  * answer-evidence similarity: Pearson `r=-0.568`
* Failed warned runs had large post-warning token waste:
  * mean post-warning token fraction: `0.581`
  * median post-warning token fraction: `0.611`
  * Level 2 mean: `0.638`
* Small Level-2 intervention pilot:
  * 10 tasks
  * terminations: `final_ok=8`, `max_steps_exceeded=1`, `repeated_action_loop=1`
  * warned failed runs: 1
  * mean post-warning token fraction: `0.304`
  * Interpret cautiously; this pilot is descriptive, not definitive causal evidence.

## Control Actions

The policy action space should be explicit and auditable.

| Action | Meaning | Example trigger |
| --- | --- | --- |
| `continue` | Keep current inference path | no warning or low expected waste |
| `redirect` | Change task strategy while preserving budget | loop warning, evidence gap, repeated tool failure |
| `downgrade` | Move to cheaper inference profile | high cost pressure without severe quality warning |
| `stop` | Terminate early and return abstention/failure state | high failure risk after warnings and budget pressure |

Redirect should usually be attempted before stop because Paper 1 showed that some warned runs recover.

## First Policy Design

Start with a deterministic, transparent policy before learning thresholds.

Inputs:

* step index and maximum steps
* total tokens and token budget
* post-warning tokens
* loop warning count
* evidence-gap count
* tool-error count and consecutive tool-error count
* semantic support score when available
* number of previous redirects and downgrades

Initial rules:

* Stop if hard token or step budget is exhausted.
* Stop if a severe warning persists after maximum redirect attempts and budget pressure is high.
* Redirect on early loop warnings, evidence gaps, or repeated tool failures.
* Downgrade when budget pressure is high but failure signals are not severe enough to stop.
* Continue otherwise.

## Experimental Conditions

Minimum comparison set:

1. `baseline`: fixed steps/tool/token limits, no runtime control.
2. `static_budget`: static early-stop budget without failure-aware signals.
3. `failure_gated`: continue/redirect/downgrade/stop policy using runtime signals.

Optional later conditions:

* `oracle_warning`: offline upper bound using known post-hoc failure labels.
* `redirect_only`: isolates the effect of strategy redirection.
* `stop_only`: isolates the effect of early termination.
* `downgrade_only`: isolates smaller-model or cheaper-profile continuation.

## Metrics

Quality:

* usable final rate
* GAIA correctness where answer labels are available
* judge-supported answer rate for sampled traces
* abstention/no-final rate

Cost and efficiency:

* prompt tokens
* completion tokens
* total tokens
* wall-clock latency
* tokens/sec
* GPU memory used
* GPU utilization
* power draw if available
* post-warning token fraction
* cost-adjusted success

Recommended cost proxy:

```text
cost_proxy = a * total_tokens
           + b * latency_seconds
           + c * gpu_seconds
           + d * energy_watt_seconds
```

Keep coefficients configurable. Report raw components even if the final proxy is normalized.

## Local Machine Responsibilities

The local repo is the source of truth.

Use the laptop for:

* editing code
* organizing the repo
* writing controllers and policies
* unit testing non-GPU logic
* debugging parsing and logging
* paper writing
* plotting result tables
* small API smoke tests through the RunPod proxy

## Remote RunPod Responsibilities

Use the remote pod for:

* running vLLM
* running full multi-agent-control experiments
* collecting GPU metrics
* saving raw traces
* running long jobs
* reproducing final tables

Serving-side metrics to collect inside the GPU environment:

* latency
* tokens/sec
* GPU memory
* GPU utilization
* power draw if available
* per-run cost proxy
* post-warning token waste

## Current Project Layout

```text
multi-agent-control/
  src/
    agents/
    controller/
    llm_client/
    observability/
    evaluation/
  scripts/
    run_pilot.py
    run_experiment.py
    collect_gpu_metrics.py
  configs/
    local_vllm.yaml
    runpod_vllm.yaml
    baseline.yaml
    static_budget.yaml
    failure_gated.yaml
  data/
  results/
  notebooks/
  tests/
  README.md
  memory.md
```

## Open Decisions

* Which vLLM-served model is the default experimental model?
* Whether `downgrade` means a smaller model, lower max tokens, cheaper decoding, or all of these.
* Whether redirects are implemented as system-prompt interventions, agent reassignment, tool-policy changes, or a combination.
* Whether final quality is measured with exact GAIA labels, LLM judge, or a hybrid.
* Which GPU-cost proxy is stable enough for the final paper tables.

## Immediate Next Steps

1. Validate the local failure-gated policy with unit tests and synthetic traces.
2. Adapt Paper 1 trace logging into the new `observability` layer.
3. Add a vLLM/OpenAI-compatible smoke test against local or RunPod endpoint.
4. Port the baseline runner into `scripts/run_experiment.py`.
5. Run a tiny 3-5 task pilot for `baseline`, `static_budget`, and `failure_gated`.
6. Once pilot traces look correct, move full runs to RunPod.
