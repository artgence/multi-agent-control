# Failure-Gated Inference Control

This project contains the working code and experiment scaffolding for Paper 2:

**Failure-Gated Inference Control for Cost-Aware Multi-Agent LLM Systems**

The goal is to test whether runtime failure signals can reduce wasted LLM inference in multi-agent systems while preserving answer quality.

## Structure

```text
src/
  agents/          Agent-facing types and adapters.
  controller/      Failure-gated policy logic.
  llm_client/      vLLM/OpenAI-compatible client helpers.
  observability/   Trace events and signal extraction.
  evaluation/      Cost and quality metric helpers.
scripts/           Local and RunPod entry points.
configs/           Experiment and serving configuration.
data/              Local input data or symlinks.
results/           Local result outputs.
notebooks/         Analysis notebooks.
tests/             Local policy tests.
```

## Local Smoke Test

From this folder:

```bash
python3 scripts/run_pilot.py
python3 -m unittest discover tests
```

## Experiment Conditions

The initial comparisons are:

* `baseline`: fixed-budget multi-agent run with no control.
* `static_budget`: fixed early-stop budget without failure-aware signals.
* `failure_gated`: runtime continue, redirect, downgrade, or stop decisions.

RunPod should be used for vLLM serving, full experiments, raw traces, and GPU metrics.
