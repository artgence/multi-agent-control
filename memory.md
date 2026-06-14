# Project Memory

Project direction: **Trace-Based Early Stopping for LLM Multi-Agent Workflows**

Core question:

> Given a partial execution trajectory from an LLM agent or multi-agent workflow, can lightweight structured observability signals predict low-value continuation early enough to save inference cost while preserving final answer quality?

## Current Framing

This is not just "a Random Forest on logs." The contribution is a lightweight observability-driven runtime control method for compound LLM / agentic inference systems, evaluated through cost-quality tradeoff rather than only final accuracy.

The first experiment should prove one clean pipeline:

```text
AutoGen-style GSM8K debate -> trajectory logger -> feature extractor
-> Random Forest stop score -> offline replay -> cost-quality table
```

## MVP Scope

* Framework: AutoGen or a simple AutoGen-style multi-agent debate runner.
* Benchmark: GSM8K.
* Agents: two solver agents plus one verifier/critic agent.
* Execution: fixed debate/revision rounds per problem.
* Logging: structured trajectory data after each agent message or round.
* Model: Random Forest classifier.
* Prediction target: probability that continuing the trajectory is low-value or likely to end in failure.
* Evaluation: offline replay at each round using the RF stop score.

## Runtime Features

Use lightweight structured observability signals:

* round number
* cumulative token estimate
* number of unique numeric answers
* consensus ratio
* answer changed flag
* same-answer repeat count
* verifier disagreement
* valid numeric answer present
* reasoning length
* reasoning length change

Store final correctness for training labels and evaluation, not as a runtime feature.

## Metrics

Report:

* round savings
* token savings
* final fixed-round accuracy
* replay accuracy
* accuracy retained
* failed-run early-stop rate
* false-stop rate

## Avoid Overbuilding

* Do not build a new MAS framework.
* Do not start with GAIA-only because it is too small.
* Do not start with SWE-bench because it is too heavy.
* Do not add metaheuristics, neural sequence models, or LLM judge yet.
* Do not claim one RF model generalizes to all benchmarks.

## Future Work

After the GSM8K MVP works, extend the same observability idea to:

* HumanEval/MBPP for coding tasks
* GAIA for tool-use assistant traces
* SWE-bench/SWE-agent for realistic software-agent workflows

## Immediate Next Steps

1. Build the GSM8K debate trajectory logger.
2. Extract per-round feature rows from partial trajectories.
3. Train a Random Forest stop classifier offline.
4. Replay fixed-round traces with stop thresholds.
5. Produce the first cost-quality table.
