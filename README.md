# Trace-Based Early Stopping

Working project for:

**Trace-Based Early Stopping for LLM Multi-Agent Workflows**

The MVP tests whether lightweight structured observability signals from partial GSM8K multi-agent debate traces can predict low-value continuation early enough to save inference cost while preserving answer quality.

## MVP Pipeline

```text
AutoGen-style GSM8K debate -> trajectory logger -> feature extractor
-> Random Forest stop score -> offline replay -> cost-quality table
```

The first implementation intentionally avoids building a full agent framework. It supports an AutoGen-style runner, structured trace records, per-round feature extraction, a Random Forest stop model, and offline replay.

## Structure

```text
src/
  agents/          Debate runner adapters.
  controller/      Stop model and control policy helpers.
  llm_client/      vLLM/OpenAI-compatible client helpers.
  observability/   Debate traces and feature extraction.
  evaluation/      Replay and cost-quality metrics.
scripts/           Local and RunPod entry points.
configs/           MVP experiment configuration.
data/              GSM8K data or local symlinks.
results/           Local result outputs.
tests/             Local pipeline tests.
```

## Local Smoke Test

```bash
python3 scripts/run_pilot.py
python3 -m unittest discover tests
python3 scripts/run_experiment.py --condition rf_early_stop --config configs/gsm8k_rf_early_stop.yaml --run-name smoke --dry-run
```

## RF Replay

For real traces, use JSONL with one problem per line:

```json
{"problem_id":"gsm8k_001","question":"...","gold_answer":"42","messages":[{"round_index":1,"agent_role":"solver_a","content":"... #### 42"}]}
```

Then run:

```bash
python3 scripts/train_replay.py --traces data/gsm8k_debate_traces.jsonl --threshold 0.8
```

## First Milestone

Build one clean pipeline:

```text
GSM8K traces -> per-round features -> RF low-value-continuation score
-> offline stopping replay -> cost-quality table
```
