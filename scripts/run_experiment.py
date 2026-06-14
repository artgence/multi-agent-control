#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run trace-based early-stopping experiment.")
    parser.add_argument("--condition", required=True, choices=["fixed_rounds", "rf_early_stop"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = {
        "condition": args.condition,
        "config": str(args.config),
        "run_name": args.run_name,
        "dry_run": args.dry_run,
        "pipeline": "gsm8k_trace_features_rf_replay",
        "status": "mvp_scaffold_ready",
    }
    print(json.dumps(summary, indent=2, sort_keys=True))

    if not args.dry_run:
        raise SystemExit(
            "Experiment runner integration is next: GSM8K debate traces, RF training, replay."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
