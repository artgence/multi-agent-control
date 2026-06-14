#!/usr/bin/env python3
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path


NVIDIA_SMI_QUERY = [
    "timestamp",
    "index",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "power.draw",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect GPU metrics with nvidia-smi.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval-s", type=float, default=1.0)
    parser.add_argument("--duration-s", type=float, default=60.0)
    return parser.parse_args()


def read_gpu_rows() -> list[list[str]]:
    command = [
        "nvidia-smi",
        f"--query-gpu={','.join(NVIDIA_SMI_QUERY)}",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    rows = []
    for line in result.stdout.strip().splitlines():
        rows.append([field.strip() for field in line.split(",")])
    return rows


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.duration_s

    try:
        with args.output.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(NVIDIA_SMI_QUERY)
            while time.time() < deadline:
                writer.writerows(read_gpu_rows())
                handle.flush()
                time.sleep(args.interval_s)
    except FileNotFoundError:
        print("nvidia-smi was not found. Run this script inside the GPU pod.", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
