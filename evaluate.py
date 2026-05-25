"""
evaluate.py

Development evaluator. Use this while iterating - it is fast and flexible.
For the official score, use submission_eval.py instead.

Usage:
    python evaluate.py --agent dummy --n 10
    python evaluate.py --agent your_agent --defect crack
    python evaluate.py --agent your_agent  # all defect types
"""

import argparse
import os
import numpy as np
from pathlib import Path

from run import run_episode, compute_iou, AGENT_REGISTRY
from data.loader import MVTecLoader

DATA_ROOT = "data/mvtec/hazelnut"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="dummy", choices=list(AGENT_REGISTRY.keys()))
    parser.add_argument("--defect", default=None,
                        choices=["crack", "cut", "hole", "print", None],
                        help="if None, all defect types are evaluated")
    parser.add_argument("--n", type=int, default=None, help="max samples")
    parser.add_argument("--max_steps", type=int, default=7)
    args = parser.parse_args()

    defect_types = [args.defect] if args.defect else None

    try:
        loader = MVTecLoader(DATA_ROOT, split="test", defect_types=defect_types)
    except FileNotFoundError:
        print("Dataset not found. Run: python -m data.download")
        return

    samples = loader.defect_only()
    if args.n:
        samples = samples[:args.n]

    if not samples:
        print("No samples found.")
        return

    AgentClass = AGENT_REGISTRY[args.agent]

    print(f"\nEvaluating [{args.agent}] on {len(samples)} samples\n")
    print(f"{'#':<5} {'defect':<12} {'steps':>6} {'IoU':>8} {'found':>7}")
    print("-" * 42)

    step_counts, ious = [], []

    for i, sample in enumerate(samples):
        agent = AgentClass(query="find the defect", max_steps=args.max_steps)
        result = run_episode(agent, sample, max_steps=args.max_steps, verbose=False)
        steps = result["steps"]
        iou = result["iou"] if result["iou"] is not None else 0.0
        step_counts.append(steps)
        ious.append(iou)
        found = "YES" if iou >= 0.3 else "no"
        print(f"{i:<5} {sample.defect_type:<12} {steps:>6} {iou:>8.3f} {found:>7}")

    print("-" * 42)
    print(f"\n  mean steps : {np.mean(step_counts):.1f}")
    print(f"  mean IoU   : {np.mean(ious):.3f}")
    print(f"  IoU >= 0.3 : {np.mean(np.array(ious) >= 0.3)*100:.1f}%")
    print(f"  IoU >= 0.5 : {np.mean(np.array(ious) >= 0.5)*100:.1f}%\n")


if __name__ == "__main__":
    main()
