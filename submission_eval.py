"""
submission_eval.py

Official evaluator for candidate submissions.

This is the script we run on your agent. Do not modify it.
It evaluates your agent on a fixed, seeded subset of the hazelnut test set
and produces a submission report in outputs/submission_report.json.

Usage:
    python submission_eval.py --agent your_agent

Your agent must be registered in AGENT_REGISTRY inside this file.
Add one line:
    from agent.your_agent import YourAgent
    AGENT_REGISTRY["your_agent"] = YourAgent

Then run:
    python submission_eval.py --agent your_agent

The report includes:
  - per-image step count and IoU
  - aggregate metrics (mean steps, mean IoU, IoU@0.5)
  - a validity check (did the agent stay within the step budget?)
  - a leaderboard-style summary line
"""

import argparse
import json
import os
import time
import traceback
from pathlib import Path
from typing import Dict, List

import numpy as np

from data.loader import MVTecLoader
from env.environment import CropEnv, StepLimitExceeded
from agent.dummy_agent import DummyGridAgent

# -----------------------------------------------------------------------
# AGENT REGISTRY
# Add your agent here. That's the only change you make to this file.
# -----------------------------------------------------------------------
AGENT_REGISTRY = {
    "dummy": DummyGridAgent,
    # "your_agent": YourAgent,  # <-- uncomment and import your agent
}

# -----------------------------------------------------------------------
# Evaluation config - fixed, do not change
# -----------------------------------------------------------------------
DATA_ROOT       = "data/mvtec/hazelnut"
SPLIT           = "test"
SEED            = 42
N_SAMPLES       = 30        # how many images we evaluate on
MAX_STEPS       = 7        # hard budget per image (area-cost units, not raw crop count)
MIN_IOU_PASS    = 0.3       # IoU threshold for a "found" prediction
OUTPUT_DIR      = Path("outputs")
REPORT_NAME     = "submission_report.json"

# Fixed defect types used in evaluation (excludes 'good')
EVAL_DEFECTS    = ["crack", "cut", "hole", "print"]  # hazelnut defect types


def compute_iou(box_a, box_b):
    if box_a is None or box_b is None:
        return 0.0
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def run_episode(AgentClass, sample, query: str) -> Dict:
    env = CropEnv(sample.image_path, max_steps=MAX_STEPS)
    agent = AgentClass(query=query, max_steps=MAX_STEPS)
    agent.reset()

    obs = env.reset()
    agent.observe(obs)

    error = None
    step_limit_hit = False

    try:
        while not agent.should_stop(obs):
            x, y, w, h = agent.step(obs)
            obs = env.step(x, y, w, h)
            agent.observe(obs)
    except StepLimitExceeded:
        step_limit_hit = True
    except Exception as e:
        error = traceback.format_exc()

    try:
        prediction = agent.predict()
    except Exception as e:
        prediction = None
        if error is None:
            error = traceback.format_exc()

    gt_bbox = sample.ground_truth_bbox()
    iou = compute_iou(prediction, gt_bbox)

    return {
        "image": Path(sample.image_path).name,
        "defect_type": sample.defect_type,
        "steps": env.step_count,
        "step_limit_hit": step_limit_hit,
        "prediction": list(prediction) if prediction else None,
        "gt_bbox": list(gt_bbox) if gt_bbox else None,
        "iou": round(iou, 4),
        "found": iou >= MIN_IOU_PASS,
        "error": error,
    }


def select_eval_samples(loader: MVTecLoader, n: int, seed: int) -> List:
    rng = np.random.default_rng(seed)
    defect_samples = loader.defect_only()
    # filter to eval defect types only
    defect_samples = [s for s in defect_samples if s.defect_type in EVAL_DEFECTS]
    if len(defect_samples) == 0:
        raise RuntimeError(
            f"No samples found for defect types {EVAL_DEFECTS}.\n"
            f"Run: python -m data.download"
        )
    indices = rng.choice(len(defect_samples), size=min(n, len(defect_samples)), replace=False)
    return [defect_samples[i] for i in sorted(indices)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent", required=True, choices=list(AGENT_REGISTRY.keys()),
        help="agent key from AGENT_REGISTRY"
    )
    parser.add_argument(
        "--data_root", default=DATA_ROOT,
        help="path to hazelnut category folder"
    )
    args = parser.parse_args()

    AgentClass = AGENT_REGISTRY[args.agent]

    # load samples
    try:
        loader = MVTecLoader(args.data_root, split=SPLIT)
    except FileNotFoundError as e:
        print(f"[!] {e}")
        print("Run: python -m data.download")
        return

    samples = select_eval_samples(loader, N_SAMPLES, SEED)

    OUTPUT_DIR.mkdir(exist_ok=True)

    print(f"\nSubmission Evaluator")
    print(f"{'='*52}")
    print(f"  Agent      : {args.agent}")
    print(f"  Samples    : {len(samples)}")
    print(f"  Max steps  : {MAX_STEPS} per image")
    print(f"  IoU pass   : >= {MIN_IOU_PASS}")
    print(f"{'='*52}")
    print(f"\n{'#':<5} {'defect':<12} {'steps':>6} {'IoU':>8} {'found':>7} {'error':>6}")
    print(f"{'-'*46}")

    results = []
    t0 = time.time()

    for i, sample in enumerate(samples):
        query = f"find the {sample.defect_type} defect in this hazelnut image"
        row = run_episode(AgentClass, sample, query)
        results.append(row)

        err_flag = "YES" if row["error"] else "-"
        found_flag = "YES" if row["found"] else "no"
        print(
            f"{i:<5} {row['defect_type']:<12} {row['steps']:>6} "
            f"{row['iou']:>8.3f} {found_flag:>7} {err_flag:>6}"
        )

    elapsed = time.time() - t0

    # --- aggregate metrics ---
    steps = [r["steps"] for r in results]
    ious = [r["iou"] for r in results]
    found = [r["found"] for r in results]
    errors = [r for r in results if r["error"]]
    limit_hits = [r for r in results if r["step_limit_hit"]]

    mean_steps = float(np.mean(steps))
    mean_iou   = float(np.mean(ious))
    median_iou = float(np.median(ious))
    found_rate = float(np.mean(found))
    iou_50     = float(np.mean(np.array(ious) >= 0.5))

    # per-defect breakdown
    from collections import defaultdict
    per_defect: Dict[str, List] = defaultdict(list)
    for r in results:
        per_defect[r["defect_type"]].append(r)

    defect_summary = {}
    for dtype, rows in sorted(per_defect.items()):
        defect_summary[dtype] = {
            "n": len(rows),
            "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
            "mean_iou": round(float(np.mean([r["iou"] for r in rows])), 4),
            "found_rate": round(float(np.mean([r["found"] for r in rows])), 4),
        }

    report = {
        "agent": args.agent,
        "config": {
            "n_samples": len(samples),
            "max_steps": MAX_STEPS,
            "seed": SEED,
            "min_iou_pass": MIN_IOU_PASS,
            "eval_defects": EVAL_DEFECTS,
        },
        "aggregate": {
            "mean_steps": round(mean_steps, 2),
            "mean_iou": round(mean_iou, 4),
            "median_iou": round(median_iou, 4),
            "found_rate": round(found_rate, 4),
            "iou_at_0.5": round(iou_50, 4),
            "step_limit_hits": len(limit_hits),
            "errors": len(errors),
            "elapsed_sec": round(elapsed, 1),
        },
        "per_defect": defect_summary,
        "per_image": results,
    }

    report_path = OUTPUT_DIR / REPORT_NAME
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # --- print summary ---
    print(f"\n{'='*52}")
    print(f"  RESULTS: {args.agent}")
    print(f"{'='*52}")
    print(f"  Mean steps       : {mean_steps:.1f}  (lower is better, budget={MAX_STEPS})")
    print(f"  Mean IoU         : {mean_iou:.3f}")
    print(f"  Median IoU       : {median_iou:.3f}")
    print(f"  Found rate       : {found_rate*100:.1f}%  (IoU >= {MIN_IOU_PASS})")
    print(f"  IoU >= 0.5       : {iou_50*100:.1f}%")
    print(f"  Step limit hits  : {len(limit_hits)} / {len(samples)}")
    print(f"  Errors           : {len(errors)}")
    print(f"\n  Per-defect breakdown:")
    for dtype, s in defect_summary.items():
        print(f"    {dtype:<12}  steps={s['mean_steps']:.1f}  iou={s['mean_iou']:.3f}  found={s['found_rate']*100:.0f}%")
    print(f"\n  Report saved to: {report_path}")
    print(f"{'='*52}\n")

    if errors:
        print(f"[!] {len(errors)} episodes raised exceptions. First error:")
        print(errors[0]["error"])

    # leaderboard line (single line for easy sharing)
    lb = (
        f"[{args.agent}] "
        f"steps={mean_steps:.1f} | "
        f"iou={mean_iou:.3f} | "
        f"found={found_rate*100:.0f}% | "
        f"iou@0.5={iou_50*100:.0f}%"
    )
    print(f"Leaderboard line:\n  {lb}\n")


if __name__ == "__main__":
    main()
