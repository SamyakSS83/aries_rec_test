"""
run.py

Run an agent on a single hazelnut image and visualise the result.
Crops requested by the agent are drawn in blue; ground truth in green; prediction in red.

Usage:
    python run.py --defect crack --index 0
    python run.py --defect hole --index 2 --agent your_agent
    python run.py --defect cut --index 0 --max_steps 30 --no_vis
"""

import argparse
import os
import numpy as np
from PIL import Image, ImageDraw

from env.environment import CropEnv, StepLimitExceeded
from data.loader import MVTecLoader
from agent.dummy_agent import DummyGridAgent

AGENT_REGISTRY = {
    "dummy": DummyGridAgent,
    # "your_agent": YourAgent,   # add your agent here
}

DATA_ROOT = "data/mvtec/hazelnut"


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


def run_episode(agent, sample, max_steps=50, verbose=True):
    env = CropEnv(sample.image_path, max_steps=max_steps)
    agent.reset()

    obs = env.reset()
    agent.observe(obs)

    try:
        while not agent.should_stop(obs):
            x, y, w, h = agent.step(obs)
            obs = env.step(x, y, w, h)
            agent.observe(obs)
            if verbose:
                print(f"  step {obs.step_count:>2}: crop ({x}, {y}, {w}, {h})")
    except StepLimitExceeded as e:
        print(f"  [!] {e}")

    prediction = agent.predict()
    gt_bbox = sample.ground_truth_bbox()
    iou = compute_iou(prediction, gt_bbox)

    if verbose:
        print(f"\n  steps taken  : {env.step_count}")
        print(f"  prediction   : {prediction}")
        print(f"  ground truth : {gt_bbox}")
        print(f"  IoU          : {iou:.3f}" if gt_bbox else "  IoU: N/A")

    return {
        "steps": env.step_count,
        "prediction": prediction,
        "gt_bbox": gt_bbox,
        "iou": iou,
        "history": env.history,
    }


def visualise(sample, result, out_path):
    img = Image.open(sample.image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    for (x, y, w, h) in result["history"]:
        draw.rectangle([x, y, x+w, y+h], outline=(100, 180, 255), width=1)

    if result["gt_bbox"]:
        x, y, w, h = result["gt_bbox"]
        draw.rectangle([x, y, x+w, y+h], outline=(0, 220, 80), width=3)

    if result["prediction"]:
        x, y, w, h = result["prediction"]
        draw.rectangle([x, y, x+w, y+h], outline=(255, 60, 60), width=3)

    img.save(out_path)
    print(f"\n  visualisation: {out_path}")
    print(f"  blue=crops  green=gt  red=prediction")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--defect", default="crack",
                        choices=["crack", "cut", "hole", "print"],
                        help="defect type to test on")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--agent", default="dummy", choices=list(AGENT_REGISTRY.keys()))
    parser.add_argument("--max_steps", type=int, default=7)
    parser.add_argument("--no_vis", action="store_true")
    args = parser.parse_args()

    loader = MVTecLoader(DATA_ROOT, split="test", defect_types=[args.defect])
    if len(loader) == 0:
        print(f"No samples found. Run: python -m data.download")
        return

    sample = loader[args.index % len(loader)]
    print(f"\nImage  : {sample.image_path}")
    print(f"Defect : {sample.defect_type}")
    print(f"Agent  : {args.agent}\n")

    AgentClass = AGENT_REGISTRY[args.agent]
    agent = AgentClass(query=f"find the {args.defect} defect", max_steps=args.max_steps)

    result = run_episode(agent, sample, max_steps=args.max_steps)

    if not args.no_vis:
        os.makedirs("outputs", exist_ok=True)
        vis_path = f"outputs/{args.defect}_{args.index:03d}_{args.agent}.png"
        visualise(sample, result, vis_path)


if __name__ == "__main__":
    main()
