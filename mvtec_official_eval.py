"""
mvtec_official_eval.py

Runs an agent on the MVTec AD hazelnut test set, collects the agent's
anomaly_map() output, and feeds it into the official MVTec AD evaluator
(AU-PRO for pixel-level localisation + AU-ROC for image-level classification).

Anomaly map convention:
  - defect images: agent.anomaly_map() — float32 (H, W), higher = more anomalous
  - good images:   all zeros (agent is a detection agent, not a classifier)

Usage:
    python mvtec_official_eval.py --agent dummy
    python mvtec_official_eval.py --agent your_agent --max_steps 10
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image as PILImage

# Make the official evaluation scripts importable.
sys.path.insert(0, str(Path(__file__).parent / "mvtec_ad_evaluation"))
from evaluate_experiment import calculate_au_pro_au_roc, parse_dataset_files  # noqa: E402

from data.loader import MVTecLoader
from env.environment import CropEnv, StepLimitExceeded
from agent.dummy_agent import DummyGridAgent

# ---------------------------------------------------------------------------
# Agent registry — add your agent here
# ---------------------------------------------------------------------------
AGENT_REGISTRY = {
    "dummy": DummyGridAgent,
    # "your_agent": YourAgent,
}

DATA_ROOT   = "data/mvtec/hazelnut"
CATEGORY    = "hazelnut"
MAX_STEPS   = 7
SEED        = 42
OUTPUT_DIR  = Path("outputs")
MAPS_DIR    = OUTPUT_DIR / "anomaly_maps"
METRICS_DIR = OUTPUT_DIR / "mvtec_metrics"


# ---------------------------------------------------------------------------
# Episode runner — returns the agent so caller can call anomaly_map()
# ---------------------------------------------------------------------------

def run_episode(AgentClass, sample, max_steps: int, query: str = None):
    env = CropEnv(sample.image_path, max_steps=max_steps)
    q = query or f"find the {sample.defect_type} defect"
    agent = AgentClass(query=q, max_steps=max_steps)
    agent.reset()

    obs = env.reset()
    agent.observe(obs)

    try:
        while not agent.should_stop(obs):
            x, y, w, h = agent.step(obs)
            obs = env.step(x, y, w, h)
            agent.observe(obs)
    except StepLimitExceeded:
        pass

    try:
        prediction = agent.predict()
    except Exception:
        prediction = None

    return env, agent, prediction


# ---------------------------------------------------------------------------
# TIFF writer
# ---------------------------------------------------------------------------

def _observed_mask(history, image_shape) -> np.ndarray:
    """
    Binary float32 mask: 1.0 where the agent took a crop, 0.0 elsewhere.
    Used to zero out anomaly scores for pixels the agent never observed —
    prevents agents from painting the full image to inflate AU-PRO.
    The evaluator owns env.history so agents cannot tamper with it.
    """
    H, W = image_shape
    mask = np.zeros((H, W), dtype=np.float32)
    for x, y, w, h in history:
        mask[y:y+h, x:x+w] = 1.0
    return mask


def save_tiff(amap: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(out_path), amap)


def zero_map(image_shape):
    H, W = image_shape
    return np.zeros((H, W), dtype=np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True, choices=list(AGENT_REGISTRY.keys()))
    parser.add_argument("--max_steps", type=int, default=MAX_STEPS)
    parser.add_argument("--pro_limit", type=float, default=0.3,
                        help="AU-PRO integration upper bound (default 0.3)")
    parser.add_argument("--data_root", default=DATA_ROOT)
    args = parser.parse_args()

    AgentClass = AGENT_REGISTRY[args.agent]

    try:
        loader = MVTecLoader(args.data_root, split="test", defect_types=None)
    except FileNotFoundError as e:
        print(f"[!] {e}\nRun: python -m data.download")
        return

    maps_category_dir = MAPS_DIR / CATEGORY

    print(f"\nGenerating anomaly maps — agent={args.agent}, max_steps={args.max_steps}")
    print(f"{'#':<5} {'defect':<12} {'steps':>6} {'map_max':>8} {'prediction'}")
    print("-" * 65)

    results = []
    t0 = time.time()

    for i, sample in enumerate(loader):
        pil_img = PILImage.open(sample.image_path)
        img_shape = (pil_img.height, pil_img.width)

        tiff_path = (
            maps_category_dir / "test" /
            sample.defect_type /
            Path(sample.image_path).stem
        )  # no extension — generic_util.read_tiff appends it

        # Run the agent on ALL images — including good ones.
        # Good images get real agent maps (not zeros) so AU-ROC is meaningful.
        # If the agent can't distinguish good vs defect, AU-ROC will correctly
        # reflect that — giving zero maps to good images trivially inflates AU-ROC to 1.0.
        query = f"find the defect in this hazelnut image"
        env, agent, prediction = run_episode(AgentClass, sample, args.max_steps, query)

        amap = agent.anomaly_map()
        assert amap.shape == img_shape, (
            f"anomaly_map() returned shape {amap.shape}, expected {img_shape}"
        )
        assert amap.dtype == np.float32, (
            f"anomaly_map() must return float32, got {amap.dtype}"
        )

        # --- gaming fix: zero out pixels the agent never observed ---
        # anomaly_map() is free to return any values, but scores outside
        # the union of crop regions are forced to 0. Agents cannot paint
        # unseen pixels to inflate AU-PRO.
        observed_mask = _observed_mask(env.history, img_shape)
        amap = amap * observed_mask

        save_tiff(amap, Path(str(tiff_path) + ".tiff"))

        if sample.has_defect:
            results.append({
                "defect_type": sample.defect_type,
                "steps": env.step_count,
                "prediction": list(prediction) if prediction else None,
                "map_max": float(amap.max()),
            })
            print(
                f"{i:<5} {sample.defect_type:<12} {env.step_count:>6} "
                f"{amap.max():>8.3f}  {prediction}"
            )

    elapsed_gen = time.time() - t0
    print(f"\nMaps written to {maps_category_dir}/  ({elapsed_gen:.1f}s)\n")

    # --- official MVTec evaluation ---
    # parse_dataset_files expects parent of category dir (data/mvtec/, not data/mvtec/hazelnut/)
    print("Running official MVTec AD evaluation...")
    gt_filenames, prediction_filenames = parse_dataset_files(
        object_name=CATEGORY,
        dataset_base_dir=str(Path(args.data_root).parent),
        anomaly_maps_dir=str(MAPS_DIR),
    )

    au_pro, au_roc, pro_curve, roc_curve = calculate_au_pro_au_roc(
        gt_filenames=gt_filenames,
        prediction_filenames=prediction_filenames,
        integration_limit=args.pro_limit,
    )

    mean_steps = float(np.mean([r["steps"] for r in results])) if results else 0.0

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "agent": args.agent,
        "config": {
            "max_steps": args.max_steps,
            "pro_integration_limit": args.pro_limit,
            "seed": SEED,
        },
        "official_metrics": {
            "au_pro": round(au_pro, 4),
            "au_roc": round(au_roc, 4),
        },
        "agent_metrics": {
            "mean_steps": round(mean_steps, 2),
            "n_defect_images": len(results),
        },
    }
    report_path = METRICS_DIR / f"{args.agent}_official_metrics.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  OFFICIAL RESULTS: {args.agent}")
    print(f"{'='*50}")
    print(f"  AU-PRO (FPR≤{args.pro_limit})  : {au_pro:.4f}")
    print(f"  AU-ROC (image-level) : {au_roc:.4f}")
    print(f"  Mean steps (budget)  : {mean_steps:.1f} / {args.max_steps}")
    print(f"\n  Report: {report_path}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
