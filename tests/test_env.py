"""
tests/test_env.py

Sanity checks for CropEnv. Run with:
    python -m tests.test_env

Uses a synthetic image — no dataset download needed.
"""

import sys
import os
import math
import numpy as np
import tempfile
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from env.environment import CropEnv, StepLimitExceeded, COST_BASE_PIXELS


def make_test_image(h=512, w=512):
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    Image.fromarray(arr).save(tmp.name)
    return tmp.name


# ---------------------------------------------------------------------------
# Core behaviour
# ---------------------------------------------------------------------------

def test_reset_returns_no_thumbnail():
    path = make_test_image()
    env = CropEnv(path)
    obs = env.reset()
    assert obs.crop is None, f"Expected crop=None on reset, got {type(obs.crop)}"
    assert obs.step_count == 0
    assert obs.step_cost == 0
    assert obs.image_shape == (512, 512)
    print("PASS test_reset_returns_no_thumbnail")


def test_step_returns_correct_patch():
    path = make_test_image(512, 512)
    env = CropEnv(path, max_steps=10)
    env.reset()
    obs = env.step(0, 0, 128, 128)
    assert obs.crop.shape == (128, 128, 3), f"Got {obs.crop.shape}"
    assert obs.crop_coords == (0, 0, 128, 128)
    expected_cost = max(1, math.ceil(128 * 128 / COST_BASE_PIXELS))
    assert obs.step_cost == expected_cost, f"Expected {expected_cost}, got {obs.step_cost}"
    print("PASS test_step_returns_correct_patch")


def test_history_recorded():
    path = make_test_image(512, 512)
    env = CropEnv(path, max_steps=10)
    env.reset()
    env.step(0, 0, 64, 64)
    env.step(64, 64, 64, 64)
    assert len(env.history) == 2
    assert env.history[0] == (0, 0, 64, 64)
    assert env.history[1] == (64, 64, 64, 64)
    assert env.history_with_cost[0][4] == 1
    print("PASS test_history_recorded")


def test_steps_remaining():
    path = make_test_image(1024, 1024)
    env = CropEnv(path, max_steps=7)
    env.reset()
    assert env.steps_remaining == 7
    env.step(0, 0, 512, 512)   # cost 4
    assert env.steps_remaining == 3
    env.step(0, 0, 256, 256)   # cost 1
    assert env.steps_remaining == 2
    print("PASS test_steps_remaining")


# ---------------------------------------------------------------------------
# Area cost
# ---------------------------------------------------------------------------

def test_area_cost_correct():
    path = make_test_image(1024, 1024)
    env = CropEnv(path, max_steps=50)
    env.reset()

    obs = env.step(0, 0, 256, 256)
    assert obs.step_cost == 1, f"256×256 should cost 1, got {obs.step_cost}"

    obs = env.step(0, 0, 512, 512)
    assert obs.step_cost == 4, f"512×512 should cost 4, got {obs.step_cost}"

    obs = env.step(0, 0, 64, 64)
    assert obs.step_cost == 1, f"64×64 should cost 1 (min), got {obs.step_cost}"

    print("PASS test_area_cost_correct")


def test_cost_uses_requested_size_not_clipped():
    """
    Gaming fix: cost must be computed on the REQUESTED size, not the delivered
    (clipped) size. Otherwise an agent can request a large crop near the image
    edge, get a tiny clipped patch, and pay only for the tiny clip.
    """
    path = make_test_image(1024, 1024)
    env = CropEnv(path, max_steps=50)
    env.reset()

    # Request 512×512 at (768, 768) — clips to (256×256) inside image.
    # Cost must still reflect the 512×512 request = 4, not ceil(256²/256²)=1.
    obs = env.step(768, 768, 512, 512)
    assert obs.step_cost == 4, (
        f"Cost should be 4 (requested 512×512), got {obs.step_cost}. "
        f"Delivered patch: {obs.crop.shape}"
    )
    print("PASS test_cost_uses_requested_size_not_clipped")


# ---------------------------------------------------------------------------
# Budget enforcement
# ---------------------------------------------------------------------------

def test_step_limit_raises_on_exhaustion():
    path = make_test_image(512, 512)
    env = CropEnv(path, max_steps=1)
    env.reset()
    env.step(0, 0, 256, 256)   # cost 1, budget exhausted
    try:
        env.step(0, 0, 256, 256)
        assert False, "Should have raised StepLimitExceeded"
    except StepLimitExceeded:
        pass
    print("PASS test_step_limit_raises_on_exhaustion")


def test_step_limit_raises_when_crop_exceeds_remaining():
    path = make_test_image(1024, 1024)
    env = CropEnv(path, max_steps=5)
    env.reset()
    env.step(0, 0, 256, 256)   # cost 1, remaining=4
    env.step(0, 0, 512, 512)   # cost 4, remaining=0
    try:
        env.step(0, 0, 64, 64)
        assert False, "Should have raised StepLimitExceeded"
    except StepLimitExceeded:
        pass

    # Crop that costs more than total budget raises immediately.
    env2 = CropEnv(path, max_steps=3)
    env2.reset()
    try:
        env2.step(0, 0, 512, 512)   # cost 4 > budget 3
        assert False, "Should have raised StepLimitExceeded"
    except StepLimitExceeded:
        pass
    print("PASS test_step_limit_raises_when_crop_exceeds_remaining")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_invalid_crop_raises():
    path = make_test_image()
    env = CropEnv(path, min_crop_size=64)
    env.reset()
    try:
        env.step(0, 0, 32, 32)   # below min_crop_size
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("PASS test_invalid_crop_raises")


def test_edge_crop_below_min_after_clip_raises():
    """
    Gaming fix: a crop that clips below min_crop_size after hitting the image
    edge must raise ValueError, not silently deliver a tiny patch.
    """
    path = make_test_image(1024, 1024)
    env = CropEnv(path, max_steps=10, min_crop_size=64)
    env.reset()

    # Request 256×256 at x=900: clips to w=min(256,1024-900)=124 ✓ (≥64)
    obs = env.step(900, 0, 256, 256)
    assert obs.crop.shape[1] == 124

    env.reset()
    # Request 256×256 at x=990: clips to w=min(256,1024-990)=34 < 64 → must raise
    try:
        env.step(990, 0, 256, 256)
        assert False, "Should have raised ValueError (clipped below min_crop_size)"
    except ValueError:
        pass
    print("PASS test_edge_crop_below_min_after_clip_raises")


def test_out_of_bounds_origin_raises():
    path = make_test_image(512, 512)
    env = CropEnv(path, max_steps=10)
    env.reset()
    try:
        env.step(600, 0, 64, 64)   # x >= img_w
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    try:
        env.step(-10, 0, 64, 64)   # x < 0
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("PASS test_out_of_bounds_origin_raises")


if __name__ == "__main__":
    test_reset_returns_no_thumbnail()
    test_step_returns_correct_patch()
    test_history_recorded()
    test_steps_remaining()
    test_area_cost_correct()
    test_cost_uses_requested_size_not_clipped()
    test_step_limit_raises_on_exhaustion()
    test_step_limit_raises_when_crop_exceeds_remaining()
    test_invalid_crop_raises()
    test_edge_crop_below_min_after_clip_raises()
    test_out_of_bounds_origin_raises()
    print("\nAll tests passed.")
