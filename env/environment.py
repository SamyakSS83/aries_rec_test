"""
env/environment.py

The only interface between the agent and the image.
The agent NEVER gets direct access to self._image outside of this class.

Difficulty constraints (non-negotiable):
  - No free thumbnail on reset. Agent is blind until it spends budget.
  - Step cost = ceil(requested_w * requested_h / 256²), min 1.
    Cost is computed on the REQUESTED crop size, not the delivered (clipped) size.
    Requesting a 512×512 crop near an image edge still costs 4 steps even if the
    delivered patch is smaller. This prevents cheap edge-exploit crops.
  - After clipping, the delivered patch must still be >= min_crop_size in each
    dimension. Crops that clip below min_crop_size raise ValueError.
  - Budget is checked BEFORE execution: a crop that would exceed it raises immediately.
  - Default budget: 7 steps. Default min crop: 64px.
  - Crops are corrupted with Gaussian blur + additive Gaussian noise before delivery.
    The agent cannot rely on raw pixel values — it must work with degraded signals.
    noise_std=25, blur_radius=2.0 by default. Expected noise gradient (~40px) exceeds typical texture gradients, making pure edge detection unreliable.
"""

import math
import numpy as np
from PIL import Image, ImageFilter
from dataclasses import dataclass
from typing import Optional, Tuple

# One "step unit" = one 256×256 crop equivalent.
COST_BASE_PIXELS = 256 * 256


@dataclass
class Observation:
    """What the agent receives after each crop call (or reset)."""
    crop: Optional[np.ndarray]              # (H, W, 3) uint8, or None on reset
    crop_coords: Tuple[int, int, int, int]  # (x, y, w, h) in original image space
    step_count: int                         # total step-cost consumed so far
    image_shape: Tuple[int, int]            # (H, W) of the full image
    step_cost: int                          # cost charged for this crop (0 on reset)


class StepLimitExceeded(Exception):
    pass


class CropEnv:
    """
    Wraps a single image and exposes only a crop interface to the agent.

    Cost model:
        cost = max(1, ceil(requested_w * requested_h / 256²))

    Computed on the REQUESTED dimensions before clipping. Clips to image bounds
    before delivering the patch, but rejects crops whose clipped size falls below
    min_crop_size (ValueError) — prevents requesting large near-edge crops to
    obtain sub-minimum patches.

    Args:
        image_path:    path to the full-resolution image
        max_steps:     hard budget in area-cost units (default 7)
        min_crop_size: smallest allowed crop dimension after clipping (default 64)
    """

    def __init__(
        self,
        image_path: str,
        max_steps: int = 7,
        min_crop_size: int = 64,
        noise_std: float = 25.0,
        blur_radius: float = 2.0,
    ):
        self._image = np.array(Image.open(image_path).convert("RGB"))
        self.max_steps = max_steps
        self.min_crop_size = min_crop_size
        self.noise_std = noise_std
        self.blur_radius = blur_radius
        self._step_count = 0
        self._history = []  # list of (x, y, w, h, cost) — delivered coords + cost

        h, w = self._image.shape[:2]
        self.image_shape = (h, w)

    def reset(self) -> Observation:
        """
        Reset the episode.

        Returns an Observation with crop=None. The agent knows only the canvas
        size — it must spend budget to see any pixels.
        """
        self._step_count = 0
        self._history = []

        h, w = self.image_shape
        return Observation(
            crop=None,
            crop_coords=(0, 0, w, h),
            step_count=0,
            image_shape=self.image_shape,
            step_cost=0,
        )

    def step(self, x: int, y: int, w: int, h: int) -> Observation:
        """
        Request a crop of the image at (x, y, w, h).

        Cost is computed from the REQUESTED (w, h) BEFORE clipping, so requesting
        a large crop near the image edge still costs the full price.

        Raises:
            StepLimitExceeded: if budget is already exhausted, or if this crop
                               would push total cost over max_steps.
            ValueError:        if requested origin is out of bounds, requested size
                               is below min_crop_size, or the delivered (clipped)
                               patch would be below min_crop_size.
        """
        if self._step_count >= self.max_steps:
            raise StepLimitExceeded(
                f"Budget exhausted ({self._step_count}/{self.max_steps} used)."
            )

        # Validate requested dimensions BEFORE clipping.
        self._validate_requested(x, y, w, h)

        # Cost on requested size — computed before clipping.
        crop_cost = max(1, math.ceil(w * h / COST_BASE_PIXELS))

        remaining = self.max_steps - self._step_count
        if crop_cost > remaining:
            raise StepLimitExceeded(
                f"Crop ({w}×{h}) costs {crop_cost} steps but only "
                f"{remaining} remain (budget={self.max_steps}, used={self._step_count})."
            )

        # Clip to image bounds.
        img_h, img_w = self.image_shape
        x_c = max(0, min(x, img_w - 1))
        y_c = max(0, min(y, img_h - 1))
        w_c = min(w, img_w - x_c)
        h_c = min(h, img_h - y_c)

        # Reject crops whose delivered size is below min_crop_size.
        # Prevents requesting large near-edge crops to get sub-minimum patches.
        if w_c < self.min_crop_size or h_c < self.min_crop_size:
            raise ValueError(
                f"Requested crop ({x},{y},{w},{h}) clips to {w_c}×{h_c}, "
                f"which is below min_crop_size={self.min_crop_size}px. "
                f"Move the crop origin away from the image edge."
            )

        patch = self._corrupt(self._image[y_c:y_c+h_c, x_c:x_c+w_c], x_c, y_c)
        self._step_count += crop_cost
        self._history.append((x_c, y_c, w_c, h_c, crop_cost))

        return Observation(
            crop=patch,
            crop_coords=(x_c, y_c, w_c, h_c),
            step_count=self._step_count,
            image_shape=self.image_shape,
            step_cost=crop_cost,
        )

    def _corrupt(self, patch: np.ndarray, x: int, y: int) -> np.ndarray:
        """
        Apply Gaussian blur then additive Gaussian noise. Returns uint8.
        Noise is seeded from crop origin so corruption is deterministic —
        same crop always returns same degraded patch, enabling fair eval.
        """
        pil = Image.fromarray(patch)
        pil = pil.filter(ImageFilter.GaussianBlur(radius=self.blur_radius))
        arr = np.array(pil, dtype=np.float32)
        rng = np.random.RandomState(seed=(x * 104729 + y) & 0xFFFFFFFF)
        arr += rng.normal(0.0, self.noise_std, arr.shape)
        return np.clip(arr, 0, 255).astype(np.uint8)

    def _validate_requested(self, x: int, y: int, w: int, h: int):
        """Validate requested crop before clipping."""
        img_h, img_w = self.image_shape
        if x < 0 or y < 0:
            raise ValueError(f"Crop origin ({x}, {y}) must be non-negative.")
        if x >= img_w or y >= img_h:
            raise ValueError(
                f"Crop origin ({x}, {y}) is outside the image ({img_w}×{img_h})."
            )
        if w < self.min_crop_size or h < self.min_crop_size:
            raise ValueError(
                f"Requested crop size ({w}×{h}) is below min_crop_size={self.min_crop_size}px."
            )

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def steps_remaining(self) -> int:
        return max(0, self.max_steps - self._step_count)

    @property
    def history(self):
        """List of (x, y, w, h) for all delivered crops this episode."""
        return [(x, y, w, h) for x, y, w, h, _ in self._history]

    @property
    def history_with_cost(self):
        """List of (x, y, w, h, cost) for all delivered crops this episode."""
        return list(self._history)
