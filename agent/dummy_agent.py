"""
agent/dummy_agent.py

A naive grid-scan agent. Splits the image into a fixed NxN grid and crops
each cell left-to-right, top-to-bottom. Stops when the next crop would
exceed the step budget. Predicts the cell with the highest edge-detector score.

This is the baseline. Your agent should beat it.
You are not expected to modify this file, but you should understand it.

Known problems with this agent:
  - scans every cell regardless of what it sees
  - uses edge density as anomaly proxy, which is often wrong
  - grid cells may straddle the anomaly boundary
  - no zoom-in behaviour
  - on budget=10 with 1024×1024 images it cannot finish a full 4×4 scan
    (16 cells × 1 step = 16 steps) so it predicts from partial coverage
"""

import math
import numpy as np
from typing import Tuple

from env.environment import Observation, COST_BASE_PIXELS
from agent.base_agent import BaseAgent


def _edge_score(patch: np.ndarray) -> float:
    """
    Trivial edge density score using a Sobel-like approximation.
    Higher = more edges = potentially more interesting.
    """
    gray = patch.mean(axis=2).astype(np.float32)
    dx = np.abs(np.diff(gray, axis=1)).mean()
    dy = np.abs(np.diff(gray, axis=0)).mean()
    return float(dx + dy)


def _crop_cost(w: int, h: int) -> int:
    return max(1, math.ceil(w * h / COST_BASE_PIXELS))


class DummyGridAgent(BaseAgent):
    """
    Scans the image with a fixed NxN grid within the step budget.
    """

    def __init__(self, query: str, grid_size: int = 4, max_steps: int = 7):
        super().__init__(query, max_steps=max_steps)
        self.grid_size = grid_size
        self._grid_coords = []   # list of (x, y, w, h) for each grid cell
        self._scores = []        # edge score for each visited cell
        self._current_idx = 0

    def reset(self):
        super().reset()
        self._grid_coords = []
        self._scores = []
        self._current_idx = 0

    def _build_grid(self, obs: Observation):
        H, W = obs.image_shape
        n = self.grid_size
        cell_w = W // n
        cell_h = H // n
        self._grid_coords = [
            (col * cell_w, row * cell_h, cell_w, cell_h)
            for row in range(n)
            for col in range(n)
        ]

    def step(self, obs: Observation) -> Tuple[int, int, int, int]:
        if not self._grid_coords:
            self._build_grid(obs)

        if obs.step_count > 0:
            # score the crop we just received before moving on
            self._scores.append(_edge_score(obs.crop))

        coords = self._grid_coords[self._current_idx]
        self._current_idx += 1
        return coords

    def should_stop(self, obs: Observation) -> bool:
        if not self._grid_coords:
            return False

        # All cells visited.
        if self._current_idx >= len(self._grid_coords):
            if obs.step_count > 0 and len(self._scores) < self._current_idx:
                self._scores.append(_edge_score(obs.crop))
            return True

        # Next crop would exceed remaining budget — stop early.
        next_x, next_y, next_w, next_h = self._grid_coords[self._current_idx]
        cost = _crop_cost(next_w, next_h)
        remaining = self.max_steps - obs.step_count
        if cost > remaining:
            if obs.step_count > 0 and len(self._scores) < self._current_idx:
                self._scores.append(_edge_score(obs.crop))
            return True

        return False

    def predict(self) -> Tuple[int, int, int, int]:
        if not self._scores:
            H, W = self._obs_history[-1].image_shape
            return (W // 4, H // 4, W // 2, H // 2)

        best_idx = int(np.argmax(self._scores))
        return self._grid_coords[best_idx]

    def anomaly_map(self) -> np.ndarray:
        """
        Paint each visited grid cell with its edge score.
        Unvisited cells stay 0. No normalisation — raw edge scores.
        """
        if not self._obs_history:
            raise RuntimeError("anomaly_map() called before any observations.")

        H, W = self._obs_history[-1].image_shape
        amap = np.zeros((H, W), dtype=np.float32)

        # _scores[i] corresponds to _grid_coords[i] for i in range(len(_scores))
        for i, score in enumerate(self._scores):
            x, y, w, h = self._grid_coords[i]
            amap[y:y+h, x:x+w] = score

        return amap
