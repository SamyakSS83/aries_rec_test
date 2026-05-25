"""
agent/base_agent.py

All agents must subclass BaseAgent and implement the four methods below.
Do not modify this file.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np

from env.environment import Observation


class BaseAgent(ABC):
    """
    Abstract base for all search agents.

    The agent interacts with a CropEnv through a simple loop:
        obs = env.reset()
        agent.observe(obs)
        while not agent.should_stop(obs):
            x, y, w, h = agent.step(obs)
            obs = env.step(x, y, w, h)
            agent.observe(obs)
        bbox = agent.predict()
        amap  = agent.anomaly_map()

    Implement step(), should_stop(), predict(), and anomaly_map().
    """

    def __init__(self, query: str, max_steps: int = 7):
        """
        Args:
            query:     natural language description of what to find
            max_steps: total step budget (same value passed to CropEnv).
                       Use to avoid requesting crops that would exceed budget.
        """
        self.query = query
        self.max_steps = max_steps
        self._obs_history = []

    def observe(self, obs: Observation):
        """Called automatically by the runner after each step. Do not override."""
        self._obs_history.append(obs)

    @abstractmethod
    def step(self, obs: Observation) -> Tuple[int, int, int, int]:
        """
        Given the latest observation, decide where to crop next.

        Returns:
            (x, y, w, h) in original image pixel coordinates
        """
        ...

    @abstractmethod
    def should_stop(self, obs: Observation) -> bool:
        """
        Decide whether to stop and emit a final prediction.

        Called before each step. Return True to stop; False to keep searching.
        """
        ...

    @abstractmethod
    def predict(self) -> Tuple[int, int, int, int]:
        """
        Return the final predicted bounding box (x, y, w, h).

        Called once, after should_stop() returns True.
        """
        ...

    @abstractmethod
    def anomaly_map(self) -> np.ndarray:
        """
        Return a float32 (H, W) anomaly score map over the full image.

        Each pixel value is a non-negative anomaly score. Higher = more
        likely anomalous. The map is used by the official MVTec evaluator
        to compute AU-PRO (pixel-level localisation) and AU-ROC.

        Rules:
          - Shape must be (H, W) matching the original image dimensions.
          - dtype float32.
          - Scores need not be normalised — only their relative order matters.
          - Unvisited regions should have score 0.0.
          - The map must be deterministic given the crop history.

        A good agent accumulates evidence per pixel across all crops taken.
        A region visited multiple times with high anomaly scores should have
        a higher value than a region glanced at once.
        """
        ...

    def reset(self):
        """Reset internal state between episodes."""
        self._obs_history = []

    @property
    def steps_remaining(self) -> int:
        """Remaining budget based on the last observation's step_count."""
        if not self._obs_history:
            return self.max_steps
        return max(0, self.max_steps - self._obs_history[-1].step_count)
