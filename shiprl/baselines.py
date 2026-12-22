"""不需要训练的基线策略，用于对照和环境自检。"""

import numpy as np

from .config import EnvConfig


def straight_policy(obs: np.ndarray, cfg: EnvConfig) -> np.ndarray:
    """无视一切障碍，全速直奔目标（对目标方位做比例控制）。"""
    bearing = np.arctan2(obs[..., 2], obs[..., 1])  # 目标相对船首的方位，左为正
    rudder = np.clip(2.0 * bearing, -1.0, 1.0)
    return np.stack([rudder, np.ones_like(rudder)], axis=-1)
