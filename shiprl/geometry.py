"""向量化的几何工具：角度归一化、CPA 计算、射线测距。"""

import numpy as np


def wrap(angle):
    """把角度归一化到 [-pi, pi)。"""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def cpa(dp, dv):
    """最近会遇点。

    dp: 相对位置 (..., 2)，dv: 相对速度 (..., 2)。
    返回 (dcpa, tcpa)。tcpa < 0 表示两船正在远离；此时 dcpa 取当前距离。
    """
    v2 = np.sum(dv * dv, axis=-1)
    safe = v2 > 1e-6
    tcpa = np.where(safe, -np.sum(dp * dv, axis=-1) / np.where(safe, v2, 1.0), 0.0)
    closest = dp + dv * np.maximum(tcpa, 0.0)[..., None]
    return np.linalg.norm(closest, axis=-1), tcpa


def ray_circles(origin, direction, centers, radii):
    """射线到一组圆的最近交点距离。

    origin: (..., 2)   direction: (..., R, 2) 单位向量
    centers: (..., O, 2)   radii: (..., O)
    返回 (..., R)，未命中为 inf。origin/centers 的前导维度需可广播。
    """
    m = centers[..., None, :, :] - origin[..., None, None, :]      # (..., 1, O, 2)
    tca = np.sum(m * direction[..., :, None, :], axis=-1)           # (..., R, O)
    d2 = np.sum(m * m, axis=-1) - tca * tca
    r2 = (radii * radii)[..., None, :]
    thc = np.sqrt(np.maximum(r2 - d2, 0.0))
    t = tca - thc
    hit = (d2 < r2) & (tca + thc > 0.0)
    t = np.where(hit, np.maximum(t, 0.0), np.inf)
    return t.min(axis=-1) if t.shape[-1] > 0 else np.full(t.shape[:-1], np.inf)


def ray_box(origin, direction, size):
    """从正方形 [0, size]^2 内部出发的射线到边界的距离。

    origin: (..., 2)   direction: (..., R, 2)   返回 (..., R)
    """
    p = origin[..., None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_hi = np.where(direction > 1e-9, (size - p) / direction, np.inf)
        t_lo = np.where(direction < -1e-9, (0.0 - p) / direction, np.inf)
    return np.maximum(np.minimum(t_hi, t_lo).min(axis=-1), 0.0)
