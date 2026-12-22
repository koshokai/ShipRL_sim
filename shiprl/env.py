"""多船自主航路探索环境（NumPy 向量化，E 个并行环境 × M 艘船）。

坐标约定：x 向东、y 向北；航向角 psi 自 x 轴逆时针为正。
因此 **正的转首角速度 / 正的舵令 = 向左（左舷）转，负 = 向右（右舷）转**。

动作 (E, M, 2)，取值 [-1, 1]：
    a[0] 舵令（+1 = 左满舵，-1 = 右满舵）
    a[1] 车令（-1 = 最低航速，+1 = 最高航速）

每艘船有各自的起点与终点。船到达终点、发生碰撞（与他船 / 岛屿 / 海域边界）
或回合超时后即退出本回合（alive=False），其后的转移由 info["active"] 标记为无效。
"""

from __future__ import annotations

import numpy as np

from .config import NEIGHBOR_DIM, EnvConfig
from .geometry import cpa, ray_box, ray_circles, wrap

# 船舶状态码
ACTIVE, SUCCESS, COLLISION, GROUNDING, TIMEOUT = 0, 1, 2, 3, 4
STATUS_NAMES = {ACTIVE: "active", SUCCESS: "success", COLLISION: "collision",
                GROUNDING: "grounding", TIMEOUT: "timeout"}

_FAR = -1.0e6  # 未启用的岛屿放到远处


class ShipNavEnv:
    def __init__(self, cfg: EnvConfig | None = None, seed: int | None = None):
        self.cfg = cfg or EnvConfig()
        c = self.cfg
        if c.scenario not in ("random", "circle", "mixed"):
            raise ValueError(f"unknown scenario: {c.scenario}")
        self.rng = np.random.default_rng(seed)
        E, M, O = c.n_envs, c.n_ships, c.max_obstacles
        self.pos = np.zeros((E, M, 2))
        self.psi = np.zeros((E, M))
        self.u = np.zeros((E, M))
        self.r = np.zeros((E, M))
        self.delta = np.zeros((E, M))
        self.start = np.zeros((E, M, 2))
        self.goal = np.zeros((E, M, 2))
        self.alive = np.zeros((E, M), dtype=bool)
        self.status = np.zeros((E, M), dtype=np.int64)
        self.prev_action = np.zeros((E, M, 2))
        self.obs_c = np.full((E, O, 2), _FAR)
        self.obs_r = np.zeros((E, O))
        self.steps = np.zeros(E, dtype=np.int64)
        self.ep_return = np.zeros((E, M))
        self.path_len = np.zeros((E, M))
        self.arrive_step = np.zeros((E, M), dtype=np.int64)
        self._ray_angles = np.arange(c.n_rays) * (2.0 * np.pi / c.n_rays)
        self._eye = np.eye(M, dtype=bool)

    # ------------------------------------------------------------------ 重置
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        for e in range(self.cfg.n_envs):
            self._reset_env(e)
        return self._get_obs()

    def _reset_env(self, e: int) -> None:
        c, rng = self.cfg, self.rng
        W, M = c.world_size, c.n_ships
        scenario = c.scenario
        if scenario == "mixed":
            scenario = "circle" if rng.random() < 0.3 else "random"

        if scenario == "circle":
            # 各船均匀分布在圆周上，终点为对跖点：所有航线在中心交汇
            radius = rng.uniform(0.3, 0.42) * W
            ang = rng.uniform(0, 2 * np.pi) + (np.arange(M) + rng.uniform(-0.15, 0.15, M)) * 2 * np.pi / M
            off = radius * np.stack([np.cos(ang), np.sin(ang)], axis=-1)
            start, goal = W / 2 + off, W / 2 - off
        else:
            margin = 400.0
            start, goal = np.zeros((M, 2)), np.zeros((M, 2))
            for i in range(M):
                for attempt in range(200):
                    s = rng.uniform(margin, W - margin, 2)
                    g = rng.uniform(margin, W - margin, 2)
                    relax = attempt >= 150  # 极端拥挤时放宽间距要求，保证能生成
                    if np.linalg.norm(g - s) < c.min_route_frac * W:
                        continue
                    if i > 0 and not relax:
                        if np.linalg.norm(start[:i] - s, axis=-1).min() < 800.0:
                            continue
                        if np.linalg.norm(goal[:i] - g, axis=-1).min() < 500.0:
                            continue
                    break
                start[i], goal[i] = s, g

        to_goal = goal - start
        self.pos[e] = start
        self.start[e] = start
        self.goal[e] = goal
        self.psi[e] = wrap(np.arctan2(to_goal[:, 1], to_goal[:, 0]) + rng.uniform(-np.pi / 4, np.pi / 4, M))
        self.u[e] = rng.uniform(0.5, 1.0, M) * c.u_max
        self.r[e] = 0.0
        self.delta[e] = 0.0
        self.alive[e] = True
        self.status[e] = ACTIVE
        self.prev_action[e] = 0.0
        self.steps[e] = 0
        self.ep_return[e] = 0.0
        self.path_len[e] = 0.0
        self.arrive_step[e] = 0

        # 岛屿：与所有起点/终点保持净距，避免出生即无解
        self.obs_c[e] = _FAR
        self.obs_r[e] = 0.0
        n_obs = int(rng.integers(c.min_obstacles, c.max_obstacles + 1)) if c.max_obstacles > 0 else 0
        for k in range(n_obs):
            for _ in range(50):
                rad = rng.uniform(c.obstacle_r_min, c.obstacle_r_max)
                ctr = rng.uniform(0.0, W, 2)
                if (np.linalg.norm(start - ctr, axis=-1).min() >= rad + 400.0
                        and np.linalg.norm(goal - ctr, axis=-1).min() >= rad + 300.0):
                    self.obs_c[e, k] = ctr
                    self.obs_r[e, k] = rad
                    break

    # ------------------------------------------------------------------ 步进
    def step(self, actions: np.ndarray):
        c = self.cfg
        E, M = c.n_envs, c.n_ships
        a = np.clip(np.asarray(actions, dtype=np.float64).reshape(E, M, 2), -1.0, 1.0)
        active = self.alive.copy()
        d_prev = np.linalg.norm(self.goal - self.pos, axis=-1)

        delta_cmd = a[..., 0] * c.rudder_max
        u_cmd = c.u_min + 0.5 * (a[..., 1] + 1.0) * (c.u_max - c.u_min)
        reached = np.zeros((E, M), dtype=bool)
        hit_ship = np.zeros((E, M), dtype=bool)
        hit_land = np.zeros((E, M), dtype=bool)

        for _ in range(c.substeps):
            al = self.alive
            # 舵机限速 -> Nomoto 转首 -> 航速 -> 位置
            self.delta += al * np.clip(delta_cmd - self.delta, -c.rudder_rate * c.dt, c.rudder_rate * c.dt)
            gain = c.nomoto_K * self.u / c.u_max  # 舵效随航速降低
            self.r += al * c.dt * (gain * self.delta - self.r) / c.nomoto_T
            self.u += al * c.dt * (u_cmd - self.u) / c.surge_tau
            self.psi = np.where(al, wrap(self.psi + self.r * c.dt), self.psi)
            step_len = al * self.u * c.dt
            self.pos[..., 0] += step_len * np.cos(self.psi)
            self.pos[..., 1] += step_len * np.sin(self.psi)
            self.path_len += step_len

            # 船-船碰撞
            dist = np.linalg.norm(self.pos[:, :, None] - self.pos[:, None, :], axis=-1)
            pair = al[:, :, None] & al[:, None, :] & ~self._eye
            ship_now = ((dist < 2.0 * c.ship_radius) & pair).any(axis=-1)
            # 岛屿 / 出界
            d_obs = np.linalg.norm(self.pos[:, :, None] - self.obs_c[:, None], axis=-1)
            land_now = (d_obs < self.obs_r[:, None] + c.ship_radius).any(axis=-1)
            land_now |= ((self.pos < 0.0) | (self.pos > c.world_size)).any(axis=-1)
            land_now &= al & ~ship_now
            goal_now = al & ~ship_now & ~land_now & (
                np.linalg.norm(self.goal - self.pos, axis=-1) < c.goal_radius)

            hit_ship |= ship_now
            hit_land |= land_now
            reached |= goal_now
            self.alive = al & ~(ship_now | land_now | goal_now)

        self.steps += active.any(axis=-1)
        self.status[hit_ship] = COLLISION
        self.status[hit_land] = GROUNDING
        self.status[reached] = SUCCESS
        self.arrive_step[reached] = np.broadcast_to(self.steps[:, None], (E, M))[reached]
        collided = hit_ship | hit_land

        # ---- 奖励 ----
        d_now = np.linalg.norm(self.goal - self.pos, axis=-1)
        progress = c.w_progress * (d_prev - d_now) / (c.u_max * c.step_dt)
        reward = progress - c.w_time
        rel = self._relations()
        d_ship = np.where(rel["valid"], rel["dist"], np.inf).min(axis=-1)
        span = c.ship_safe_dist - 2.0 * c.ship_radius
        reward -= c.w_proximity * np.clip(1.0 - (d_ship - 2.0 * c.ship_radius) / span, 0.0, 1.0)
        roles = self._roles(rel)
        risk = self._risk(rel)
        turn = self.r / c.r_max   # 正 = 向左转
        reward -= c.w_risk * self._collision_risk(rel, roles)
        reward -= c.w_obstacle * np.clip(1.0 - self._clearance() / c.obstacle_safe_dist, 0.0, 1.0)
        # COLREGs：应右转避让时向左转受罚；作为直航船时乱转向受罚
        must_starboard = (risk & roles["starboard"]).any(axis=-1)
        must_hold = (risk & roles["stand_on"]).any(axis=-1) & ~must_starboard
        reward -= c.w_colregs * must_starboard * np.clip(turn, 0.0, 1.0) + c.w_stand_on * must_hold * np.abs(turn)
        reward -= c.w_smooth * np.sum((a - self.prev_action) ** 2, axis=-1)
        # 本步退出的船只结算前进量与终局奖惩，不再计过程性惩罚
        reward = np.where(self.alive, reward, progress)
        reward += c.r_goal * reached - c.r_collision * collided
        reward *= active
        self.prev_action = a
        self.ep_return += reward

        # ---- 终止 / 截断 ----
        terminated = reached | collided
        timeout = self.steps >= c.max_steps
        truncated = self.alive & timeout[:, None]
        self.status[truncated] = TIMEOUT
        self.alive &= ~truncated
        env_done = active.any(axis=-1) & ~self.alive.any(axis=-1)  # 本步刚结束的环境

        info = {"active": active}
        if truncated.any():
            # 截断时的观测，用于价值自举（此时这些船已标记为退出，需临时恢复）
            self.alive |= truncated
            info["final_obs"] = self._get_obs()
            self.alive &= ~truncated
        if env_done.any():
            ids = np.flatnonzero(env_done)
            straight = np.linalg.norm(self.goal[ids] - self.start[ids], axis=-1)
            info["episode"] = {
                "env_ids": ids,
                "status": self.status[ids].copy(),
                "return": self.ep_return[ids].copy(),
                "length": self.steps[ids].copy(),
                "arrive_time": self.arrive_step[ids] * c.step_dt,
                "path_ratio": self.path_len[ids] / np.maximum(straight, 1.0),
            }
            if c.auto_reset:
                for e in ids:
                    self._reset_env(int(e))
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ 关系与规则
    def _relations(self) -> dict:
        """所有船对 (i, j) 的相对量，形状 (E, M, M)，[e, i, j] 表示从 i 看 j。"""
        vel = self.u[..., None] * np.stack([np.cos(self.psi), np.sin(self.psi)], axis=-1)
        dp = self.pos[:, None, :, :] - self.pos[:, :, None, :]
        dv = vel[:, None, :, :] - vel[:, :, None, :]
        dcpa, tcpa = cpa(dp, dv)
        cs, sn = np.cos(self.psi)[:, :, None], np.sin(self.psi)[:, :, None]
        return {
            "valid": self.alive[:, :, None] & self.alive[:, None, :] & ~self._eye,
            "dist": np.linalg.norm(dp, axis=-1),
            "dcpa": dcpa,
            "tcpa": tcpa,
            # 本船坐标系：x 向船首，y 向左舷
            "px": cs * dp[..., 0] + sn * dp[..., 1],
            "py": -sn * dp[..., 0] + cs * dp[..., 1],
            "vx": cs * dv[..., 0] + sn * dv[..., 1],
            "vy": -sn * dv[..., 0] + cs * dv[..., 1],
        }

    def _roles(self, rel: dict) -> dict:
        """按 COLREGs 的简化几何判定每个船对 (i, j) 中 i 的角色，形状 (E, M, M)。

        - head_on（Rule 14 对遇）：双方都在对方船首 ±15° 内 -> 各自右转
        - give_way：i 是让路船。包括 i 追越 j（Rule 13），以及交叉相遇时 j 在 i 的右舷（Rule 15）
        - stand_on：i 是直航船（即 j 是让路船），应保向保速（Rule 17）
        - starboard：i 应向右避让、不得左转（对遇或交叉让路）
        """
        beta = np.arctan2(rel["py"], rel["px"])       # j 相对 i 船首的方位，左舷为正
        beta_back = np.swapaxes(beta, 1, 2)            # i 相对 j 船首的方位
        ahead, stern = np.deg2rad(15.0), np.deg2rad(112.5)
        head_on = (np.abs(beta) < ahead) & (np.abs(beta_back) < ahead)
        overtaking = (np.abs(beta_back) > stern) & (np.abs(beta) < np.pi / 2)   # i 从 j 的正横后追上来
        overtaken = np.swapaxes(overtaking, 1, 2)
        crossing = (beta < 0.0) & (beta > -stern) & ~head_on & ~overtaking & ~overtaken
        give_way = crossing | overtaking
        return {"head_on": head_on, "give_way": give_way, "stand_on": np.swapaxes(give_way, 1, 2),
                "starboard": head_on | crossing}

    def _risk(self, rel: dict) -> np.ndarray:
        """船对 (i, j) 是否存在碰撞危险：距离近、正在接近、且预计最近距离过小。"""
        c = self.cfg
        return (rel["valid"] & (rel["dist"] < c.colregs_range) & (rel["tcpa"] > 0.0)
                & (rel["tcpa"] < c.colregs_tcpa) & (rel["dcpa"] < c.colregs_dcpa))

    def _collision_risk(self, rel: dict, roles: dict) -> np.ndarray:
        """碰撞危险度 (E, M) ∈ [0, 1]：预计最近距离越小、离最近会遇时刻越近则越高。

        碰撞本身是稀疏信号；这一项让「提前转向把 DCPA 拉大」立刻得到回报。
        直航船只承担一部分，避免两船同时机动、互相抵消。
        """
        c = self.cfg
        near = np.clip(1.0 - rel["dcpa"] / c.colregs_dcpa, 0.0, 1.0)
        soon = np.clip(1.0 - rel["tcpa"] / c.colregs_tcpa, 0.0, 1.0)
        weight = np.where(roles["stand_on"], c.stand_on_risk_share, 1.0)
        return (near * soon * weight * self._risk(rel)).max(axis=-1)

    def risk_partner(self) -> np.ndarray:
        """每艘船当前最紧迫的危险他船编号 (E, M)，没有则为 -1。"""
        rel = self._relations()
        tcpa = np.where(self._risk(rel), rel["tcpa"], np.inf)
        j = tcpa.argmin(axis=-1)
        return np.where(np.isfinite(tcpa.min(axis=-1)), j, -1)

    def _clearance(self) -> np.ndarray:
        """到最近岛屿岸线或海域边界的净距 (E, M)。"""
        c = self.cfg
        d_obs = np.linalg.norm(self.pos[:, :, None] - self.obs_c[:, None], axis=-1) - self.obs_r[:, None]
        edge = np.minimum(self.pos, c.world_size - self.pos).min(axis=-1)
        if d_obs.shape[-1] > 0:
            edge = np.minimum(edge, d_obs.min(axis=-1))
        return edge - c.ship_radius

    # ------------------------------------------------------------------ 观测
    def _lidar(self) -> np.ndarray:
        c = self.cfg
        ang = self.psi[..., None] + self._ray_angles          # 第 0 条射线指向船首，逆时针排列
        direction = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
        t = ray_box(self.pos, direction, c.world_size)
        if c.max_obstacles > 0:
            t = np.minimum(t, ray_circles(self.pos, direction, self.obs_c[:, None], self.obs_r[:, None]))
        return np.minimum(t, c.lidar_range)

    def _get_obs(self) -> np.ndarray:
        """每船观测 (E, M, obs_dim)，全部在本船坐标系下并归一化。

        [0:6]   目标距离、目标方位 cos/sin、航速、转首角速度、舵角
        [6:6+R] 测距射线（岛屿 + 边界）
        其余     最近 K 艘他船，每艘 NEIGHBOR_DIM 维：
                 存在标志、相对位置 xy、相对速度 xy、
                 接近程度（1 km 内由 0 升到 1）、方位 cos/sin、
                 DCPA 危险程度、TCPA、碰撞危险度（与奖励中的定义相同，不含角色权重）、
                 本船是让路船 / 本船是直航船
        距离和 DCPA 用「越危险越接近 1」的形式给出，近处分辨率更高，网络更容易察觉危险。
        """
        c = self.cfg
        E, M, K = c.n_envs, c.n_ships, c.n_neighbors
        dg = self.goal - self.pos
        bearing = np.arctan2(dg[..., 1], dg[..., 0]) - self.psi
        own = np.stack([
            np.clip(np.linalg.norm(dg, axis=-1) / c.goal_dist_scale, 0.0, 1.5),
            np.cos(bearing), np.sin(bearing),
            self.u / c.u_max, self.r / c.r_max, self.delta / c.rudder_max,
        ], axis=-1)
        lidar = self._lidar() / c.lidar_range

        rel = self._relations()
        roles = self._roles(rel)
        visible = rel["valid"] & (rel["dist"] < c.sensor_range)
        order = np.argsort(np.where(visible, rel["dist"], np.inf), axis=-1)[..., :K]
        take = lambda x: np.take_along_axis(x, order, axis=-1)
        present = take(visible)
        dist, px, py = take(rel["dist"]), take(rel["px"]), take(rel["py"])
        dcpa, tcpa = take(rel["dcpa"]), take(rel["tcpa"])
        near = np.clip(1.0 - dcpa / c.colregs_dcpa, 0.0, 1.0)
        soon = np.clip(1.0 - tcpa / c.colregs_tcpa, 0.0, 1.0)
        safe = np.maximum(dist, 1.0)
        feats = np.stack([
            np.ones_like(dist),
            px / c.sensor_range,
            py / c.sensor_range,
            take(rel["vx"]) / (2.0 * c.u_max),
            take(rel["vy"]) / (2.0 * c.u_max),
            np.clip(1.0 - dist / 1000.0, 0.0, 1.0),
            px / safe, py / safe,
            near,
            np.clip(tcpa / c.colregs_tcpa, -1.0, 1.0),
            near * soon * take(self._risk(rel)),
            take(roles["give_way"] | roles["head_on"]).astype(np.float64),
            take(roles["stand_on"]).astype(np.float64),
        ], axis=-1) * present[..., None]
        neighbors = np.zeros((E, M, K, NEIGHBOR_DIM))
        neighbors[:, :, :feats.shape[2]] = feats

        obs = np.concatenate([own, lidar, neighbors.reshape(E, M, K * NEIGHBOR_DIM)], axis=-1)
        return (obs * self.alive[..., None]).astype(np.float32)

    # ------------------------------------------------------------------ 录制
    def snapshot(self, e: int = 0) -> dict:
        """第 e 个环境当前状态的拷贝（供渲染用）。"""
        return {
            "pos": self.pos[e].copy(), "psi": self.psi[e].copy(), "u": self.u[e].copy(),
            "r": self.r[e].copy(), "partner": self.risk_partner()[e],
            "alive": self.alive[e].copy(), "status": self.status[e].copy(),
            "t": float(self.steps[e] * self.cfg.step_dt),
        }

    def scene(self, e: int = 0) -> dict:
        """第 e 个环境的静态场景（起点、终点、岛屿）。"""
        keep = self.obs_r[e] > 0
        return {
            "world_size": self.cfg.world_size, "goal_radius": self.cfg.goal_radius,
            "start": self.start[e].copy(), "goal": self.goal[e].copy(),
            "obs_c": self.obs_c[e][keep].copy(), "obs_r": self.obs_r[e][keep].copy(),
        }
