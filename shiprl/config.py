"""环境配置。所有长度单位为米，时间为秒，角度为弧度。"""

from dataclasses import dataclass, replace

import numpy as np

NEIGHBOR_DIM = 13  # 观测中每艘他船的特征数
OWN_DIM = 6        # 观测中本船自身状态的特征数


@dataclass
class EnvConfig:
    # ---- 规模 ----
    n_envs: int = 64            # 并行环境数
    n_ships: int = 4            # 每个环境中的船舶数（全部由同一策略控制）
    min_obstacles: int = 0      # 每回合随机生成的岛屿数下限
    max_obstacles: int = 6      # 每回合随机生成的岛屿数上限
    scenario: str = "random"    # random | circle | mixed
    auto_reset: bool = True     # 回合结束后是否自动重置（评估/录制时设为 False）

    # ---- 世界与时间 ----
    world_size: float = 6000.0  # 正方形海域边长
    dt: float = 1.0             # 物理积分步长
    substeps: int = 5           # 每个决策步包含的物理步数（决策周期 = dt * substeps）
    max_steps: int = 400        # 每回合最大决策步数

    # ---- 船舶（一阶 Nomoto 操纵模型 + 一阶纵向速度响应）----
    ship_radius: float = 50.0   # 碰撞判定半径（约半个船长）
    u_min: float = 1.0          # 最低航速（保持舵效）
    u_max: float = 8.0          # 最高航速（约 15.5 节）
    surge_tau: float = 30.0     # 航速响应时间常数
    nomoto_K: float = 0.08      # 满速时的舵增益 [1/s]
    nomoto_T: float = 10.0      # 转首时间常数 [s]
    rudder_max: float = float(np.deg2rad(35.0))
    rudder_rate: float = float(np.deg2rad(5.0))  # 舵机转速 [rad/s]

    # ---- 岛屿 ----
    obstacle_r_min: float = 150.0
    obstacle_r_max: float = 450.0

    # ---- 传感器 ----
    n_rays: int = 24            # 测距射线数（探测岛屿与海域边界）
    lidar_range: float = 1500.0
    n_neighbors: int = 6        # 观测中包含的最近他船数
    sensor_range: float = 3000.0  # 他船探测距离（AIS/雷达）

    # ---- 任务 ----
    goal_radius: float = 150.0  # 到达判定半径
    goal_dist_scale: float = 6000.0  # 观测中目标距离的归一化尺度（与海域大小无关，便于换海域）
    min_route_frac: float = 0.5  # 起点到终点的最小距离（占海域边长的比例）

    # ---- 奖励 ----
    w_progress: float = 0.1     # 向目标前进（按满速一步的距离归一化）
    w_time: float = 0.01        # 每步时间惩罚
    r_goal: float = 10.0        # 到达奖励
    r_collision: float = 20.0   # 碰撞/搁浅/出界惩罚
    w_risk: float = 0.3         # 碰撞危险度（由 DCPA/TCPA 计算）的惩罚
    w_proximity: float = 0.1    # 侵入他船安全领域的惩罚
    ship_safe_dist: float = 500.0
    w_obstacle: float = 0.1     # 贴近岛屿/边界的惩罚
    obstacle_safe_dist: float = 300.0
    stand_on_risk_share: float = 0.3  # 直航船承担的危险度比例（让路船为 1）
    w_colregs: float = 0.2      # COLREGs：应右转避让时却向左转的惩罚
    w_stand_on: float = 0.05    # COLREGs：作为直航船时乱转向的惩罚
    w_smooth: float = 0.01      # 动作变化惩罚（抑制频繁打舵）

    # ---- COLREGs 会遇判定 ----
    colregs_range: float = 2000.0
    colregs_tcpa: float = 300.0
    colregs_dcpa: float = 600.0  # 预计最近距离小于此值即视为有碰撞危险

    @property
    def step_dt(self) -> float:
        return self.dt * self.substeps

    @property
    def r_max(self) -> float:
        """满速满舵时的稳态转首角速度。"""
        return self.nomoto_K * self.rudder_max

    @property
    def obs_dim(self) -> int:
        return self.own_dim + NEIGHBOR_DIM * self.n_neighbors

    @property
    def own_dim(self) -> int:
        """观测中与他船无关的部分：本船状态 + 测距射线。"""
        return OWN_DIM + self.n_rays

    @property
    def act_dim(self) -> int:
        return 2


def scale_world(cfg: EnvConfig, world_size: float) -> EnvConfig:
    """换一片更大（或更小）的海域：回合时限按边长、岛屿数量按面积等比例缩放。"""
    f = world_size / cfg.world_size
    return replace(cfg, world_size=float(world_size), max_steps=int(round(cfg.max_steps * f)),
                   min_obstacles=int(round(cfg.min_obstacles * f * f)),
                   max_obstacles=int(round(cfg.max_obstacles * f * f)))
