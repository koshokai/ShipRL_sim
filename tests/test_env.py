import numpy as np
import pytest

from shiprl import EnvConfig, ShipNavEnv
from shiprl.baselines import straight_policy
from shiprl.config import NEIGHBOR_DIM
from shiprl.env import COLLISION, GROUNDING, SUCCESS, TIMEOUT
from shiprl.geometry import cpa, ray_box, ray_circles, wrap


def make_env(**kw):
    """无岛屿的小环境，船的位置由测试手动摆放。"""
    kw.setdefault("n_envs", 1)
    kw.setdefault("max_obstacles", 0)
    kw.setdefault("auto_reset", False)
    env = ShipNavEnv(EnvConfig(**kw), seed=0)
    env.reset()
    return env


def place(env, i, pos, psi, goal, u=8.0):
    env.pos[0, i], env.psi[0, i], env.goal[0, i], env.u[0, i] = pos, psi, goal, u
    env.start[0, i] = pos
    env.r[0, i] = env.delta[0, i] = 0.0


def test_wrap_and_cpa():
    assert np.isclose(wrap(3 * np.pi / 2), -np.pi / 2)
    # 两船相向而行，横向错开 100 m：DCPA = 100 m，TCPA = 1000 m / 10 m/s
    dcpa, tcpa = cpa(np.array([1000.0, 100.0]), np.array([-10.0, 0.0]))
    assert np.isclose(dcpa, 100.0) and np.isclose(tcpa, 100.0)
    # 正在远离：TCPA < 0，DCPA 取当前距离
    dcpa, tcpa = cpa(np.array([300.0, 400.0]), np.array([3.0, 4.0]))
    assert tcpa < 0 and np.isclose(dcpa, 500.0)


def test_ray_casting():
    origin = np.array([[100.0, 100.0]])
    direction = np.array([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]])
    centers, radii = np.array([[[400.0, 100.0]]]), np.array([[50.0]])
    t = ray_circles(origin, direction, centers, radii)
    assert np.isclose(t[0, 0], 250.0) and np.isinf(t[0, 1]) and np.isinf(t[0, 2])
    assert np.allclose(ray_box(origin, direction, 1000.0), [[900.0, 900.0, 100.0]])


def test_shapes_and_determinism():
    cfg = EnvConfig(n_envs=3, n_ships=5)
    runs = []
    for _ in range(2):
        env = ShipNavEnv(cfg, seed=7)
        obs = env.reset()
        assert obs.shape == (3, 5, cfg.obs_dim) and obs.dtype == np.float32
        for _ in range(30):
            obs, rew, term, trunc, info = env.step(straight_policy(obs, cfg))
        assert rew.shape == term.shape == trunc.shape == info["active"].shape == (3, 5)
        runs.append((obs, rew))
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])


def test_straight_run_reaches_goal():
    env = make_env(n_ships=1)
    place(env, 0, [1000.0, 3000.0], 0.0, [3000.0, 3000.0])
    total, done = 0.0, False
    for step in range(100):
        _, rew, term, _, _ = env.step(np.array([[[0.0, 1.0]]]))
        total += rew[0, 0]
        if term[0, 0]:
            done = True
            break
    assert done and env.status[0, 0] == SUCCESS
    # 1850 m / 8 m/s ≈ 231 s ≈ 47 个决策步
    assert 44 <= step + 1 <= 49
    assert total > env.cfg.r_goal


def test_turn_direction_and_rate():
    env = make_env(n_ships=1)
    place(env, 0, [3000.0, 3000.0], 0.0, [5000.0, 3000.0])
    for _ in range(12):
        env.step(np.array([[[1.0, 1.0]]]))      # 左满舵
    assert env.psi[0, 0] > 0.5                  # 航向逆时针增大 = 向左转
    assert np.isclose(env.r[0, 0], env.cfg.r_max, rtol=0.05)
    assert np.isclose(env.delta[0, 0], env.cfg.rudder_max)


def test_head_on_collision_removes_both_ships():
    env = make_env(n_ships=2)
    place(env, 0, [2000.0, 3000.0], 0.0, [5000.0, 3000.0])
    place(env, 1, [4000.0, 3000.0], np.pi, [1000.0, 3000.0])
    for _ in range(40):
        _, rew, term, _, info = env.step(np.array([[[0.0, 1.0], [0.0, 1.0]]]))
        if term.all():
            break
    assert (env.status[0] == COLLISION).all() and not env.alive.any()
    assert (rew[0] < -env.cfg.r_collision + 1.0).all()   # 碰撞惩罚远大于单步的其他奖励
    assert "episode" in info
    # 回合结束后的转移全部标记为无效
    _, rew, _, _, info = env.step(np.zeros((1, 2, 2)))
    assert not info["active"].any() and (rew == 0).all() and "episode" not in info


def test_grounding_on_island_and_boundary():
    env = make_env(n_ships=2, max_obstacles=1)
    env.obs_c[0, 0], env.obs_r[0, 0] = [3000.0, 3000.0], 300.0
    place(env, 0, [2000.0, 3000.0], 0.0, [5000.0, 3000.0])     # 驶向岛屿
    place(env, 1, [500.0, 500.0], -np.pi / 2, [500.0, 5000.0])  # 驶出南边界
    for _ in range(40):
        env.step(np.array([[[0.0, 1.0], [0.0, 1.0]]]))
    assert (env.status[0] == GROUNDING).all()
    assert env.pos[0, 0, 0] < 3000.0 - 300.0  # 停在岸线外侧


def test_lidar_and_neighbor_observation():
    env = make_env(n_ships=2, max_obstacles=1)
    env.obs_c[0, 0], env.obs_r[0, 0] = [3000.0, 3000.0], 200.0
    place(env, 0, [2000.0, 3000.0], 0.0, [5000.0, 3000.0])
    place(env, 1, [2000.0, 4000.0], 0.0, [5000.0, 4000.0])     # 在 0 号船正左舷 1000 m，同向同速
    obs = env._get_obs()[0, 0]
    cfg = env.cfg
    assert np.isclose(obs[6], 800.0 / cfg.lidar_range)          # 船首射线打到岛屿
    assert np.isclose(obs[6 + cfg.n_rays // 2], 1.0)            # 船尾方向 2000 m 外才是边界 -> 量程上限
    nb = obs[cfg.own_dim:cfg.own_dim + NEIGHBOR_DIM]
    assert nb[0] == 1.0
    assert np.isclose(nb[1], 0.0, atol=1e-6) and np.isclose(nb[2], 1000.0 / cfg.sensor_range)
    assert np.allclose(nb[3:5], 0.0, atol=1e-6)                 # 相对速度为零
    assert np.isclose(nb[5], 0.0, atol=1e-6)                    # 相距 1000 m -> 接近程度为 0
    assert np.isclose(nb[6], 0.0, atol=1e-6) and np.isclose(nb[7], 1.0)   # 方位：正左舷
    assert nb[10] == 0.0                                        # 并行不接近 -> 没有碰撞危险
    assert np.allclose(obs[cfg.own_dim + NEIGHBOR_DIM:], 0.0)   # 没有第二艘他船 -> 补零


@pytest.mark.parametrize("other_side, expected", [(-1, True), (+1, False)])
def test_colregs_crossing_give_way(other_side, expected):
    """他船从右舷交叉驶来时本船是让路船；从左舷来时本船是直航船。"""
    env = make_env(n_ships=2)
    place(env, 0, [2000.0, 3000.0], 0.0, [5000.0, 3000.0])
    place(env, 1, [3000.0, 3000.0 + other_side * 1000.0], -other_side * np.pi / 2, [3000.0, 3000.0])
    roles = env._roles(env._relations())
    assert roles["give_way"][0, 0, 1] == expected and roles["stand_on"][0, 0, 1] == (not expected)
    assert roles["starboard"][0, 0, 1] == expected and roles["give_way"][0, 1, 0] == (not expected)


def test_colregs_head_on_both_turn_starboard():
    env = make_env(n_ships=2)
    place(env, 0, [2000.0, 3000.0], 0.0, [5000.0, 3000.0])
    place(env, 1, [3500.0, 3000.0], np.pi, [1000.0, 3000.0])
    roles = env._roles(env._relations())
    assert roles["head_on"][0, 0, 1] and roles["head_on"][0, 1, 0]
    assert roles["starboard"][0, 0, 1] and not roles["stand_on"][0, 0, 1]


def test_colregs_overtaking_vessel_gives_way():
    env = make_env(n_ships=2)
    place(env, 0, [2000.0, 3000.0], 0.0, [5000.0, 3000.0], u=8.0)   # 后船，较快
    place(env, 1, [2600.0, 3050.0], 0.0, [5000.0, 3050.0], u=3.0)   # 前船，较慢
    roles = env._roles(env._relations())
    assert roles["give_way"][0, 0, 1] and roles["stand_on"][0, 1, 0]
    assert not roles["starboard"][0, 0, 1]      # 追越可从任意一舷通过


def test_timeout_truncates_with_final_obs():
    env = make_env(n_ships=1, max_steps=5, auto_reset=True)
    place(env, 0, [1000.0, 3000.0], 0.0, [5000.0, 3000.0])
    for _ in range(5):
        obs, _, term, trunc, info = env.step(np.array([[[0.0, 1.0]]]))
    assert trunc[0, 0] and not term[0, 0]
    assert info["episode"]["status"][0, 0] == TIMEOUT
    assert np.abs(info["final_obs"][0, 0]).sum() > 0   # 截断时刻的真实观测
    assert env.steps[0] == 0                            # 已自动重置


def test_ppo_update_survives_single_sample_minibatch():
    """回归测试：样本数除以小批量大小余 1 时，曾因对单个样本做优势标准化而产生 NaN。"""
    import torch

    from shiprl.ppo import ActorCritic, ppo_update

    torch.manual_seed(0)
    cfg = EnvConfig(n_rays=4, n_neighbors=2)
    model = ActorCritic(cfg, hidden=16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n = 33
    batch = {"obs": torch.randn(n, cfg.obs_dim), "act": torch.randn(n, 2), "logp": torch.randn(n),
             "adv": torch.randn(n), "ret": torch.randn(n)}
    ppo_update(model, opt, batch, epochs=2, minibatch=16, clip=0.2, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_policy_ignores_neighbor_order_and_absent_slots():
    """他船编码器共享权重并做池化：调换他船顺序、或在空位里填任何数，输出都不变。"""
    import torch

    from shiprl.ppo import ActorCritic

    torch.manual_seed(0)
    cfg = EnvConfig(n_neighbors=3)
    model = ActorCritic(cfg, hidden=32)
    obs = torch.randn(5, cfg.obs_dim)
    nb = obs[:, cfg.own_dim:].reshape(5, 3, NEIGHBOR_DIM)
    nb[:, :2, 0], nb[:, 2, 0] = 1.0, 0.0                 # 前两艘存在，第三个位置为空
    swapped = obs.clone()
    sw = swapped[:, cfg.own_dim:].reshape(5, 3, NEIGHBOR_DIM)
    sw[:, 0], sw[:, 1] = nb[:, 1].clone(), nb[:, 0].clone()
    sw[:, 2, 1:] = 7.0                                   # 空位里的内容不应有影响
    assert not torch.equal(obs, swapped)
    with torch.no_grad():
        assert torch.allclose(model.pi(obs), model.pi(swapped), atol=1e-5)
        assert torch.allclose(model.value(obs), model.value(swapped), atol=1e-5)
