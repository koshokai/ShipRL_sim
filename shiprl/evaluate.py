"""评估与可视化：

    python -m shiprl.evaluate --model runs/default/model.pt --episodes 500
    python -m shiprl.evaluate --model runs/default/model.pt --scenario circle --n-ships 6 --gif out.gif
    python -m shiprl.evaluate --policy straight          # 直航基线对照
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from .baselines import straight_policy
from .config import EnvConfig, scale_world
from .env import COLLISION, GROUNDING, SUCCESS, TIMEOUT, ShipNavEnv


def run_episodes(policy, cfg: EnvConfig, seed: int = 0, record_env: int | None = None):
    """并行跑完 cfg.n_envs 个回合（不自动重置）。

    policy: obs (E, M, D) -> actions (E, M, 2)
    返回 (统计字典, 场景, 帧列表)；未指定 record_env 时后两项为 None。
    """
    cfg = replace(cfg, auto_reset=False)
    env = ShipNavEnv(cfg, seed=seed)
    obs = env.reset()
    scene = env.scene(record_env) if record_env is not None else None
    frames = [env.snapshot(record_env)] if record_env is not None else None
    min_sep = np.full((cfg.n_envs, cfg.n_ships), np.inf)
    while env.alive.any():
        was_alive = env.alive[record_env].any() if record_env is not None else False
        obs, *_ = env.step(policy(obs))
        rel = env._relations()
        min_sep = np.minimum(min_sep, np.where(rel["valid"], rel["dist"], np.inf).min(axis=-1))
        if was_alive:
            frames.append(env.snapshot(record_env))

    st = env.status
    ok = st == SUCCESS
    straight = np.linalg.norm(env.goal - env.start, axis=-1)
    stats = {
        "episodes": cfg.n_envs,
        "ships": int(st.size),
        "success": float(ok.mean()),
        "ship_collision": float((st == COLLISION).mean()),
        "grounding": float((st == GROUNDING).mean()),
        "timeout": float((st == TIMEOUT).mean()),
        "all_arrived": float(ok.all(axis=-1).mean()),       # 整个回合所有船都安全到达的比例
        "path_ratio": float((env.path_len / straight)[ok].mean()) if ok.any() else float("nan"),
        "arrive_time": float((env.arrive_step * cfg.step_dt)[ok].mean()) if ok.any() else float("nan"),
        "min_separation": float(np.median(min_sep[np.isfinite(min_sep)])) if np.isfinite(min_sep).any() else float("nan"),
    }
    return stats, scene, frames


def make_policy(args):
    """返回 (策略函数, 训练时配置或默认配置)。"""
    if args.policy == "straight":
        cfg = EnvConfig()
        return (lambda obs: straight_policy(obs, cfg)), cfg
    from .ppo import load_checkpoint
    model, cfg, _ = load_checkpoint(args.model)
    return (lambda obs: model.act(obs, deterministic=not args.stochastic)[0]), cfg


def main():
    p = argparse.ArgumentParser(description="评估策略并导出航迹图/动画")
    p.add_argument("--policy", default="ppo", choices=["ppo", "straight"])
    p.add_argument("--model", default="models/ppo_default.pt")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--n-ships", type=int, default=None, help="默认与训练时相同；策略可直接用于不同船数")
    p.add_argument("--max-obstacles", type=int, default=None)
    p.add_argument("--min-obstacles", type=int, default=None)
    p.add_argument("--scenario", default=None, choices=["random", "circle", "mixed"])
    p.add_argument("--world-km", type=float, default=None, help="海域边长（公里）；回合时限和岛屿数量随之缩放")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--stochastic", action="store_true", help="按策略分布采样动作（默认取均值）")
    p.add_argument("--png", default=None, help="把第 0 个回合的航迹存成 PNG")
    p.add_argument("--gif", default=None, help="把第 0 个回合存成 GIF 动画")
    args = p.parse_args()

    policy, cfg = make_policy(args)
    overrides = {k: v for k, v in [("n_ships", args.n_ships), ("max_obstacles", args.max_obstacles),
                                   ("min_obstacles", args.min_obstacles), ("scenario", args.scenario)]
                 if v is not None}
    if args.world_km is not None:
        cfg = scale_world(cfg, args.world_km * 1000.0)
    cfg = replace(cfg, n_envs=args.episodes, **overrides)
    record = 0 if (args.png or args.gif) else None
    stats, scene, frames = run_episodes(policy, cfg, seed=args.seed, record_env=record)

    print(f"policy={args.policy}  scenario={cfg.scenario}  ships={cfg.n_ships}  "
          f"obstacles={cfg.min_obstacles}-{cfg.max_obstacles}  episodes={stats['episodes']}")
    print(f"  success        {stats['success']:.1%}   (all ships of an episode arrive: {stats['all_arrived']:.1%})")
    print(f"  ship collision {stats['ship_collision']:.1%}")
    print(f"  grounding      {stats['grounding']:.1%}")
    print(f"  timeout        {stats['timeout']:.1%}")
    print(f"  path / straight-line distance  {stats['path_ratio']:.3f}")
    print(f"  mean arrival time              {stats['arrive_time']:.0f} s")
    print(f"  median closest approach        {stats['min_separation']:.0f} m")

    if record is not None:
        from .render import save_gif, save_png
        title = f"ShipRL  {args.policy} policy, {cfg.scenario} scenario, {cfg.n_ships} ships"
        if args.png:
            save_png(scene, frames, args.png, title)
            print(f"saved {args.png}")
        if args.gif:
            save_gif(scene, frames, args.gif, title)
            print(f"saved {args.gif}")


if __name__ == "__main__":
    main()
