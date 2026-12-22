"""把一次训练的「学习过程」整理出来：失误率怎样随训练量下降，以及同一片海在各个阶段的表现。

    python -m shiprl.train --snapshots --out runs/my_run ...     # 训练时保存阶段存档
    python -m shiprl.learning --run runs/my_run --out models/learning.json

输出的 JSON 会被 `python -m shiprl.replay` 放进回放网页：
- points：每个阶段存档在同一套固定考题上的成绩（确定性策略）
- scene ：同一个场景分别由几个阶段的策略来开，供网页逐阶段回放
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import replace

from .evaluate import run_episodes
from .ppo import load_checkpoint
from .replay import build_scene, parse_scene, scene_config, scene_title

# 逐阶段回放用的训练步数（取最接近的存档），另外总会加上最后一个存档
DEFAULT_STAGES = [0, 300_000, 600_000, 1_000_000, 1_500_000, 2_500_000, 5_000_000, 12_000_000]


def load_snapshots(run_dir: str) -> list[tuple[int, str]]:
    """返回按训练步数排序的 [(步数, 路径)]。"""
    snaps = []
    for path in glob.glob(os.path.join(run_dir, "snap_*.pt")):
        snaps.append((int(os.path.basename(path)[5:-3]), path))
    if not snaps:
        raise SystemExit(f"{run_dir} 里没有阶段存档（训练时加 --snapshots）")
    return sorted(snaps)


def policy_of(path: str):
    model, cfg, _ = load_checkpoint(path)
    return (lambda obs: model.act(obs, deterministic=True)[0]), cfg


def curve(snaps, scenario: str, n_ships: int, world: float, episodes: int, seed: int) -> list[dict]:
    """每个存档在同一套考题（相同随机种子生成的海域）上的成绩。"""
    points = []
    for steps, path in snaps:
        policy, cfg = policy_of(path)
        cfg = replace(scene_config(cfg, scenario, n_ships, world), n_envs=episodes)
        stats, _, _ = run_episodes(policy, cfg, seed=seed)
        points.append({"steps": steps, **{k: round(stats[k], 4) for k in
                                          ("success", "ship_collision", "grounding", "timeout")}})
        print(f"  {steps:>11,d} 步  到达 {stats['success']:.1%}  撞船 {stats['ship_collision']:.1%}  "
              f"撞岛/出界 {stats['grounding']:.1%}  超时 {stats['timeout']:.1%}", flush=True)
    return points


def pick_stages(snaps, targets) -> list[tuple[int, str]]:
    """为每个目标步数挑最接近的存档，并保证包含最后一个。"""
    chosen = {}
    for target in targets:
        steps, path = min(snaps, key=lambda s: abs(s[0] - target))
        chosen[steps] = path
    chosen[snaps[-1][0]] = snaps[-1][1]
    return sorted(chosen.items())


def stage_label(steps: int, last: bool) -> str:
    if steps == 0:
        return "还没开始学"
    amount = f"{steps / 1e4:.0f} 万步" if steps < 1e7 else f"{steps / 1e4:,.0f} 万步"
    return ("训练结束 · " if last else "训练 ") + amount


def stage_scene(stages, spec: str) -> dict:
    """同一个场景，由各阶段的策略分别开一遍。"""
    scenario, n_ships, seed, world = parse_scene(spec)
    policies, cfg = {}, None
    for n, (steps, path) in enumerate(stages):
        policies[f"stage{n}"], cfg = policy_of(path)
    scene = build_scene(policies, cfg, scenario, n_ships, seed, world)
    scene["id"] = "learning-" + scene["id"]
    scene["title"] = "训练过程 · " + scene_title(scenario, n_ships, world)
    scene["pilots"] = []
    for n, (steps, _) in enumerate(stages):
        res = scene["runs"][f"stage{n}"]["result"]
        scene["pilots"].append({"key": f"stage{n}", "steps": steps,
                                "who": stage_label(steps, n == len(stages) - 1)})
        print(f"  阶段 {n}（{steps:,d} 步）: {res}")
    return scene


def main():
    p = argparse.ArgumentParser(description="整理训练过程：失误率曲线 + 各阶段回放")
    p.add_argument("--run", required=True, help="训练输出目录（含 snap_*.pt）")
    p.add_argument("--out", default="models/learning.json")
    p.add_argument("--scene", default="random:8:4", metavar="SCENARIO:SHIPS:SEED[:WORLD_KM]",
                   help="逐阶段回放用的场景；曲线的考题也用同样的场景类型和船数")
    p.add_argument("--episodes", type=int, default=300, help="每个存档测试的回合数")
    p.add_argument("--seed", type=int, default=24680, help="考题的随机种子")
    p.add_argument("--stage", type=int, action="append", help="要回放的阶段（训练步数），可重复")
    args = p.parse_args()

    snaps = load_snapshots(args.run)
    scenario, n_ships, _, world = parse_scene(args.scene)
    print(f"{len(snaps)} 个存档，每个测试 {args.episodes} 个回合")
    data = {
        "label": scene_title(scenario, n_ships, world),
        "episodes": args.episodes,
        "ships": args.episodes * n_ships,
        "points": curve(snaps, scenario, n_ships, world, args.episodes, args.seed),
        "scene": stage_scene(pick_stages(snaps, args.stage or DEFAULT_STAGES), args.scene),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
