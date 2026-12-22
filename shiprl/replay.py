"""生成给普通人看的交互式回放网页（带中文实况解说，可对比「未训练」与「AI 训练后」）。

    python -m shiprl.replay --model models/ppo_default.pt --out replay
    python -m shiprl.replay --scene circle:6:3 --scene random:8:11 --out replay

输出目录是一个不需要服务器的静态网页，直接用浏览器打开其中的 index.html 即可。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import replace

import numpy as np

from .baselines import straight_policy
from .config import EnvConfig, scale_world
from .env import ACTIVE, COLLISION, GROUNDING, SUCCESS, TIMEOUT, ShipNavEnv
from .evaluate import run_episodes
from .geometry import ray_circles

VIEWER_DIR = os.path.join(os.path.dirname(__file__), "viewer")
SCENARIO_NAMES = {"circle": "环形对穿", "random": "随机航线", "mixed": "混合"}
DEFAULT_SCENES = ["random:30:3:12", "circle:8:7", "random:8:4"]


def record(policy, cfg: EnvConfig, seed: int):
    """用给定策略跑一个回合，返回 (场景, 帧列表)。相同 seed 得到相同的场景。"""
    _, scene, frames = run_episodes(policy, replace(cfg, n_envs=1), seed=seed, record_env=0)
    return scene, frames


def _island_ahead(pos, psi, scene) -> float:
    """船首 ±20° 扇形内到最近岛屿的距离。"""
    if len(scene["obs_r"]) == 0:
        return np.inf
    ang = psi + np.deg2rad([-20.0, -10.0, 0.0, 10.0, 20.0])
    direction = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
    return float(ray_circles(pos, direction, scene["obs_c"], scene["obs_r"]).min())


def narrate(scene, frames, cfg: EnvConfig) -> list[dict]:
    """把一个回合翻译成按时间排序的中文解说事件。

    每个事件：{"k": 帧序号, "type": info|avoid|close|arrive|crash, "ships": [编号...], "text": 中文文本,
               "code": 事件代码, "args": 参数}
    code 和 args 供网页按所选语言（中 / 日 / 英）重新生成文字；船用从 0 起的编号表示，转向用 "L" / "R"。
    """
    M = len(frames[0]["status"])
    name = lambda i: f"{i + 1}号船"
    events, last_said = [], {}

    def emit(k, kind, ships, text, code, args, key=None, cooldown=0.0):
        t = frames[k]["t"]
        if key is not None:
            if t - last_said.get(key, -1e9) < cooldown:
                return
            last_said[key] = t
        events.append({"k": k, "type": kind, "ships": [int(s) for s in ships], "text": text,
                       "code": code, "args": [a if isinstance(a, str) else int(a) for a in args]})

    emit(0, "info", [], f"{M} 艘船同时出发，各自驶向自己的目的地", "start", [M])
    for k in range(1, len(frames)):
        f, prev = frames[k], frames[k - 1]
        for i in range(M):
            st = f["status"][i]
            if st != prev["status"][i]:
                if st == SUCCESS:
                    emit(k, "arrive", [i], f"{name(i)}安全到达目的地", "arrive", [i])
                elif st == COLLISION:
                    others = [j for j in range(M) if j != i and f["status"][j] == COLLISION
                              and prev["status"][j] == ACTIVE]
                    if others:
                        j = min(others, key=lambda j: np.linalg.norm(f["pos"][j] - f["pos"][i]))
                        if i < j:
                            emit(k, "crash", [i, j], f"{name(i)}和{name(j)}相撞", "crash", [i, j])
                elif st == GROUNDING:
                    outside = ((f["pos"][i] < 0) | (f["pos"][i] > cfg.world_size)).any()
                    emit(k, "crash", [i], f"{name(i)}" + ("驶出了海域边界" if outside else "撞上了岛屿"),
                         "out" if outside else "island", [i])
                elif st == TIMEOUT:
                    emit(k, "crash", [i], f"{name(i)}没能在规定时间内到达", "timeout", [i])
                continue
            if st != ACTIVE:
                continue
            turning = abs(f["r"][i]) > 0.4 * cfg.r_max
            side, lr = ("右", "R") if f["r"][i] < 0 else ("左", "L")
            j = int(f["partner"][i])
            if j >= 0 and turning:
                emit(k, "avoid", [i, j], f"{name(i)}向{side}转，避让{name(j)}", "turn", [i, j, lr], ("avoid", i, j), 150.0)
            elif j >= 0 and f["u"][i] < 0.6 * cfg.u_max and f["u"][i] < prev["u"][i] - 0.05:
                emit(k, "avoid", [i, j], f"{name(i)}减速，让{name(j)}先通过", "slow", [i, j], ("slow", i, j), 240.0)
            elif j < 0 and turning and _island_ahead(f["pos"][i], f["psi"][i], scene) < 600.0:
                emit(k, "avoid", [i], f"{name(i)}向{side}转，绕开前方的岛屿", "round", [i, lr], ("island", i), 200.0)

    # 近距离交会：两船靠近到 400 m 以内但没有相撞，在最近的那一刻播报
    for i in range(M):
        for j in range(i + 1, M):
            dist = np.array([np.linalg.norm(f["pos"][i] - f["pos"][j]) for f in frames])
            both = np.array([f["status"][i] == ACTIVE and f["status"][j] == ACTIVE for f in frames])
            close = both & (dist < 400.0)
            k = 0
            while k < len(frames):
                if not close[k]:
                    k += 1
                    continue
                end = k
                while end + 1 < len(frames) and close[end + 1]:
                    end += 1
                collided = end + 1 < len(frames) and COLLISION in (
                    frames[end + 1]["status"][i], frames[end + 1]["status"][j])
                if not collided:
                    at = k + int(dist[k:end + 1].argmin())
                    emit(at, "close", [i, j],
                         f"{name(i)}与{name(j)}近距离交会，最近时相距约 {int(round(dist[at], -1))} 米",
                         "close", [i, j, int(round(dist[at], -1))])
                k = end + 1

    final = frames[-1]["status"]
    arrived = int((final == SUCCESS).sum())
    if arrived == M:
        emit(len(frames) - 1, "info", [], f"全部 {M} 艘船都安全到达", "allIn", [M])
    else:
        emit(len(frames) - 1, "info", [], f"航行结束：{arrived} 艘到达，{M - arrived} 艘没能到达", "end", [arrived, M - arrived])
    events.sort(key=lambda e: e["k"])
    return events


def pack_run(scene, frames, cfg: EnvConfig) -> dict:
    """把一个回合压成紧凑的整数数组：每船每帧 [x, y, 航向×100, 航速×10, 状态, 危险他船]。"""
    packed = []
    for f in frames:
        row = []
        for i in range(len(f["status"])):
            row += [int(round(f["pos"][i, 0])), int(round(f["pos"][i, 1])), int(round(f["psi"][i] * 100)),
                    int(round(f["u"][i] * 10)), int(f["status"][i]), int(f["partner"][i])]
        packed.append(row)
    final = frames[-1]["status"]
    return {
        "frames": packed,
        "events": narrate(scene, frames, cfg),
        "result": {"arrived": int((final == SUCCESS).sum()),
                   "crashed": int(((final == COLLISION) | (final == GROUNDING)).sum()),
                   "timeout": int((final == TIMEOUT).sum())},
    }


def parse_scene(spec: str) -> tuple[str, int, int, float]:
    """'场景:船数:种子[:海域边长km]' -> (scenario, n_ships, seed, world_m)。"""
    parts = spec.split(":")
    world = float(parts[3]) * 1000.0 if len(parts) > 3 else 6000.0
    return parts[0], int(parts[1]), int(parts[2]), world


def scene_config(cfg: EnvConfig, scenario: str, n_ships: int, world: float) -> EnvConfig:
    return replace(scale_world(cfg, world), scenario=scenario, n_ships=n_ships)


def build_scene(policies: dict, cfg: EnvConfig, scenario: str, n_ships: int, seed: int, world: float) -> dict:
    cfg = scene_config(cfg, scenario, n_ships, world)
    runs, scene = {}, None
    for key, policy in policies.items():
        scene, frames = record(policy, cfg, seed)
        runs[key] = pack_run(scene, frames, cfg)
    return {
        "id": f"{scenario}-{n_ships}-{seed}",
        "title": scene_title(scenario, n_ships, world),
        "world": world,
        "start": np.round(scene["start"]).astype(int).tolist(),
        "goal": np.round(scene["goal"]).astype(int).tolist(),
        "islands": [[int(round(c[0])), int(round(c[1])), int(round(r))]
                    for c, r in zip(scene["obs_c"], scene["obs_r"])],
        "runs": runs,
    }


def scene_title(scenario: str, n_ships: int, world: float) -> str:
    size = "" if world == 6000.0 else f" · {world / 1000:g} 公里海域"
    return f"{SCENARIO_NAMES[scenario]} · {n_ships} 艘船{size}"


def build_benchmark(policies: dict, cfg: EnvConfig, conditions, episodes: int) -> list[dict]:
    """在大量随机场景上统计各策略的整体成绩，避免只看挑出来的个例。"""
    rows = []
    for scenario, n_ships, world in conditions:
        # 大场景每回合船多、耗时长，回合数按船数折算，保证统计的船次大致相同
        n = max(20, int(round(episodes * min(1.0, 8.0 / n_ships))))
        row = {"label": scene_title(scenario, n_ships, world), "episodes": n,
               "scenario": scenario, "ships": n_ships, "world": world}
        for key, policy in policies.items():
            stats, _, _ = run_episodes(policy, replace(scene_config(cfg, scenario, n_ships, world), n_envs=n),
                                       seed=12345)
            row[key] = {"success": round(stats["success"], 4), "all_arrived": round(stats["all_arrived"], 4)}
        rows.append(row)
    return rows


def export(data: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(VIEWER_DIR):
        shutil.copyfile(os.path.join(VIEWER_DIR, name), os.path.join(out_dir, name))
    with open(os.path.join(out_dir, "replay-data.js"), "w", encoding="utf-8") as fh:
        fh.write("window.SHIPRL_REPLAY = ")
        json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
        fh.write(";\n")
    return os.path.join(out_dir, "index.html")


def main():
    p = argparse.ArgumentParser(description="导出交互式回放网页")
    p.add_argument("--model", default="models/ppo_default.pt")
    p.add_argument("--out", default="replay")
    p.add_argument("--scene", action="append", metavar="SCENARIO:SHIPS:SEED[:WORLD_KM]",
                   help="可重复指定，例如 circle:6:3 或 random:30:5:12（默认导出三个示例场景）")
    p.add_argument("--benchmark-episodes", type=int, default=300, help="整体成绩统计的回合数，0 表示跳过")
    p.add_argument("--learning", default="models/learning.json",
                   help="学习过程数据（python -m shiprl.learning 生成）；文件不存在则网页里不显示这一节")
    args = p.parse_args()

    from .ppo import load_checkpoint
    model, cfg, extra = load_checkpoint(args.model)
    policies = {
        "straight": lambda obs: straight_policy(obs, cfg),
        "ppo": lambda obs: model.act(obs, deterministic=True)[0],
    }
    specs = args.scene or DEFAULT_SCENES
    scenes = []
    for spec in specs:
        scenario, n_ships, seed, world = parse_scene(spec)
        scenes.append(build_scene(policies, cfg, scenario, n_ships, seed, world))
        res = {k: v["result"] for k, v in scenes[-1]["runs"].items()}
        print(f"scene {spec}: {res}")

    conditions = list(dict.fromkeys((sc, n, w) for sc, n, _, w in map(parse_scene, specs)))
    data = {
        "world": cfg.world_size, "goalRadius": cfg.goal_radius, "shipRadius": cfg.ship_radius,
        "safeDist": cfg.ship_safe_dist, "stepDt": cfg.step_dt, "uMax": cfg.u_max,
        "trainSteps": int(extra.get("steps", 0)),
        "scenes": scenes,
        "benchmark": build_benchmark(policies, cfg, conditions, args.benchmark_episodes)
        if args.benchmark_episodes > 0 else [],
    }
    if args.learning and os.path.exists(args.learning):
        with open(args.learning, encoding="utf-8") as fh:
            learning = json.load(fh)
        scenes.insert(0, learning.pop("scene"))       # 训练过程放在最前面：打开网页先看到的就是训练动画
        learning["sceneId"] = scenes[0]["id"]
        data["learning"] = learning
    print(f"saved {export(data, args.out)}")


if __name__ == "__main__":
    main()
