import json

import numpy as np

from shiprl import EnvConfig, ShipNavEnv, scale_world
from shiprl.baselines import straight_policy
from shiprl.env import SUCCESS
from shiprl.evaluate import run_episodes
from shiprl.replay import build_scene, export, narrate, parse_scene, record


def test_scale_world_keeps_density_and_time_budget():
    cfg = scale_world(EnvConfig(), 12000.0)
    assert cfg.world_size == 12000.0 and cfg.max_steps == 800 and cfg.max_obstacles == 24
    env = ShipNavEnv(EnvConfig(n_envs=2, n_ships=30, world_size=12000.0, max_obstacles=24), seed=1)
    obs = env.reset()
    assert obs.shape == (2, 30, env.cfg.obs_dim)
    assert (env.pos > 0).all() and (env.pos < 12000.0).all()


def test_same_seed_gives_same_scene_for_different_policies():
    cfg = EnvConfig(n_ships=5)
    scene_a, _ = record(lambda obs: straight_policy(obs, cfg), cfg, seed=3)
    scene_b, _ = record(lambda obs: np.zeros(obs.shape[:-1] + (2,)), cfg, seed=3)
    assert np.array_equal(scene_a["start"], scene_b["start"]) and np.array_equal(scene_a["obs_c"], scene_b["obs_c"])


def test_narration_matches_outcome():
    cfg = EnvConfig(n_ships=6, scenario="circle")
    scene, frames = record(lambda obs: straight_policy(obs, cfg), cfg, seed=3)
    events = narrate(scene, frames, cfg)
    assert [e["k"] for e in events] == sorted(e["k"] for e in events)
    assert events[0]["type"] == "info" and events[-1]["type"] == "info"
    final = frames[-1]["status"]
    assert sum(e["type"] == "arrive" for e in events) == int((final == SUCCESS).sum())
    crashed = {s for e in events if e["type"] == "crash" for s in e["ships"]}
    assert crashed == set(np.flatnonzero(final != SUCCESS).tolist())


def test_run_episodes_statistics_are_consistent():
    cfg = EnvConfig(n_envs=20, n_ships=4)
    stats, _, _ = run_episodes(lambda obs: straight_policy(obs, cfg), cfg, seed=0)
    total = stats["success"] + stats["ship_collision"] + stats["grounding"] + stats["timeout"]
    assert abs(total - 1.0) < 1e-9 and stats["ships"] == 80


def test_export_writes_static_page(tmp_path):
    cfg = EnvConfig()
    policies = {"straight": lambda obs: straight_policy(obs, cfg)}
    assert parse_scene("random:30:5:12") == ("random", 30, 5, 12000.0)
    scene = build_scene(policies, cfg, *parse_scene("circle:4:1"))
    assert len(scene["runs"]["straight"]["frames"][0]) == 4 * 6
    index = export({"world": 6000.0, "scenes": [scene], "benchmark": []}, str(tmp_path))
    assert index.endswith("index.html")
    for name in ("index.html", "app.js", "scene3d.js", "three.min.js", "replay-data.js"):
        assert (tmp_path / name).exists()
    text = (tmp_path / "replay-data.js").read_text(encoding="utf-8")
    data = json.loads(text[len("window.SHIPRL_REPLAY = "):].rstrip().rstrip(";"))
    assert data["scenes"][0]["title"].startswith("环形对穿")


def test_learning_curve_and_stage_scene(tmp_path):
    """两个阶段存档 -> 学习曲线 + 分阶段回放场景，并能被回放网页导出。"""
    import torch

    from shiprl.learning import curve, load_snapshots, pick_stages, stage_label, stage_scene
    from shiprl.ppo import ActorCritic, save_checkpoint

    torch.manual_seed(0)
    cfg = EnvConfig(max_steps=20)
    for steps in (0, 400_000, 2_000_000):
        save_checkpoint(str(tmp_path / f"snap_{steps:010d}.pt"), ActorCritic(cfg, hidden=16), cfg, {"steps": steps})
    snaps = load_snapshots(str(tmp_path))
    assert [s for s, _ in snaps] == [0, 400_000, 2_000_000]
    assert [s for s, _ in pick_stages(snaps, [0, 300_000])] == [0, 400_000, 2_000_000]   # 最近的存档 + 最后一个
    assert stage_label(0, False) == "还没开始学" and stage_label(2_000_000, True) == "训练结束 · 200 万步"

    points = curve(snaps, "random", 3, 6000.0, episodes=4, seed=1)
    assert [p["steps"] for p in points] == [0, 400_000, 2_000_000]
    for p in points:
        assert abs(p["success"] + p["ship_collision"] + p["grounding"] + p["timeout"] - 1.0) < 1e-3

    scene = stage_scene(pick_stages(snaps, [0]), "random:3:2")
    assert [p["key"] for p in scene["pilots"]] == ["stage0", "stage1"]
    assert set(scene["runs"]) == {"stage0", "stage1"}
    assert scene["runs"]["stage0"]["frames"][0] == scene["runs"]["stage1"]["frames"][0]   # 同一片海、同样的起点
