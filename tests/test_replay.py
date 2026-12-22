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
