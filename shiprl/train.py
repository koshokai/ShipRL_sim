"""训练入口：python -m shiprl.train --total-steps 6000000 --out runs/default"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import deque

import numpy as np
import torch

from .config import EnvConfig
from .env import COLLISION, GROUNDING, SUCCESS, TIMEOUT, ShipNavEnv
from .ppo import ActorCritic, compute_gae, load_checkpoint, ppo_update, save_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description="用参数共享 PPO 训练多船航路探索策略")
    p.add_argument("--out", default="runs/default", help="输出目录（模型与日志）")
    p.add_argument("--total-steps", type=int, default=6_000_000, help="总有效样本数（船·步）")
    p.add_argument("--n-envs", type=int, default=64)
    p.add_argument("--n-ships", type=int, default=4)
    p.add_argument("--max-obstacles", type=int, default=6)
    p.add_argument("--scenario", default="mixed", choices=["random", "circle", "mixed"])
    p.add_argument("--rollout", type=int, default=128, help="每次更新前每个环境采样的步数")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.001)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None, help="从已有 checkpoint 继续训练")
    p.add_argument("--snapshots", action="store_true",
                   help="训练途中按由密到疏的间隔保存阶段存档 snap_<步数>.pt，用于回看学习过程")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    cfg = EnvConfig(n_envs=args.n_envs, n_ships=args.n_ships,
                    max_obstacles=args.max_obstacles, scenario=args.scenario)
    env = ShipNavEnv(cfg, seed=args.seed)
    prior_steps = 0
    if args.resume:
        model, _, extra = load_checkpoint(args.resume)
        prior_steps = int(extra.get("steps", 0))   # 累计训练量，写回新的 checkpoint
        model.train()
    else:
        model = ActorCritic(cfg, args.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    T, E, M = args.rollout, cfg.n_envs, cfg.n_ships
    buf_obs = np.zeros((T, E, M, cfg.obs_dim), dtype=np.float32)
    buf_act = np.zeros((T, E, M, cfg.act_dim), dtype=np.float32)
    buf_logp = np.zeros((T, E, M), dtype=np.float32)
    buf_val = np.zeros((T, E, M), dtype=np.float32)
    buf_rew = np.zeros((T, E, M), dtype=np.float32)
    buf_done = np.zeros((T, E, M), dtype=np.float32)
    buf_active = np.zeros((T, E, M), dtype=bool)

    recent = deque(maxlen=2000)        # 最近结束的船的状态码
    recent_ret = deque(maxlen=2000)
    log_path = os.path.join(args.out, "progress.csv")
    log_file = open(log_path, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["steps", "success", "collision", "grounding", "timeout", "return", "entropy", "v_loss", "sps"])

    def snapshot(steps):
        save_checkpoint(os.path.join(args.out, f"snap_{steps:010d}.pt"), model, cfg, {"steps": steps})

    next_snap = 250_000
    if args.snapshots:
        snapshot(prior_steps)

    obs = env.reset()
    steps_done, update, t0 = 0, 0, time.time()
    while steps_done < args.total_steps:
        frac = 1.0 - steps_done / args.total_steps
        for group in optimizer.param_groups:
            group["lr"] = args.lr * max(frac, 0.05)

        for t in range(T):
            act, logp, val = model.act(obs)
            next_obs, rew, term, trunc, info = env.step(act)
            if trunc.any():
                # 超时不是真正的终止：用截断时刻的状态价值做自举
                with torch.no_grad():
                    v_final = model.value(torch.as_tensor(info["final_obs"][trunc])).numpy()
                rew[trunc] += args.gamma * v_final
            buf_obs[t], buf_act[t], buf_logp[t], buf_val[t] = obs, act, logp, val
            buf_rew[t], buf_done[t], buf_active[t] = rew, term | trunc, info["active"]
            if "episode" in info:
                recent.extend(info["episode"]["status"].ravel().tolist())
                recent_ret.extend(info["episode"]["return"].ravel().tolist())
            obs = next_obs

        with torch.no_grad():
            last_val = model.value(torch.as_tensor(obs)).numpy()
        adv, ret = compute_gae(buf_rew, buf_val, buf_done, last_val, args.gamma, args.lam)
        mask = buf_active
        batch = {
            "obs": torch.as_tensor(buf_obs[mask]), "act": torch.as_tensor(buf_act[mask]),
            "logp": torch.as_tensor(buf_logp[mask]), "adv": torch.as_tensor(adv[mask]),
            "ret": torch.as_tensor(ret[mask]),
        }
        stats = ppo_update(model, optimizer, batch, epochs=args.epochs, minibatch=args.minibatch,
                           clip=args.clip, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
                           max_grad_norm=args.max_grad_norm)
        steps_done += int(mask.sum())
        update += 1
        if args.snapshots and steps_done >= next_snap:
            snapshot(prior_steps + steps_done)
            next_snap = max(steps_done + 250_000, int(steps_done * 1.3))   # 前期密、后期疏

        st = np.asarray(recent) if recent else np.zeros(1)
        row = [steps_done] + [float((st == k).mean()) for k in (SUCCESS, COLLISION, GROUNDING, TIMEOUT)] + [
            float(np.mean(recent_ret)) if recent_ret else 0.0, stats["entropy"], stats["v_loss"],
            steps_done / (time.time() - t0)]
        writer.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in row])
        log_file.flush()
        if update % 10 == 0 or steps_done >= args.total_steps:
            print(f"steps {steps_done:>9,d} | success {row[1]:.3f} | ship-coll {row[2]:.3f} | "
                  f"grounding {row[3]:.3f} | timeout {row[4]:.3f} | return {row[5]:7.2f} | "
                  f"entropy {row[6]:5.2f} | {row[8]:,.0f} sps", flush=True)
            save_checkpoint(os.path.join(args.out, "model.pt"), model, cfg, {"steps": prior_steps + steps_done})

    save_checkpoint(os.path.join(args.out, "model.pt"), model, cfg, {"steps": prior_steps + steps_done})
    if args.snapshots:
        snapshot(prior_steps + steps_done)
    log_file.close()
    print(f"saved {os.path.join(args.out, 'model.pt')}")


if __name__ == "__main__":
    main()
