"""参数共享的 PPO：所有船共用同一个策略网络，各自依据本船观测独立决策。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .config import NEIGHBOR_DIM, OWN_DIM


def _mlp(sizes, out_gain):
    layers = []
    for i in range(len(sizes) - 1):
        last = i == len(sizes) - 2
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.orthogonal_(lin.weight, out_gain if last else np.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if not last:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class SetNet(nn.Module):
    """本船特征直接进主干；每艘他船先经过同一个小网络编码，再做最大/平均池化。

    对他船共享权重：学会避让「一艘船」就等于学会避让任何位置上的任何一艘，
    输出也与他船的排列顺序、数量无关。
    """

    def __init__(self, own_dim, n_neighbors, neighbor_dim, hidden, out_dim, out_gain, embed=64):
        super().__init__()
        self.own_dim, self.k, self.nd = own_dim, n_neighbors, neighbor_dim
        self.phi = _mlp([neighbor_dim + OWN_DIM, embed, embed], np.sqrt(2.0))
        self.trunk = _mlp([own_dim + 2 * embed, hidden, hidden, out_dim], out_gain)

    def forward(self, obs):
        own = obs[..., :self.own_dim]
        nb = obs[..., self.own_dim:].reshape(*obs.shape[:-1], self.k, self.nd)
        ctx = own[..., None, :OWN_DIM].expand(*nb.shape[:-1], OWN_DIM)
        h = torch.tanh(self.phi(torch.cat([nb, ctx], dim=-1)))
        mask = nb[..., :1]                                    # 存在标志
        h_max = (h * mask - (1.0 - mask)).max(dim=-2).values  # 不存在的他船记为 -1（tanh 的下界）
        h_mean = (h * mask).sum(dim=-2) / mask.sum(dim=-2).clamp(min=1.0)
        return self.trunk(torch.cat([own, h_max, h_mean], dim=-1))


class ActorCritic(nn.Module):
    def __init__(self, cfg, hidden: int = 256):
        super().__init__()
        shape = (cfg.own_dim, cfg.n_neighbors, NEIGHBOR_DIM, hidden)
        self.pi = SetNet(*shape, cfg.act_dim, 0.01)
        self.v = SetNet(*shape, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((cfg.act_dim,), -0.5))

    def dist(self, obs):
        return torch.distributions.Normal(self.pi(obs), self.log_std.exp())

    def value(self, obs):
        return self.v(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        """obs: (..., obs_dim) 的 numpy 数组。返回 numpy 的 (动作, 对数概率, 价值)。"""
        o = torch.as_tensor(obs, dtype=torch.float32)
        d = self.dist(o)
        a = d.mean if deterministic else d.sample()
        return a.numpy(), d.log_prob(a).sum(-1).numpy(), self.value(o).numpy()


def compute_gae(rew, val, done, last_val, gamma, lam):
    """广义优势估计。输入形状 (T, ...)，done 表示该步之后回合结束。"""
    adv = np.zeros_like(rew)
    last = np.zeros_like(last_val)
    for t in reversed(range(len(rew))):
        next_val = last_val if t == len(rew) - 1 else val[t + 1]
        nonterminal = 1.0 - done[t]
        delta = rew[t] + gamma * next_val * nonterminal - val[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + val


def ppo_update(model, optimizer, batch, *, epochs, minibatch, clip, vf_coef, ent_coef, max_grad_norm):
    """batch: 只含有效转移的张量字典 obs/act/logp/adv/ret。返回最后一轮的统计。"""
    n = batch["obs"].shape[0]
    stats = {}
    # 优势在整批数据上做一次标准化。不能按小批量做：最后一个小批量可能只剩 1 个样本，标准差为 NaN
    adv_all = (batch["adv"] - batch["adv"].mean()) / (batch["adv"].std() + 1e-8)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, minibatch):
            idx = perm[i:i + minibatch]
            dist = model.dist(batch["obs"][idx])
            logp = dist.log_prob(batch["act"][idx]).sum(-1)
            ratio = (logp - batch["logp"][idx]).exp()
            adv = adv_all[idx]
            pi_loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
            v_loss = 0.5 * (model.value(batch["obs"][idx]) - batch["ret"][idx]).pow(2).mean()
            entropy = dist.entropy().sum(-1).mean()
            loss = pi_loss + vf_coef * v_loss - ent_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            stats = {"pi_loss": pi_loss.item(), "v_loss": v_loss.item(), "entropy": entropy.item(),
                     "kl": (batch["logp"][idx] - logp).mean().item()}
    return stats


def save_checkpoint(path, model, cfg, extra=None):
    from dataclasses import asdict
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "extra": extra or {}}, path)


def load_checkpoint(path):
    """返回 (model, 训练时的 EnvConfig, extra)。"""
    from .config import EnvConfig
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = EnvConfig(**ckpt["cfg"])
    hidden = ckpt["model"]["pi.trunk.0.weight"].shape[0]
    model = ActorCritic(cfg, hidden)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt.get("extra", {})
