"""用 matplotlib 把一个回合画成航迹图（PNG）或动画（GIF）。"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

from .env import COLLISION, GROUNDING, SUCCESS

# 按固定顺序分配的分类色（每艘船一个颜色，不循环复用）
SHIP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OVERFLOW_COLOR = "#8a8a8a"
SEA, LAND, LAND_EDGE = "#eef4fa", "#d9d4c7", "#b5ae9c"
TEXT, TEXT_2 = "#191919", "#666666"


def _color(i: int) -> str:
    return SHIP_COLORS[i] if i < len(SHIP_COLORS) else OVERFLOW_COLOR


def _hull(pos, psi, length=170.0, beam=70.0):
    """船形多边形（为了看得清，比真实尺寸略大）。"""
    shape = np.array([[0.5, 0.0], [0.2, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.2, -0.5]]) * [length, beam]
    c, s = np.cos(psi), np.sin(psi)
    return shape @ np.array([[c, s], [-s, c]]) + pos


def _setup(scene, title):
    W = scene["world_size"]
    fig, ax = plt.subplots(figsize=(7.2, 7.6), dpi=100)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.12)
    ax.set_facecolor(SEA)
    ax.set_xlim(0, W)
    ax.set_ylim(0, W)
    ax.set_aspect("equal")
    ticks = np.arange(0, W + 1, 1000)
    ax.set_xticks(ticks, [f"{t / 1000:g}" for t in ticks])
    ax.set_yticks(ticks, [f"{t / 1000:g}" for t in ticks])
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.set_xlabel("East [km]", color=TEXT_2, fontsize=9)
    ax.set_ylabel("North [km]", color=TEXT_2, fontsize=9)
    ax.grid(color="#ffffff", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(LAND_EDGE)
    for ctr, rad in zip(scene["obs_c"], scene["obs_r"]):
        ax.add_patch(Circle(ctr, rad, facecolor=LAND, edgecolor=LAND_EDGE, linewidth=1.0, zorder=2))
    for i, (s, g) in enumerate(zip(scene["start"], scene["goal"])):
        col = _color(i)
        ax.plot(*s, marker="o", ms=5, mfc="white", mec=col, mew=1.5, zorder=3)
        ax.add_patch(Circle(g, scene["goal_radius"], facecolor="none", edgecolor=col,
                            linewidth=1.6, linestyle=(0, (3, 2)), zorder=3))
        ax.text(g[0], g[1], str(i + 1), color=TEXT, fontsize=8, ha="center", va="center", zorder=4)
    handles = [
        Line2D([], [], marker="o", ls="", mfc="white", mec=TEXT_2, mew=1.5, ms=5, label="start"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=TEXT_2, mew=1.4, ms=10, label="goal (numbered)"),
        Line2D([], [], marker="X", ls="", mfc="#d03b3b", mec="white", ms=9, label="collision / grounding"),
        Line2D([], [], marker="o", ls="", mfc=LAND, mec=LAND_EDGE, ms=10, label="island"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8,
               labelcolor=TEXT_2, handletextpad=0.3, columnspacing=1.4)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    return fig, ax


def _status_text(frame) -> str:
    st = frame["status"]
    return (f"t = {frame['t']:5.0f} s    arrived {int((st == SUCCESS).sum())}/{len(st)}"
            f"    lost {int(((st == COLLISION) | (st == GROUNDING)).sum())}")


def _draw_ships(ax, frames, k):
    """画出第 k 帧时的航迹与船体，返回新建的 artist 列表。"""
    artists = []
    frame = frames[k]
    track = np.stack([f["pos"] for f in frames[:k + 1]])
    for i in range(track.shape[1]):
        col = _color(i)
        artists += ax.plot(track[:, i, 0], track[:, i, 1], color=col, linewidth=2.0,
                           solid_capstyle="round", zorder=5)
        pos, status = frame["pos"][i], frame["status"][i]
        if status in (COLLISION, GROUNDING):
            artists += ax.plot(*pos, marker="X", ms=11, mfc="#d03b3b", mec="white", mew=1.2, zorder=8)
        elif status != SUCCESS:
            hull = Polygon(_hull(pos, frame["psi"][i]), closed=True, facecolor=col,
                           edgecolor="white", linewidth=1.2, zorder=7)
            ax.add_patch(hull)
            artists.append(hull)
            artists.append(ax.text(pos[0] + 110, pos[1] + 110, str(i + 1), color=TEXT, fontsize=8,
                                   fontweight="bold", zorder=9))
    return artists


def save_png(scene, frames, path, title="ShipRL"):
    fig, ax = _setup(scene, title)
    _draw_ships(ax, frames, len(frames) - 1)
    ax.text(0.99, 1.012, _status_text(frames[-1]), transform=ax.transAxes, ha="right",
            color=TEXT_2, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def save_gif(scene, frames, path, title="ShipRL", every=2, fps=15):
    fig, ax = _setup(scene, title)
    label = ax.text(0.99, 1.012, "", transform=ax.transAxes, ha="right", color=TEXT_2, fontsize=9)
    idx = list(range(0, len(frames), every))
    if idx[-1] != len(frames) - 1:
        idx.append(len(frames) - 1)
    idx += [idx[-1]] * fps  # 结尾停留 1 秒
    dynamic = []

    def update(k):
        while dynamic:
            dynamic.pop().remove()
        dynamic.extend(_draw_ships(ax, frames, k))
        label.set_text(_status_text(frames[k]))
        return dynamic + [label]

    FuncAnimation(fig, update, frames=idx, blit=False).save(path, writer=PillowWriter(fps=fps), dpi=72)
    plt.close(fig)
