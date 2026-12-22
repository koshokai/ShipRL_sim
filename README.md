# ShipRL_sim

多艘船在同一片海域里**各自寻找航路、互相避让**的强化学习模拟器。

每艘船有自己的起点和终点，途中要绕开岛屿、避开其他船。没有全局路径规划器：
所有船共用同一个策略网络（参数共享 PPO），各自只根据本船的观测决定舵角和航速。

- NumPy 向量化环境，单机 CPU 上约 6 万 船·步/秒
- 带惯性的船舶操纵模型（一阶 Nomoto 转首 + 舵机限速 + 纵向速度响应）
- 测距射线感知岛屿，DCPA/TCPA 感知他船，奖励中包含简化的 COLREGs 约束
- 自带 PPO 训练、评估、航迹图 / GIF，以及**面向普通人的 3D 交互式回放网页**
- 训练途中自动存档，可以画出**失误率随训练量下降的学习曲线**，并回放 AI 在各个训练阶段的表现
- 策略与船数、海域大小无关：用 8 艘船训练，可直接放到 30 艘船、12 km 的海域里跑

## 安装

```bash
pip install -e ".[dev]"
```

## 快速开始

仓库里带了一个训练好的模型 `models/ppo_default.pt`，可以直接看效果：

```bash
# 导出交互式回放网页（replay/index.html，浏览器直接打开）
python -m shiprl.replay --model models/ppo_default.pt --out replay

# 统计 500 个随机场景的成绩
python -m shiprl.evaluate --model models/ppo_default.pt --episodes 500

# 换一种场景 / 船数 / 海域大小（策略对这些没有硬编码，可直接泛化）
python -m shiprl.evaluate --scenario circle --n-ships 6 --gif circle.gif
python -m shiprl.evaluate --scenario random --n-ships 30 --world-km 12 --episodes 50

# 对照：不避让、直奔目标的基线
python -m shiprl.evaluate --policy straight --episodes 500
```

自己训练：

```bash
python -m shiprl.train --n-ships 8 --n-envs 64 --total-steps 40000000 --snapshots --out runs/my_run
python -m shiprl.evaluate --model runs/my_run/model.pt

# 把训练过程整理成学习曲线 + 分阶段回放，供回放网页使用
python -m shiprl.learning --run runs/my_run --out models/learning.json
```

4 核 CPU 上约 1 万步/秒，4000 万步约需 1 小时（300 万步、约 5 分钟时到达率就能超过 95%）。
训练曲线写在 `runs/<name>/progress.csv`；加 `--snapshots` 会按前密后疏的间隔保存阶段存档 `snap_<步数>.pt`。

## 回放网页

`python -m shiprl.replay` 会生成一个不依赖服务器的静态网页，专门给不熟悉航海和强化学习的人看：

- **训练动画**（打开网页默认播放）：通栏的大画面里，同一片海由练到不同程度的 AI 依次来开；
  浮在画面右上角的「损失」面板（出事的船占比）同步往下走。每个阶段开头在画面中央打出
  「阶段 n · 已训练多少步」，结尾打出「几艘到达」，播到最后全部到达，然后从头循环
- **3D 实景**：带波浪、反光和浪花的海面，起伏的小岛和灯塔，集装箱船 / 油轮 / 散货船三种船模，
  目的地是一道同色光柱。船身后只留一小段渐隐的航迹；安全圈和连线只在需要留意别的船时才出现；
  到达时目的地扩散一圈光环，出事时是红色的冲击环。全景镜头会缓慢摆动；拖动可旋转视角，滚轮缩放，
  点某艘船镜头会跟着它走。「自动镜头」会在解说里出现避让、到达、碰撞时飞到当事的船旁边。
  页面浅色主题是白天，深色主题是夜晚（船上亮起航行灯，灯塔开始扫光）
- **全屏**按钮：画面铺满整个屏幕，损失面板和解说留在画面里，适合投屏演示
- **中文 / 日本語 / English** 三种语言一键切换（包括自动生成的实况解说）
- **平面海图**：可一键切换的俯视 2D 视图
- 同一场景下一键对比「未训练的直航」和「训练后的 AI」
- 其余内容默认收起，点「展开」查看：每艘船的状态卡片、实况解说（点击可跳转）、
  完整的损失曲线（按撞船 / 撞岛 / 超时分色，可悬停看数值、放大、看数据表，点阶段圆点可跳到对应回放）、
  大量随机场景的整体到达率、说明和图例

用 `--scene 场景:船数:随机种子[:海域边长km]` 指定要导出的场景，可重复多次，例如
`--scene random:30:5:12 --scene circle:8:3`。

3D 渲染使用 [three.js](https://threejs.org) r128（MIT 许可，已随仓库放在 `shiprl/viewer/three.min.js`），
水面、天空、船和岛全部是程序化生成的，没有外部贴图或模型，离线也能打开。

## 环境说明

坐标：x 向东、y 向北，航向角自 x 轴逆时针为正，所以**正的舵令 = 向左转**。
默认海域 6 km × 6 km，决策周期 5 s，每回合最多 400 步。

**动作**（每船 2 维，范围 [-1, 1]）

| 维度 | 含义 |
|---|---|
| 0 | 舵令：+1 左满舵，-1 右满舵（舵角 ±35°，舵机 5°/s） |
| 1 | 车令：-1 最低航速 1 m/s，+1 最高航速 8 m/s |

**观测**（每船 108 维，全部在本船坐标系下并归一化）

| 内容 | 维数 |
|---|---|
| 目标距离、目标方位 (cos, sin)、航速、转首角速度、舵角 | 6 |
| 24 条测距射线（岛屿与海域边界，量程 1500 m） | 24 |
| 最近 6 艘他船 ×（存在标志、相对位置、相对速度、接近程度、方位、DCPA 危险程度、TCPA、碰撞危险度、本船是让路船、本船是直航船） | 78 |

距离和 DCPA 以「越危险越接近 1」的形式给出，近处分辨率更高。

**策略网络**（`shiprl/ppo.py`）：本船状态和测距射线直接进主干；每艘他船先经过同一个小网络编码，
再做最大 / 平均池化。对他船共享权重，所以学会避让一艘船就等于学会避让任何一艘，
输出与他船的排列顺序、数量无关。早期版本把他船特征直接拼接后送进 MLP，同样的训练量下失误多得多。

**奖励**（权重都在 `shiprl/config.py` 的 `EnvConfig` 里）

| 项 | 作用 |
|---|---|
| 前进量 | 每步向目标靠近的距离 |
| 到达 +10 / 碰撞、搁浅、出界 -20 | 终局奖惩 |
| 碰撞危险度 | 由 DCPA、TCPA 计算的稠密惩罚，鼓励提前避让；让路船承担全部，直航船只承担 30% |
| 安全领域 | 与他船距离小于 500 m 时的惩罚 |
| 贴岸 | 离岛屿或边界太近的惩罚 |
| COLREGs | 对遇或交叉让路时向左转受罚；作为直航船时乱转向受罚 |
| 时间、动作平滑 | 抑制绕远和频繁打舵 |

**回合结束**：船到达终点、发生碰撞或超时后退出本回合；所有船都退出后环境自动重置。
`info["active"]` 标记哪些转移有效，超时属于截断（训练时用 `info["final_obs"]` 做价值自举）。

**场景**（`--scenario`）

- `random`：随机起终点 + 0~6 个随机岛屿
- `circle`：各船均布在圆周上，终点在对面，所有航线在中心交汇
- `mixed`：训练默认，上面两种按 7:3 混合

## 直接使用环境

```python
import numpy as np
from shiprl import EnvConfig, ShipNavEnv

env = ShipNavEnv(EnvConfig(n_envs=8, n_ships=4), seed=0)
obs = env.reset()                              # (8, 4, 66)
for _ in range(100):
    actions = np.random.uniform(-1, 1, (8, 4, 2))
    obs, reward, terminated, truncated, info = env.step(actions)
```

## 目录结构

```
shiprl/
  config.py      环境参数（船舶、传感器、奖励权重）
  env.py         向量化多船环境
  geometry.py    CPA、射线测距等几何工具
  ppo.py         策略网络与 PPO 更新
  train.py       训练入口
  evaluate.py    评估、导出 PNG / GIF
  replay.py      导出交互式回放网页与解说
  learning.py    整理学习过程（失误率曲线、分阶段回放）
  render.py      matplotlib 渲染
  baselines.py   直航基线
  viewer/        回放网页（index.html、app.js、三语文字 i18n.js、3D 渲染 scene3d.js、three.min.js）
models/          训练好的模型、学习过程数据
tests/           单元测试（pytest）
```

## 成绩

> 仓库里当前的 `models/ppo_default.pt` 和 `models/learning.json` 来自一次 4000 万步训练的**中途**
> （约 934 万步）。下表的数字是更早的 319 万步存档测得的；训练结束后会换成最终模型并统一更新。

确定性策略的评估结果，"到达率"按船统计：

| 场景 | AI 到达率 | 船船碰撞 | 搁浅/出界 | 直航基线到达率 |
|---|---|---|---|---|
| random，4 船，6 km（300 回合） | 98.2% | 0.0% | 1.8% | 74.3% |
| random，8 船，6 km（300 回合） | 97.8% | 0.3% | 1.9% | 66.0% |
| circle，8 船（200 回合） | 99.0% | 0.0% | 1.0% | 4.1% |

作为对比，上一版模型（他船特征直接拼接进 MLP、观测里危险信号不突出）训练 1900 万步后，
random 8 船的到达率是 93.0%，其中船船碰撞 5.8%。

```bash
python -m shiprl.evaluate --model models/ppo_default.pt --scenario random --n-ships 8 --episodes 300
```

## 已知局限

- 模型并不完美，做不到绝对零失误：目前剩下的失误主要是撞岛
- 避让方向不一定符合 COLREGs 的"向右转"惯例
- 岛屿是圆形，海域没有风、流、浅水效应；船舶模型是一阶近似，不是完整的 MMG 模型
- COLREGs 只做了对遇、交叉、追越的简化几何判定，没有覆盖能见度不良、狭水道等规则
- 所有船都是同一个策略；与不守规则的船、不同类型的船混行的情况没有训练过
