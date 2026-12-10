# VizDoom Shooter — 3D 第一人称射击 DQN 智能体

基于 **ViZDoom** 3D 射击环境与 **深度 Q 网络（DQN）** 的深度学习课程项目：智能体在第一人称视角的 Doom 场景中自主学习转向、瞄准与开火，抵御从四面逼近的敌人。

- 场景：`defend_the_center`（防守中心，敌人从四面逼近）
- 状态：4 帧堆叠灰度画面（64×64）+ 自身弹药 / 血量向量
- 动作：左转 / 右转 / 射击（3 个离散动作）
- 网络：两层卷积 + 全连接头，约 16.1 万参数，CPU 可训练
- 训练：400 回合，ε 从 1.0 线性衰减到 0.05，经验回放 + 目标网络
- 仓库：https://github.com/rr3848/VizDoomShooter

## 目录结构

```
VizDoomShooter/
├── shooter/
│   ├── config.py      # 路径、画面尺寸、DQN 超参数
│   ├── env.py         # ViZDoom 封装：预处理、帧堆叠、变量归一化
│   ├── dqn.py         # CNN 价值网络
│   └── agent.py       # 经验回放与 DQN 智能体
├── scenarios/         # 场景配置与 wad 资源
├── train.py           # 训练入口
├── evaluate.py        # 随机 / 规则 / DQN 三策略对照评估
├── demo.py            # 窗口演示并录制视频
├── tests/smoke.py      # 冒烟测试
├── models/            # 训练权重（dqn_defend.pth）
├── results/           # 日志、图表、评估结果、演示视频
└── requirements.txt
```

## 环境安装

```bash
pip install -r requirements.txt
```

- Python 3.12，PyTorch CPU 版本即可训练；ViZDoom 1.3.3。
- Windows 下若路径含中文导致场景加载失败，`env.py` 会自动把场景文件拷贝到 `%LOCALAPPDATA%\vzdoom_shooter\scenarios` 的 ASCII 路径再加载。

## 运行命令

现场展示可直接用浏览器打开 `showcase.html`，页面内嵌演示视频、训练曲线与三策略对照表；实时对战运行下面的命令。

```bash
# 训练（CPU 约 20–30 分钟，可加 --episodes 20 先快速验证）
python train.py

# 三策略对照评估（默认每策略 20 回合）
python evaluate.py

# 可见窗口演示；加 --headless 可无头录制 results/demo.mp4
python demo.py --headless --episodes 3 --fps 12

# 冒烟测试：环境重置 / 步进、推理 / 学习各跑 20 步
python tests/smoke.py
```

## 实验结果

### 训练曲线

400 回合训练后，50 回合滑动平均奖励从初期约 2.0 提升到 9.06，最佳 50 回合平均奖励 9.12；训练曲线见 `results/fig_train_curve.png`。

| 指标 | 数值 |
| --- | --- |
| 训练回合数 | 400 |
| 网络参数量 | 160,563 |
| 最佳 50 回合平均奖励 | 9.12 |
| 末段 50 回合平均奖励 | 9.06 |
| 学习率 / 折扣因子 | 5e-4 / 0.95 |
| 回放容量 / 批大小 | 8000 / 32 |
| 目标网络同步步数 | 400 |

### 三策略对照（每策略 20 回合）

| 策略 | 平均奖励 | 平均存活步数 | 平均剩余血量 | 平均剩余弹药 |
| --- | --- | --- | --- | --- |
| 随机策略 | 0.95 | 95.20 | 10.80 | 9.05 |
| 规则策略 | 1.20 | 80.95 | 15.40 | 5.80 |
| DQN 策略 | 5.75 | 128.85 | 17.70 | 6.70 |

DQN 平均奖励约为规则策略的 4.8 倍、随机策略的 6.1 倍，存活步数也明显更长；对照柱状图见 `results/fig_policy_compare.png`，逐回合明细见 `results/eval_summary.json`。

### 演示视频

`results/demo.mp4` 为训练后模型在防守场景中的三段实战录屏（12 fps），三段回合奖励分别为 4、8、9。

## 方法说明

1. **观测预处理**：320×240 彩色画面转灰度，缩放至 64×64，连续 4 帧堆叠以体现转向与运动方向；弹药、血量归一化后作为辅助向量输入。
2. **价值网络**：两层卷积提取画面特征，与自身变量拼接后经 128 维全连接层输出 3 个动作的 Q 值。
3. **DQN 训练**：ε-贪心探索，经验回放打破样本相关性；目标网络周期同步，Huber 损失 + 梯度裁剪稳定训练；回合结束不计算后续价值。
4. **基线对照**：随机策略与固定周期转向 + 开火的规则策略作为对照，评估奖励、存活步数、剩余血量与弹药。

## 复现要点

- 随机种子固定为 `20261209`（见 `shooter/config.py`）。
- 权重保存在 `models/dqn_defend.pth`，评估与 Demo 直接加载该文件，无需重新训练。
- 报告与源码说明见 `docs/` 目录。
- 在线仓库：https://github.com/rr3848/VizDoomShooter ，可直接 `git clone` 后按上述命令复现。
