"""全局配置：路径、画面尺寸、DQN 超参数。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENARIO_CFG = ROOT / "scenarios" / "defend_the_center.cfg"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"


class VizConfig:
    # 画面与观测
    frame_size = 64            # 灰度帧边长
    stack = 4                  # 堆叠帧数，体现运动方向
    n_var = 2                  # 自身状态：弹药、血量
    n_actions = 3

    # DQN 超参数（CPU 训练，网络与回放都控制得较小）
    lr = 5e-4
    gamma = 0.95
    buffer_size = 8000
    batch_size = 32
    target_sync = 400          # 同步目标网络的步数
    eps_start = 1.0
    eps_end = 0.05
    eps_decay = 18000         # 步数线性衰减
    grad_clip = 10.0
    warmup = 1000             # 预热步数，之后开始学习

    # 训练循环
    episodes = 400
    max_steps = 300
    frame_skip = 4

    seed = 20261209
