"""VizDoom 环境封装：画面预处理、帧堆叠、自身变量归一化。"""
import os
import shutil
from collections import deque
from pathlib import Path
import numpy as np
import vizdoom as vz
from PIL import Image

from shooter.config import VizConfig


def resolve_scenario(scenario_path) -> str:
    """VizDoom 对含中文的 Windows 路径解析不稳，拷贝到 ASCII 缓存目录再加载。"""
    scenario_path = Path(scenario_path)
    wad = scenario_path.with_suffix(".wad")
    cache = Path(os.environ.get("LOCALAPPDATA", os.getcwd())) / "vzdoom_shooter" / "scenarios"
    cache.mkdir(parents=True, exist_ok=True)
    dst_cfg = cache / scenario_path.name
    shutil.copy(scenario_path, dst_cfg)
    if wad.exists():
        shutil.copy(wad, cache / wad.name)
    return str(dst_cfg)

# 动作：左转 / 右转 / 射击（与 defend_the_center.cfg 的按钮顺序一致）
ACTIONS = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
ACTION_NAMES = ["左转", "右转", "射击"]


class DoomEnv:
    def __init__(self, cfg: VizConfig, scenario_path, visible: bool = False):
        self.cfg = cfg
        self.game = vz.DoomGame()
        self.game.load_config(resolve_scenario(scenario_path))
        self.game.set_window_visible(visible)
        self.game.set_mode(vz.Mode.PLAYER)
        self.game.init()
        self.frame_skip = cfg.frame_skip
        self._stack = deque(maxlen=cfg.stack)
        self._last_var = np.zeros(cfg.n_var, dtype=np.float32)

    # ---------- 预处理 ----------
    def _frame(self, state) -> np.ndarray:
        buf = state.screen_buffer  # (3, H, W) uint8
        gray = buf.mean(axis=0).astype(np.uint8)
        img = Image.fromarray(gray).resize((self.cfg.frame_size, self.cfg.frame_size), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0

    def _vars(self, state) -> np.ndarray:
        if state is None:
            return np.zeros(self.cfg.n_var, dtype=np.float32)
        ammo, health = state.game_variables[0], state.game_variables[1]
        return np.array([ammo / 26.0, health / 100.0], dtype=np.float32)

    def _observation(self, state):
        if state is None:
            frame = np.zeros((self.cfg.frame_size, self.cfg.frame_size), dtype=np.float32)
            var = np.zeros(self.cfg.n_var, dtype=np.float32)
        else:
            frame = self._frame(state)
            var = self._vars(state)
        self._stack.append(frame)
        frames = np.stack(list(self._stack), axis=0)  # (stack, H, W)
        return {"frame": frames, "var": var}

    # ---------- 环境接口 ----------
    def reset(self):
        self.game.new_episode()
        self._stack.clear()
        state = self.game.get_state()
        frame = self._frame(state)
        self._last_var = self._vars(state)
        for _ in range(self.cfg.stack):
            self._stack.append(frame)
        return self._observation(state)

    def step(self, action: int):
        reward = self.game.make_action(ACTIONS[action], self.frame_skip)
        done = self.game.is_episode_finished()
        state = None if done else self.game.get_state()
        obs = self._observation(state)
        if state is not None:
            self._last_var = self._vars(state)
        ammo = float(self._last_var[0] * 26.0)
        health = float(self._last_var[1] * 100.0)
        info = {"ammo": ammo, "health": health,
                "total_reward": self.game.get_total_reward()}
        return obs, float(reward), done, info

    def episode_reward(self) -> float:
        return self.game.get_total_reward()

    def close(self):
        self.game.close()
