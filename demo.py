"""可播放 Demo：DQN 在防守场景中对战，并录制演示视频。"""
import argparse
import os
import numpy as np
import imageio

from shooter.config import VizConfig, SCENARIO_CFG, MODEL_DIR, RESULTS_DIR
from shooter.env import DoomEnv
from shooter.agent import DQNAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ai", action="store_true", help="用随机策略演示")
    ap.add_argument("--headless", action="store_true", help="无头录制（不弹出窗口）")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()

    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    cfg = VizConfig()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = DoomEnv(cfg, SCENARIO_CFG, visible=not args.headless)
    agent = DQNAgent(cfg)
    if not args.no_ai:
        agent.load(MODEL_DIR / "dqn_defend.pth")

    frames = []
    for ep in range(args.episodes):
        obs = env.reset()
        while True:
            action = 2 if args.no_ai else agent.act(obs, eval_mode=True)
            obs, reward, done, info = env.step(action)
            state = env.game.get_state()
            buf = state.screen_buffer if state is not None else None
            if buf is not None:
                frames.append(np.transpose(buf, (1, 2, 0)))
            if done:
                break
        print(f"episode {ep + 1} reward {env.episode_reward():.2f}")

    env.close()
    out = RESULTS_DIR / "demo.mp4"
    imageio.mimsave(str(out), frames, fps=args.fps, quality=8)
    print("saved", out)


if __name__ == "__main__":
    main()
