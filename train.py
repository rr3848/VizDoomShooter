"""训练入口：DQN 在 defend_the_center 场景中学习射击防守。"""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shooter.config import VizConfig, SCENARIO_CFG, MODEL_DIR, RESULTS_DIR
from shooter.env import DoomEnv
from shooter.agent import DQNAgent


def main(episodes: int | None = None):
    cfg = VizConfig()
    if episodes is not None:
        cfg.episodes = episodes
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    env = DoomEnv(cfg, SCENARIO_CFG, visible=False)
    agent = DQNAgent(cfg)

    log_path = RESULTS_DIR / "train_log.csv"
    rows = []
    best_avg = -1e9

    for ep in range(1, cfg.episodes + 1):
        obs = env.reset()
        ep_reward = 0.0
        ep_steps = 0
        ep_loss = 0.0
        for _ in range(cfg.max_steps):
            action = agent.act(obs)
            next_obs, reward, done, info = env.step(action)
            agent.remember(obs, action, reward, next_obs, done)
            loss = agent.learn()
            obs = next_obs
            ep_reward += reward
            ep_steps += 1
            ep_loss += loss
            if done:
                break

        rows.append([ep, round(ep_reward, 3), ep_steps, round(ep_loss / max(1, ep_steps), 5),
                     round(agent.eps(), 4)])
        avg = np.mean([r[1] for r in rows[-50:]])
        if avg > best_avg:
            best_avg = avg
            agent.save(MODEL_DIR / "dqn_defend.pth")

        if ep % 20 == 0 or ep == 1:
            print(f"ep {ep:4d} reward {ep_reward:6.2f} steps {ep_steps:3d} "
                  f"avg50 {avg:6.2f} eps {agent.eps():.3f}")

    env.close()

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode", "reward", "steps", "loss", "epsilon"])
        w.writerows(rows)

    # 训练曲线
    rewards = [r[1] for r in rows]
    window = min(50, len(rewards))
    smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, alpha=0.3, label="per episode")
    plt.plot(range(window - 1, len(rewards)), smooth, label=f"{window}-ep avg")
    plt.xlabel("Episode"); plt.ylabel("Reward"); plt.title("DQN training curve")
    plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig_train_curve.png", dpi=130)
    plt.close()

    meta = {"episodes": cfg.episodes, "best_avg50_reward": round(float(best_avg), 3),
            "final_avg50": round(float(np.mean(rewards[-50:])), 3),
            "parameters": sum(p.numel() for p in agent.policy.parameters())}
    with open(RESULTS_DIR / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("saved", MODEL_DIR / "dqn_defend.pth")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=None)
    main(ap.parse_args().episodes)
