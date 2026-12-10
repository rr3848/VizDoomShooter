"""三策略对照评估：随机 / 规则 / DQN。"""
import json
import random
from pathlib import Path

import numpy as np
import torch

from shooter.config import VizConfig, SCENARIO_CFG, MODEL_DIR, RESULTS_DIR
from shooter.env import DoomEnv
from shooter.agent import DQNAgent


def run_episode(env: DoomEnv, policy: str, agent: DQNAgent | None, seed: int) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    obs = env.reset()
    steps = 0
    rule_turn = 0
    for _ in range(env.cfg.max_steps):
        if policy == "random":
            action = random.randrange(env.cfg.n_actions)
        elif policy == "rule":
            # 规则基线：周期性转向，其余时间开火
            rule_turn += 1
            if rule_turn % 6 == 0:
                action = rule_turn % 12 < 6 and 0 or 1
            else:
                action = 2
        else:
            action = agent.act(obs, eval_mode=True)
        obs, reward, done, info = env.step(action)
        steps += 1
        if done:
            break
    return {"reward": env.episode_reward(), "steps": steps,
            "health": info["health"], "ammo": info["ammo"]}


def summarize(runs):
    return {
        "avg_reward": round(float(np.mean([r["reward"] for r in runs])), 3),
        "avg_steps": round(float(np.mean([r["steps"] for r in runs])), 2),
        "avg_health": round(float(np.mean([r["health"] for r in runs])), 2),
        "avg_ammo": round(float(np.mean([r["ammo"] for r in runs])), 2),
    }


def main(episodes: int = 20):
    cfg = VizConfig()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = DoomEnv(cfg, SCENARIO_CFG, visible=False)
    agent = DQNAgent(cfg)
    agent.load(MODEL_DIR / "dqn_defend.pth")

    results = {}
    for policy in ("random", "rule", "dqn"):
        runs = [run_episode(env, policy, agent, cfg.seed + i) for i in range(episodes)]
        results[policy] = summarize(runs)
        results[policy]["runs"] = runs
        print(policy, results[policy])

    env.close()
    with open(RESULTS_DIR / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 对照表
    with open(RESULTS_DIR / "table_eval.md", "w", encoding="utf-8") as f:
        f.write("| 策略 | 平均奖励 | 平均存活回合步数 | 平均剩余血量 | 平均剩余弹药 |\n")
        f.write("| --- | --- | --- | --- | --- |\n")
        for key, label in (("random", "随机策略"), ("rule", "规则策略"), ("dqn", "DQN 策略")):
            m = results[key]
            f.write(f"| {label} | {m['avg_reward']} | {m['avg_steps']} | {m['avg_health']} | {m['avg_ammo']} |\n")

    # 对比图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Random", "Rule", "DQN"]
    rewards = [results[k]["avg_reward"] for k in ("random", "rule", "dqn")]
    plt.figure(figsize=(6, 4))
    plt.bar(labels, rewards, color=["#9aa5b1", "#7fb3a3", "#3f8f6b"])
    plt.ylabel("Avg reward"); plt.title("Policy comparison")
    for i, v in enumerate(rewards):
        plt.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig_policy_compare.png", dpi=130)
    plt.close()
    print("saved eval results")


if __name__ == "__main__":
    main()
