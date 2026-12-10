"""冒烟测试：环境能重置/步进，智能体能推理并学习一步。"""
from shooter.config import VizConfig, SCENARIO_CFG
from shooter.env import DoomEnv
from shooter.agent import DQNAgent


def main():
    cfg = VizConfig()
    env = DoomEnv(cfg, SCENARIO_CFG, visible=False)
    agent = DQNAgent(cfg)
    obs = env.reset()
    for _ in range(20):
        a = agent.act(obs)
        next_obs, r, done, _ = env.step(a)
        agent.remember(obs, a, r, next_obs, done)
        agent.learn()
        obs = next_obs
        if done:
            obs = env.reset()
    env.close()
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
