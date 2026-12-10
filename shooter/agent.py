"""经验回放与 DQN 智能体。"""
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn

from shooter.dqn import CNNQNet
from shooter.config import VizConfig


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = deque(maxlen=capacity)

    def push(self, frame, var, action, reward, next_frame, next_var, done):
        self.buf.append((
            np.uint8(np.round(frame * 255)), var.astype(np.float32),
            np.int64(action), np.float32(reward),
            np.uint8(np.round(next_frame * 255)), next_var.astype(np.float32),
            np.float32(done),
        ))

    def sample(self, batch: int):
        batch = random.sample(self.buf, min(batch, len(self.buf)))
        f, v, a, r, nf, nv, d = zip(*batch)
        return (
            np.asarray(np.stack(f) / 255.0, dtype=np.float32), np.stack(v), np.array(a),
            np.stack(r), np.asarray(np.stack(nf) / 255.0, dtype=np.float32), np.stack(nv), np.array(d),
        )

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    def __init__(self, cfg: VizConfig, device: str = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.policy = CNNQNet(cfg.stack, cfg.n_var, cfg.n_actions).to(self.device)
        self.target = CNNQNet(cfg.stack, cfg.n_var, cfg.n_actions).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size)
        self.steps = 0

    def eps(self) -> float:
        frac = min(1.0, self.steps / self.cfg.eps_decay)
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def act(self, obs: dict, eval_mode: bool = False) -> int:
        if not eval_mode and random.random() < self.eps():
            return random.randrange(self.cfg.n_actions)
        f = torch.as_tensor(obs["frame"], dtype=torch.float32, device=self.device).unsqueeze(0)
        v = torch.as_tensor(obs["var"], dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.policy(f, v)
        return int(q.argmax(dim=1).item())

    def remember(self, obs, action, reward, next_obs, done):
        self.buffer.push(obs["frame"], obs["var"], action, reward,
                            next_obs["frame"], next_obs["var"], done)

    def learn(self) -> float:
        if len(self.buffer) < self.cfg.warmup:
            return 0.0
        f, v, a, r, nf, nv, d = self.buffer.sample(self.cfg.batch_size)
        f = torch.as_tensor(f, device=self.device)
        v = torch.as_tensor(v, device=self.device)
        a = torch.as_tensor(a, device=self.device)
        r = torch.as_tensor(r, device=self.device)
        nf = torch.as_tensor(nf, device=self.device)
        nv = torch.as_tensor(nv, device=self.device)
        d = torch.as_tensor(d, device=self.device)

        q = self.policy(f, v).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(nf, nv).max(dim=1).values
            target = r + self.cfg.gamma * next_q * (1.0 - d)

        loss = nn.functional.huber_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
        self.opt.step()

        self.steps += 1
        if self.steps % self.cfg.target_sync == 0:
            self.target.load_state_dict(self.policy.state_dict())
        return float(loss.item())

    def save(self, path):
        torch.save({"policy": self.policy.state_dict(), "steps": self.steps}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.target.load_state_dict(ckpt["policy"])
        self.steps = int(ckpt.get("steps", 0))
