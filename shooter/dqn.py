"""DQN 价值网络：卷积看画面，全连接接入自身变量。"""
import torch
import torch.nn as nn


class CNNQNet(nn.Module):
    def __init__(self, in_ch: int, n_var: int, n_actions: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2), nn.ReLU(),
        )
        # 用一次前向算出卷积展平维度，避免尺寸硬编码出错
        dummy = torch.zeros(1, in_ch, 64, 64)
        flat = self.conv(dummy).flatten(1).shape[1]
        self.fc = nn.Sequential(
            nn.Linear(flat + n_var, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, n_actions)

    def forward(self, frame: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        x = self.conv(frame).flatten(1)
        x = torch.cat([x, var], dim=1)
        x = self.fc(x)
        return self.head(x)
