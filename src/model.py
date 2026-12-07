import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import (BASE_CHANNELS, TIME_EMBEDDING_DIM)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, t):
        half_dim = self.embedding_dim // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half_dim, device=t.device, dtype=torch.float32) 
                    / max(half_dim - 1, 1))
        angles = t[:, None] * frequencies[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_projection = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1))

    def forward(self, x, time_embedding):
        h = self.conv1(F.silu(self.norm1(x)))
        time_features = self.time_projection(time_embedding)
        h = h + time_features[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class FlowMatchingUNet(nn.Module):
    def __init__(self, base_channels=BASE_CHANNELS):
        super().__init__()
        time_dim = TIME_EMBEDDING_DIM
        self.time_embedding = nn.Sequential(SinusoidalTimeEmbedding(time_dim), nn.Linear(time_dim, time_dim), 
                              nn.SiLU(), nn.Linear(time_dim, time_dim))

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.input_conv = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.block1 = ResidualBlock(c1, c1, time_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.block2 = ResidualBlock(c2, c2, time_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)
        self.middle = ResidualBlock(c3, c3, time_dim)
        self.up1_conv = nn.Conv2d(c3 + c2, c2, kernel_size=3, padding=1)
        self.up1_block = ResidualBlock(c2, c2, time_dim)
        self.up2_conv = nn.Conv2d(c2 + c1, c1, kernel_size=3, padding=1)
        self.up2_block = ResidualBlock(c1, c1, time_dim)
        self.output_norm = nn.GroupNorm(8, c1)
        self.output_conv = nn.Conv2d(c1, 1, kernel_size=3, padding=1)

    def forward(self, x, t):
        time_embedding = self.time_embedding(t)
        h0 = self.input_conv(x)
        h0 = self.block1(h0, time_embedding)

        h1 = self.down1(h0)
        h1 = self.block2(h1, time_embedding)

        h2 = self.down2(h1)
        h2 = self.middle(h2, time_embedding)

        h = F.interpolate(h2, size=h1.shape[-2:], mode="nearest")
        h = torch.cat([h, h1], dim=1)
        h = self.up1_conv(h)
        h = self.up1_block(h, time_embedding)

        h = F.interpolate(h, size=h0.shape[-2:], mode="nearest")
        h = torch.cat([h, h0], dim=1)
        h = self.up2_conv(h)
        h = self.up2_block(h, time_embedding)

        return self.output_conv(F.silu(self.output_norm(h)))