
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.net(t.unsqueeze(1))


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity())

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        time = self.time_proj(F.silu(t_emb))
        h = h + time[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))

        return h + self.skip(x)


class FlowMatchingUNet(nn.Module):
    def __init__(self, time_dim=128):
        super().__init__()

        self.time_embedding = TimeEmbedding(time_dim)
        self.input_conv = nn.Conv2d(1, 32, 3, padding=1)

        # Encoder: 28x28 to 14x14 to 7x7
        self.enc1 = ResBlock(32, 32, time_dim)
        self.down1 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.enc2 = ResBlock(64, 64, time_dim)
        self.down2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)

        # Bottleneck
        self.mid = ResBlock(128, 128, time_dim)

        # Decoder: 7x7 to 14x14 to 28x28
        self.up2_conv = nn.Conv2d(128, 64, 3, padding=1)
        self.dec2 = ResBlock(128, 64, time_dim)
        self.up1_conv = nn.Conv2d(64, 32, 3, padding=1)
        self.dec1 = ResBlock(64, 32, time_dim)

        self.output_norm = nn.GroupNorm(8, 32)
        self.output_conv = nn.Conv2d(32, 1, 3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_embedding(t)
        x = self.input_conv(x)

        # Encoder
        e1 = self.enc1(x, t_emb)
        x = self.down1(e1)
        e2 = self.enc2(x, t_emb)

        x = self.down2(e2)
        x = self.mid(x, t_emb)

        # Decoder with skip connections
        x = F.interpolate(x, size=e2.shape[-2:], mode="nearest")
        x = self.up2_conv(x)
        x = torch.cat([x, e2], dim=1)
        x = self.dec2(x, t_emb)

        x = F.interpolate(x, size=e1.shape[-2:], mode="nearest")
        x = self.up1_conv(x)
        x = torch.cat([x, e1], dim=1)
        x = self.dec1(x, t_emb)

        return self.output_conv(F.silu(self.output_norm(x)))
