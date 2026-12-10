"""
SRNet & Zhu-Net Deep Learning Architectures for Spatial Steganalysis

Reference:
- SRNet: Boroumand et al., "Deep Residual Network for Steganalysis of Digital Images", IEEE TIFS 2018.
- Zhu-Net: Zhu et al., "Design of Deep Convolutional Neural Network for Image Steganalysis", IEEE Access 2019.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UnpooledResBlock(nn.Module):
    """Layers 3-7: Un-pooled residual block without downsampling to retain spatial residual features."""

    def __init__(self, channels: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class PooledResBlock(nn.Module):
    """Layers 8-11: Pooled residual block with average pooling downsampling."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        
        # Shortcut projection
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.pool(out)
        return F.relu(out + shortcut)


class SRNet(nn.Module):
    """
    SRNet: 12-layer Spatial Rich Model Deep Residual Network.
    Designed for spatial domain steganalysis on 512x512 / 256x256 images.

    Defaults to 3 input channels. The payloads in this project are embedded across all
    three RGB LSB planes, so collapsing to luma (0.299R + 0.587G + 0.114B) mixes the
    per-channel modifications together and destroys the structure the network keys on.
    Pass in_channels=1 only for genuinely single-channel inputs.
    """

    def __init__(self, num_classes: int = 2, in_channels: int = 3):
        super().__init__()

        self.in_channels = in_channels

        # Layer 1-2: Spatial High-Pass Feature Extraction (No Pooling)
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        # Layer 3-7: Unpooled Residual Blocks
        self.layer3 = UnpooledResBlock(16)
        self.layer4 = UnpooledResBlock(16)
        self.layer5 = UnpooledResBlock(16)
        self.layer6 = UnpooledResBlock(16)
        self.layer7 = UnpooledResBlock(16)

        # Layer 8-11: Pooled Downsampling Residual Blocks
        self.layer8 = PooledResBlock(16, 32)
        self.layer9 = PooledResBlock(32, 64)
        self.layer10 = PooledResBlock(64, 128)
        self.layer11 = PooledResBlock(128, 256)

        # Layer 12: Global Average Pooling + Fully Connected Classifier
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input tensor shape: (B, in_channels, H, W)
        x = self.layer1(x)
        x = self.layer2(x)
        
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        
        x = self.layer8(x)
        x = self.layer9(x)
        x = self.layer10(x)
        x = self.layer11(x)
        
        x = self.gap(x)
        x = torch.flatten(x, 1)
        logits = self.fc(x)
        return logits


class ZhuNet(nn.Module):
    """Lightweight Zhu-Net fallback for fast CPU inference and iteration."""

    def __init__(self, num_classes: int = 2, in_channels: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.prep = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prep(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
