"""
JPEGNet Deep Learning Architecture for JPEG-Domain Steganalysis

Operates on spatial-frequency representations and DCT coefficient maps to detect JSteg/F5 stego.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Fixed high-pass kernels (not learned), the standard steganalysis front end: they suppress
# image content and leave the embedding residual. Without them a network whose first stage
# average-pools mostly sees content, because the stego signal is a +-1 change in the lowest
# bits. Kernels: KV, first- and second-order differences (both axes) and SQUARE 3x3, each
# placed in a 5 x 5 window and scaled to unit L1 norm.
def _high_pass_kernels() -> np.ndarray:
    k = np.zeros((6, 5, 5), dtype=np.float32)
    k[0] = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                     [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], dtype=np.float32)
    k[1, 2, 2:4] = [-1, 1]                                   # first order, horizontal
    k[2, 2:4, 2] = [-1, 1]                                   # first order, vertical
    k[3, 2, 1:4] = [1, -2, 1]                                # second order, horizontal
    k[4, 1:4, 2] = [1, -2, 1]                                # second order, vertical
    k[5, 1:4, 1:4] = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32)
    return k / np.abs(k).sum(axis=(1, 2), keepdims=True)


N_HIGH_PASS = 6


class JPEGNet(nn.Module):
    """
    JPEGNet: Convolutional Neural Network for JPEG Domain Steganalysis.
    Detects quantized DCT coefficient embedding (JSteg, F5, JMiPOD).
    """

    def __init__(self, num_classes: int = 2, in_channels: int = 1, highpass: bool = False):
        super().__init__()

        # Defaults to 1 channel by design, unlike the spatial branch: JPEG embedding acts
        # on quantised DCT coefficients, which are defined per-plane on luma. This is a
        # deliberate asymmetry, not an oversight.
        self.in_channels = in_channels
        # Optional fixed high-pass front end (off by default, so checkpoints trained before
        # it was added load unchanged). The checkpoint records the flag; predict.py reads it.
        self.highpass = bool(highpass)
        if self.highpass:
            self.hp = nn.Conv2d(in_channels, in_channels * N_HIGH_PASS, kernel_size=5,
                                padding=2, bias=False, groups=in_channels)
            weight = torch.from_numpy(_high_pass_kernels()).unsqueeze(1)
            self.hp.weight.data = weight.repeat(in_channels, 1, 1, 1)
            self.hp.weight.requires_grad_(False)             # fixed, never trained
            first_channels = in_channels * N_HIGH_PASS
        else:
            self.hp = None
            first_channels = in_channels

        # Block 1: Frequency-Spatial Feature Extractor
        self.conv1 = nn.Conv2d(first_channels, 32, kernel_size=5, padding=2, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        # Block 2: Residual Block 1 (32 -> 64 channels with downsampling)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool1 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)

        # Shortcut projection for ResBlock 1 (32 -> 64 channels + spatial downsampling)
        self.shortcut1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Block 3: Residual Block 2 (64 -> 128 channels with downsampling)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(64)
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.bn5 = nn.BatchNorm2d(128)
        self.pool2 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)

        # Shortcut projection for ResBlock 2 (64 -> 128 channels + spatial downsampling)
        self.shortcut2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Global Average Pooling + Fully Connected Classifier Head
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hp is not None:
            # Clamp: the residual is tiny, and large content edges would otherwise dominate.
            x = torch.clamp(self.hp(x) * 255.0, -8.0, 8.0) / 8.0
        out = F.relu(self.bn1(self.conv1(x)))
        
        # ResBlock 1 with shortcut projection
        res1 = self.shortcut1(out)
        out = F.relu(self.bn2(self.conv2(out)))
        out = F.relu(self.bn3(self.conv3(out)))
        out = self.pool1(out)
        out = F.relu(out + res1)
        
        # ResBlock 2 with shortcut projection
        res2 = self.shortcut2(out)
        out = F.relu(self.bn4(self.conv4(out)))
        out = F.relu(self.bn5(self.conv5(out)))
        out = self.pool2(out)
        out = F.relu(out + res2)
        
        out = self.gap(out)
        out = torch.flatten(out, 1)
        logits = self.fc(out)
        return logits
