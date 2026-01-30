import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset
from PIL import Image
import os

# ---------------- CONFIG ----------------
class Config:
    DATA_DIR = r"E:\Hrushikesh\ocular"
    SAVE_DIR = "checkpoints"
    IMG_SIZE = 384          # ⬅️ IMPORTANT (upgrade resolution)
    BATCH_SIZE = 8          # ConvNeXt is heavy
    NUM_CLASSES = 8
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- DATASET ----------------
class OcularDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        self.targets = ['N','D','G','C','A','H','M','O']

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        label = torch.tensor([row[c] for c in self.targets], dtype=torch.float32)

        try:
            img = Image.open(row['filepath']).convert('RGB')
        except:
            img = Image.new('RGB', (Config.IMG_SIZE, Config.IMG_SIZE))

        if self.transform:
            img = self.transform(img)

        return img, label


# ---------------- ATTENTION BLOCKS ----------------
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_planes, in_planes // ratio),
            nn.ReLU(),
            nn.Linear(in_planes // ratio, in_planes),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg, mx], dim=1)
        return self.sigmoid(self.conv(x))


# ---------------- DPLA NETWORK ----------------
class DPLANet(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()

        # -------- Backbone --------
        backbone = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.in_channels = 1024

        # -------- Dual Path --------
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.lesion_path = nn.Sequential(
            nn.Conv2d(self.in_channels, self.in_channels, 3, padding=1),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU()
        )

        # -------- Attention --------
        self.channel_att = ChannelAttention(self.in_channels)
        self.spatial_att = SpatialAttention()

        # -------- Disease-specific heads --------
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.in_channels * 2, 256),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(256, 1)
            ) for _ in range(num_classes)
        ])

    def forward(self, x):
        feat = self.features(x)  # [B, 1024, H, W]

        # Global path
        global_feat = self.global_pool(feat).flatten(1)

        # Lesion path + attention
        lesion = self.lesion_path(feat)
        lesion = self.channel_att(lesion)
        lesion = lesion * self.spatial_att(lesion)
        lesion_feat = self.global_pool(lesion).flatten(1)

        # Fusion
        fused = torch.cat([global_feat, lesion_feat], dim=1)

        # Disease-specific outputs
        outputs = [head(fused) for head in self.heads]
        return torch.cat(outputs, dim=1)
