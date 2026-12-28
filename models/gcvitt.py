# ============================================================
# FILE 4: models/gcvitt.py
# PURPOSE: Defines the GC-ViT model with a custom classification
#          head for 6 emotion classes.
# THIS IS THE MODEL WE USED for all training and evaluation.
# ============================================================

import os

import timm
import torch.nn as nn
import torch
from torchvision.utils import save_image
import torch.nn.functional as F
import torchvision
from torchvision.utils import save_image
from datetime import datetime
import pdb


class VanillaSwinT1(nn.Module):
    """GC-ViT backbone (default: gcvit_tiny) with a LayerNorm/GELU head.

    Modified from the original gcvit_base + BatchNorm/ReLU head.
    Set the BACKBONE environment variable to try another GC-ViT size.
    """

    def __init__(self, n_classes: int, size: str = "small"):
        super().__init__()
        self.model = timm.create_model(os.environ.get('BACKBONE', 'gcvit_tiny'), pretrained=True)
        self.model.head.fc = nn.Sequential(
            nn.Linear(self.model.num_features, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.model(x)
