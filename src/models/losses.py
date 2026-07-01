"""Loss functions shared across models.

VGGPerceptualLoss replicates the single TIR channel to 3 channels before the
VGG forward pass (as required for 1-channel satellite input).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VGGPerceptualLoss(nn.Module):
    """Feature-space L1 distance using a frozen VGG16 (ImageNet)."""

    def __init__(self, layers=(3, 8, 15, 22)):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        self.slices = nn.ModuleList()
        prev = 0
        for layer in layers:
            self.slices.append(nn.Sequential(*[vgg[i] for i in range(prev, layer + 1)]))
            prev = layer + 1
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _prep(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std

    @torch.no_grad()
    def _features(self, x):
        feats = []
        for s in self.slices:
            x = s(x)
            feats.append(x)
        return feats

    def forward(self, pred, target):
        pred = self._prep(pred.clamp(0, 1))
        target = self._prep(target.clamp(0, 1))
        loss = 0.0
        fp = pred
        ft = target
        for s in self.slices:
            fp = s(fp)
            ft = s(ft)
            loss = loss + F.l1_loss(fp, ft.detach())
        return loss
