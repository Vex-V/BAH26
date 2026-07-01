"""Full RIFE model: IFNet flow-blending + context-guided U-Net refinement.

Forward returns the refined intermediate-frame prediction (clamped to [0,1])
plus intermediates used for auxiliary losses / inspection.
"""
import torch
import torch.nn as nn

from .IFNet import IFNet
from .refine import Contextnet, Unet


class RIFE(nn.Module):
    def __init__(self, in_ch=1):
        super().__init__()
        self.flownet = IFNet(in_ch=in_ch)
        self.contextnet = Contextnet(in_ch=in_ch)
        self.unet = Unet(in_ch=in_ch)

    def forward(self, img0, img1, timestep=0.5):
        # timestep is accepted for API compatibility; this build targets t=0.5
        # (the IFNet is trained for the midpoint). It is intentionally unused.
        merged, flow, mask, warped0, warped1 = self.flownet(img0, img1)
        c0 = self.contextnet(img0, flow[:, :2])
        c1 = self.contextnet(img1, flow[:, 2:4])
        residual = self.unet(img0, img1, warped0, warped1, mask, c0, c1)
        pred = torch.clamp(merged + residual, 0.0, 1.0)
        return {
            "pred": pred,
            "merged": merged,
            "flow": flow,
            "mask": mask,
            "warped0": warped0,
            "warped1": warped1,
        }
