"""RIFE refinement: context extraction + a small U-Net that predicts a residual.

The Contextnet builds a feature pyramid from each boundary frame and warps it
with the estimated intermediate flow. The Unet consumes the frames, warped
frames, mask and warped context features to predict a residual correction that
is added to the flow-blended estimate.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .IFNet import conv, warp


class Contextnet(nn.Module):
    """Extracts a 4-level feature pyramid and warps it by a (downscaled) flow."""

    def __init__(self, in_ch=1, c=16):
        super().__init__()
        self.conv1 = conv(in_ch, c, 3, 2, 1)     # /2
        self.conv2 = conv(c, 2 * c, 3, 2, 1)     # /4
        self.conv3 = conv(2 * c, 4 * c, 3, 2, 1)  # /8
        self.conv4 = conv(4 * c, 8 * c, 3, 2, 1)  # /16

    @staticmethod
    def _warp_at(feat, flow):
        h, w = feat.shape[-2:]
        flow_s = F.interpolate(flow, size=(h, w), mode="bilinear",
                               align_corners=False)
        scale_x = w / flow.shape[-1]
        scale_y = h / flow.shape[-2]
        flow_s = flow_s.clone()
        flow_s[:, 0] *= scale_x
        flow_s[:, 1] *= scale_y
        return warp(feat, flow_s)

    def forward(self, x, flow):
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        f4 = self.conv4(f3)
        return [self._warp_at(f, flow) for f in (f1, f2, f3, f4)]


class Unet(nn.Module):
    """Encoder-decoder producing a single-channel residual in [-1, 1]."""

    def __init__(self, in_ch=1, c=16):
        super().__init__()
        # Input: img0,img1,warped0,warped1,mask = 4*in_ch + 1
        self.down0 = conv(4 * in_ch + 1, 2 * c, 3, 2, 1)        # /2
        self.down1 = conv(2 * c + 2 * c, 4 * c, 3, 2, 1)        # /4  (+ctx f1)
        self.down2 = conv(4 * c + 4 * c, 8 * c, 3, 2, 1)        # /8  (+ctx f2)
        self.down3 = conv(8 * c + 8 * c, 16 * c, 3, 2, 1)       # /16 (+ctx f3)
        self.up0 = nn.ConvTranspose2d(16 * c + 16 * c, 8 * c, 4, 2, 1)  # +ctx f4
        self.up1 = nn.ConvTranspose2d(8 * c + 8 * c, 4 * c, 4, 2, 1)
        self.up2 = nn.ConvTranspose2d(4 * c + 4 * c, 2 * c, 4, 2, 1)
        self.up3 = nn.ConvTranspose2d(2 * c + 2 * c, c, 4, 2, 1)
        self.conv = nn.Conv2d(c, in_ch, 3, 1, 1)

    def forward(self, img0, img1, warped0, warped1, mask, c0, c1):
        x = torch.cat((img0, img1, warped0, warped1, mask), 1)
        s0 = self.down0(x)
        s1 = self.down1(torch.cat((s0, c0[0], c1[0]), 1))
        s2 = self.down2(torch.cat((s1, c0[1], c1[1]), 1))
        s3 = self.down3(torch.cat((s2, c0[2], c1[2]), 1))
        x = self.up0(torch.cat((s3, c0[3], c1[3]), 1))
        x = self.up1(torch.cat((x, s2), 1))
        x = self.up2(torch.cat((x, s1), 1))
        x = self.up3(torch.cat((x, s0), 1))
        x = self.conv(x)
        return torch.tanh(x)
