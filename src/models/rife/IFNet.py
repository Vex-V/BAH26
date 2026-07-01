"""RIFE IFNet — intermediate-flow estimation, adapted for 1-channel TIR input.

Self-contained implementation (no external clone required). The network
estimates bidirectional intermediate flows F_{t->0}, F_{t->1} and a fusion mask
at three coarse-to-fine scales, then blends the two backward-warped boundary
frames. A separate refinement network (refine.py) adds a residual.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding,
                  dilation=dilation, bias=True),
        nn.PReLU(out_planes),
    )


def warp(img, flow):
    """Backward-warp `img` (B,C,H,W) by `flow` (B,2,H,W) in pixel units."""
    B, _, H, W = img.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=img.device, dtype=img.dtype),
        torch.arange(W, device=img.device, dtype=img.dtype),
        indexing="ij",
    )
    grid = torch.stack((xx, yy), 0).unsqueeze(0).expand(B, -1, -1, -1)  # (B,2,H,W)
    vgrid = grid + flow
    # Normalize to [-1, 1] for grid_sample.
    vgrid_x = 2.0 * vgrid[:, 0] / max(W - 1, 1) - 1.0
    vgrid_y = 2.0 * vgrid[:, 1] / max(H - 1, 1) - 1.0
    vgrid = torch.stack((vgrid_x, vgrid_y), dim=-1)  # (B,H,W,2)
    return F.grid_sample(img, vgrid, mode="bilinear",
                         padding_mode="border", align_corners=True)


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.relu = nn.PReLU(c)

    def forward(self, x):
        return self.relu(self.conv(x) + x)


class IFBlock(nn.Module):
    """Estimates a flow (4ch) + mask (1ch) increment at one scale."""

    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1),   # /2
            conv(c // 2, c, 3, 2, 1),           # /4
        )
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(6)])
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, c // 2, 4, 2, 1),  # x2
            nn.PReLU(c // 2),
            nn.ConvTranspose2d(c // 2, 5, 4, 2, 1),  # x4 total, 5 = flow(4)+mask(1)
        )

    def forward(self, x, flow=None, scale=1.0):
        if scale != 1.0:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear",
                              align_corners=False)
        if flow is not None:
            if scale != 1.0:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear",
                                     align_corners=False) * (1.0 / scale)
            x = torch.cat((x, flow), 1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        if scale != 1.0:
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear",
                                align_corners=False)
            flow_out = tmp[:, :4] * scale
        else:
            flow_out = tmp[:, :4]
        mask = tmp[:, 4:5]
        return flow_out, mask


class IFNet(nn.Module):
    """Coarse-to-fine intermediate flow network for 1-channel frames."""

    def __init__(self, in_ch=1):
        super().__init__()
        self.in_ch = in_ch
        # block0 sees the two frames (2*in_ch).
        self.block0 = IFBlock(2 * in_ch, c=240)
        # later blocks additionally see warped frames (2*in_ch), mask (1) and flow (4).
        extra = 2 * in_ch + 1
        self.block1 = IFBlock(2 * in_ch + extra + 4, c=150)
        self.block2 = IFBlock(2 * in_ch + extra + 4, c=90)
        self.scales = [4.0, 2.0, 1.0]

    def forward(self, img0, img1):
        flow, mask = None, None
        blocks = [self.block0, self.block1, self.block2]
        warped0, warped1 = img0, img1
        for i, block in enumerate(blocks):
            if i == 0:
                x = torch.cat((img0, img1), 1)
                f, m = block(x, None, scale=self.scales[i])
                flow, mask = f, m
            else:
                x = torch.cat((img0, img1, warped0, warped1, mask), 1)
                df, dm = block(x, flow, scale=self.scales[i])
                flow = flow + df
                mask = mask + dm
            warped0 = warp(img0, flow[:, :2])
            warped1 = warp(img1, flow[:, 2:4])

        mask_sig = torch.sigmoid(mask)
        merged = warped0 * mask_sig + warped1 * (1 - mask_sig)
        return merged, flow, mask_sig, warped0, warped1
