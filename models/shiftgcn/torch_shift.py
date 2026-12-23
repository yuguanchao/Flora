"""Pure-PyTorch fallback for Shift-GCN's learned temporal shift.

The original Shift-GCN repository uses a compiled CUDA extension
(``Temporal_shift/cuda/shift.py``).  It is not available on Windows without a
local build toolchain.  This module implements the same bilinear shift with
``torch.nn.functional.grid_sample`` so the frozen, pretrained Shift-GCN can be
run on the raw-coordinate path on Windows too.

The learned ``xpos`` and ``ypos`` parameters have the same names, shapes, and
initialization as the CUDA version, so pretrained Flora / Shift-GCN state_dicts
load unchanged.  This fallback is intended for the frozen feature-extractor
path.  Use the original CUDA extension when training Shift-GCN itself.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Shift(nn.Module):
    def __init__(self, channel, stride, init_scale=3):
        super().__init__()
        self.stride = stride
        self.xpos = nn.Parameter(torch.zeros(channel))
        self.ypos = nn.Parameter(torch.zeros(channel))
        self.xpos.data.uniform_(-1e-8, 1e-8)
        self.ypos.data.uniform_(-init_scale, init_scale)

    def forward(self, x):
        n, c, h, w = x.shape
        out_h = h // self.stride
        if out_h == 0:
            raise ValueError("input temporal length {} is smaller than stride {}".format(h, self.stride))
        dtype = x.dtype
        device = x.device
        # Original CUDA kernel: output(h,w) samples input at
        # (h*stride + ypos[c], w + xpos[c]) with bilinear interpolation and zero padding.
        base_y = (torch.arange(out_h, device=device, dtype=dtype) * self.stride).view(1, out_h, 1)
        base_x = torch.arange(w, device=device, dtype=dtype).view(1, 1, w)
        ys = base_y + self.ypos.to(dtype).view(c, 1, 1)
        xs = base_x + self.xpos.to(dtype).view(c, 1, 1)
        ys = ys.expand(c, out_h, w)
        xs = xs.expand(c, out_h, w)
        grid_x = 2.0 * xs / max(w - 1, 1) - 1.0
        grid_y = 2.0 * ys / max(h - 1, 1) - 1.0
        grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
        grid = grid.expand(n, -1, -1, -1, -1).reshape(n * c, out_h, w, 2)
        out = F.grid_sample(
            x.reshape(n * c, 1, h, w), grid,
            mode='bilinear', padding_mode='zeros', align_corners=True
        )
        return out.reshape(n, c, out_h, w)
