# SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 The AsiNO Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from torch.utils.checkpoint import checkpoint
import math

from models import *


class MLP(nn.Module):
    def __init__(self,
                 in_features,
                 hidden_features = None,
                 out_features = None,
                 act_layer = nn.ReLU,
                 output_bias = False,
                 drop_rate = 0.,
                 checkpointing = False,
                 gain = 1.0):
        super(MLP, self).__init__()
        self.checkpointing = checkpointing
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        # Fist dense layer
        fc1 = nn.Conv2d(in_features, hidden_features, 1, bias=True)
        # initialize the weights correctly
        scale = math.sqrt(2.0 / in_features)
        nn.init.normal_(fc1.weight, mean=0., std=scale)
        if fc1.bias is not None:
            nn.init.constant_(fc1.bias, 0.0)

        # activation
        act = act_layer()

        # output layer
        fc2 = nn.Conv2d(hidden_features, out_features, 1, bias=output_bias)
        # gain factor for the output determines the scaling of the output init
        scale = math.sqrt(gain / hidden_features)
        nn.init.normal_(fc2.weight, mean=0., std=scale)
        if fc2.bias is not None:
            nn.init.constant_(fc2.bias, 0.0)

        if drop_rate > 0.:
            drop = nn.Dropout2d(drop_rate)
            self.fwd = nn.Sequential(fc1, act, drop, fc2, drop)
        else:
            self.fwd = nn.Sequential(fc1, act, fc2)

    @torch.jit.ignore
    def checkpoint_forward(self, x):
        return checkpoint(self.fwd, x)

    def forward(self, x):
        if self.checkpointing:
            return self.checkpoint_forward(x)
        else:
            return self.fwd(x)


class SpectralConvS2_asino_vertex(nn.Module):
    """
    GA spectral convolution with learnable latent positions interpolated over flattened spherical vertices.
    """

    def __init__(self,
                 forward_transform,
                 inverse_transform,
                 in_channels,
                 out_channels,
                 gain = 2.,
                 operator_type = "driscoll-healy",
                 lr_scale_exponent = 0,
                 bias = False,
                 inner_residual = True):
        super().__init__()

        
        self.forward_transform = forward_transform
        self.inverse_transform = inverse_transform

        self.modes_lat = self.inverse_transform.lmax
        self.modes_lon = self.inverse_transform.mmax
        self.n_vertex = self.inverse_transform.nlat * self.inverse_transform.nlon

        self.inner_residual = inner_residual

        pct = self.inverse_transform.pct.to(torch.complex64).permute(2, 1, 0) ## [nlat, lmax, mmax]
        m = torch.arange(self.modes_lon, device=pct.device).view(1, -1)       # [1, mmax]
        lon = 2 * math.pi * torch.arange(self.inverse_transform.nlon, device=pct.device).view(-1, 1) / self.inverse_transform.nlon  # [nlon, 1]
        phase = torch.exp(1j * m * lon)
        Y_lm = pct.unsqueeze(1) * phase.view(1, self.inverse_transform.nlon, 1, self.modes_lon)
        Y_lm = Y_lm.reshape(self.n_vertex, self.modes_lat, self.modes_lon)
        self.register_buffer('Y_l0', Y_lm[:, :, 0], persistent=False)
        self.logits = nn.Parameter(torch.zeros(in_channels))

        self.scale_residual = (self.forward_transform.nlat != self.inverse_transform.nlat) \
                        or (self.forward_transform.nlon != self.inverse_transform.nlon)

        # remember factorization details
        self.operator_type = operator_type

        assert self.inverse_transform.lmax == self.modes_lat
        assert self.inverse_transform.mmax == self.modes_lon

        weight_shape = [1, in_channels]

        if self.operator_type == "diagonal":
            weight_shape += [self.modes_lat, self.modes_lon]
            self.contract_func = "...ilm,oilm->...olm"
        elif self.operator_type == "block-diagonal":
            weight_shape += [self.modes_lat, self.modes_lon, self.modes_lon]
            self.contract_func = "...ilm,oilnm->...oln"
        elif self.operator_type == "driscoll-healy":
            weight_shape += [self.modes_lat]
            self.contract_func = "...ilm,oil->...olm"
        else:
            raise NotImplementedError(f"Unkonw operator type f{self.operator_type}")

        # form weight tensors
        scale = math.sqrt(gain / in_channels)
        self.weight = nn.Parameter(scale * torch.randn(*weight_shape, dtype=torch.complex64))

        if bias:
            self.bias = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

    def forward(self, x):

        dtype = x.dtype
        device = x.device
        x = x.float()
        residual = x

        with torch.autocast(device_type="cuda", enabled=False):
            x = self.forward_transform(x)#coefficients
            if self.scale_residual:
                residual = self.inverse_transform(x)
        
        # ---------- GA ----------
        cont_idx = torch.sigmoid(self.logits.to(device)) * (self.n_vertex - 1)  # [c_in]
        idx_low  = torch.floor(cont_idx).long().clamp(0, self.n_vertex - 1)
        idx_high = torch.ceil(cont_idx).long().clamp(0, self.n_vertex - 1)
        w_h = (cont_idx - idx_low.float()).view(-1, 1, 1)   # [c_in,1,1]
        w_l = 1 - w_h
        Y_l0 = self.Y_l0.unsqueeze(-1)
        y_l0_d = w_l * Y_l0[idx_low] + w_h * Y_l0[idx_high]
        x_G3 = x * y_l0_d.unsqueeze(0) + (x if self.inner_residual else 0)          # [B, c_in, lmax, mmax]
        x = x_G3 * (self.weight.unsqueeze(-1))

        with torch.autocast(device_type="cuda", enabled=False):
            x = self.inverse_transform(x)

        if hasattr(self, "bias"):
            x = x + self.bias
        x = x.type(dtype)

        return x, residual


class SpectralConvS2_asino_latitude(nn.Module):
    """
    GA spectral convolution with learnable latent positions interpolated directly along the latitude dimension.
    """

    def __init__(self,
                 forward_transform,
                 inverse_transform,
                 in_channels,
                 out_channels,
                 gain=2.,
                 operator_type="driscoll-healy",
                 lr_scale_exponent=0,
                 bias=False,
                 axis_init="zeros",
                 inner_residual = False):
        super().__init__()
        self.forward_transform = forward_transform
        self.inverse_transform = inverse_transform
        self.modes_lat = inverse_transform.lmax
        self.modes_lon = inverse_transform.mmax
        self.nlat = inverse_transform.nlat
        self.nlon = inverse_transform.nlon
        self.n_vertex = self.nlat * self.nlon
        self.operator_type = operator_type

        # pct: [mmax, lmax, nlat].  The m=0 harmonic is longitude-independent.
        # At longitude=0: Y_{l0}(theta) = pct[0,l,latitude].
        y_l0_lat = inverse_transform.pct[0].transpose(0, 1).contiguous().real.float()
        assert y_l0_lat.shape == (self.nlat, self.modes_lat)
        self.register_buffer("Y_l0_lat", y_l0_lat, persistent=False)
        self.inner_residual = inner_residual

        # sigma(logits[c]) gives continuous latitude index / (nlat-1).
        if axis_init == "zeros":
            init = torch.zeros(in_channels)
        elif axis_init == "spread":
            # Spread channels over interior latitude range; avoids sigmoid saturation.
            q = torch.linspace(0.1, 0.9, in_channels)
            init = torch.logit(q)
        else:
            raise ValueError("axis_init must be 'zeros' or 'spread'")
        self.logits = nn.Parameter(init)

        self.scale_residual = (
            forward_transform.nlat != inverse_transform.nlat
            or forward_transform.nlon != inverse_transform.nlon
        )
        assert inverse_transform.lmax == self.modes_lat
        assert inverse_transform.mmax == self.modes_lon

        weight_shape = [1, in_channels]
        if operator_type == "diagonal":
            weight_shape += [self.modes_lat, self.modes_lon]
            self.contract_func = "...ilm,oilm->...olm"
        elif operator_type == "block-diagonal":
            weight_shape += [self.modes_lat, self.modes_lon, self.modes_lon]
            self.contract_func = "...ilm,oilnm->...oln"
        elif operator_type == "driscoll-healy":
            weight_shape += [self.modes_lat]
            self.contract_func = "...ilm,oil->...olm"
        else:
            raise NotImplementedError(f"Unknown operator type: {operator_type}")

        scale = math.sqrt(gain / in_channels)
        self.weight = nn.Parameter(scale * torch.randn(*weight_shape, dtype=torch.complex64))
        if bias:
            self.bias = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

    def interpolate_y_l0(self):
        """Return [C, L] interpolated zonal harmonic values, preserving autograd."""
        pos = torch.sigmoid(self.logits) * (self.nlat - 1)  # [C]
        low = torch.floor(pos).long().clamp(0, self.nlat - 1)
        high = (low + 1).clamp(max=self.nlat - 1)
        w = (pos - low.to(pos.dtype)).unsqueeze(-1)  # [C,1]
        y = (1.0 - w) * self.Y_l0_lat[low] + w * self.Y_l0_lat[high]
        return y

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        residual = x

        with torch.autocast(device_type="cuda", enabled=False):
            x = self.forward_transform(x)
            if self.scale_residual:
                residual = self.inverse_transform(x)

        # ---------- GA ----------
	# New: learn a CONTINUOUS LATITUDE position per channel (not a flattened vertex).
        y = self.interpolate_y_l0()   # [C,L]
        x = x * (y[None, :, :, None]) + (x if self.inner_residual else 0)  # residual spectral modulation
        if self.operator_type == "driscoll-healy":
            x = x * self.weight.unsqueeze(-1)
        elif self.operator_type == "diagonal":
            x = x * self.weight

        with torch.autocast(device_type="cuda", enabled=False):
            x = self.inverse_transform(x)

        if hasattr(self, "bias"):
            x = x + self.bias
        return x.to(dtype), residual
