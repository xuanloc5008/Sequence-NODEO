import math

import numpy as np
import scipy.stats as st
import torch
import torch.nn.functional as F
from torch import nn

from NeuralODE import ODEF


def _scaled_time(t, time_scale):
    if time_scale is None:
        return t
    scale = float(time_scale)
    if scale <= 0:
        return t
    return t / scale


def append_time_channels(x, t, time_channels, time_encoding="raw", time_scale=1.0):
    if time_channels == 0:
        return x
    if t is None:
        t = torch.zeros((), dtype=x.dtype, device=x.device)
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(())
    t = _scaled_time(t, time_scale)
    channels = []
    if time_encoding == "fourier":
        if time_channels >= 1:
            channels.append(torch.ones_like(x[:, :1]) * t)
        if time_channels >= 2:
            channels.append(torch.ones_like(x[:, :1]) * torch.sin(t))
        if time_channels >= 3:
            channels.append(torch.ones_like(x[:, :1]) * torch.cos(t))
        while len(channels) < time_channels:
            channels.append(torch.ones_like(x[:, :1]) * (t ** (len(channels) + 1)))
    elif time_encoding == "raw":
        for i_channel in range(time_channels):
            channels.append(torch.ones_like(x[:, :1]) * (t ** (i_channel + 1)))
    else:
        raise ValueError("Unknown time_encoding %r. Expected 'raw' or 'fourier'." % time_encoding)
    return torch.cat([x] + channels[:time_channels], dim=1)


def make_time_features(num_points, t, time_channels, time_encoding, dtype, device, time_scale=1.0):
    if time_channels == 0:
        return None
    if t is None:
        t = torch.zeros((), dtype=dtype, device=device)
    t = torch.as_tensor(t, dtype=dtype, device=device).reshape(())
    t = _scaled_time(t, time_scale)
    features = []
    if time_encoding == "fourier":
        if time_channels >= 1:
            features.append(torch.ones(num_points, 1, dtype=dtype, device=device) * t)
        if time_channels >= 2:
            features.append(torch.ones(num_points, 1, dtype=dtype, device=device) * torch.sin(t))
        if time_channels >= 3:
            features.append(torch.ones(num_points, 1, dtype=dtype, device=device) * torch.cos(t))
        while len(features) < time_channels:
            features.append(torch.ones(num_points, 1, dtype=dtype, device=device) * (t ** (len(features) + 1)))
    elif time_encoding == "raw":
        for i_channel in range(time_channels):
            features.append(torch.ones(num_points, 1, dtype=dtype, device=device) * (t ** (i_channel + 1)))
    else:
        raise ValueError("Unknown time_encoding %r. Expected 'raw' or 'fourier'." % time_encoding)
    return torch.cat(features[:time_channels], dim=1)


class GaussianKernel(torch.nn.Module):
    def __init__(self, win=11, nsig=0.1, ndim=3):
        super(GaussianKernel, self).__init__()
        self.win = win
        self.nsig = nsig
        self.ndim = ndim
        kernel_1d = self.gkern1D(self.win, self.nsig)
        if ndim == 2:
            kernel = kernel_1d.view(1, 1, -1, 1) * kernel_1d.view(1, 1, 1, -1)
        elif ndim == 3:
            kernel = (
                kernel_1d.view(1, 1, -1, 1, 1)
                * kernel_1d.view(1, 1, 1, -1, 1)
                * kernel_1d.view(1, 1, 1, 1, -1)
            )
        else:
            raise ValueError("GaussianKernel supports 2D or 3D, got %d" % ndim)
        self.register_buffer("kernel", kernel)

    def gkern1D(self, kernlen=None, nsig=None):
        '''
        :param nsig: large nsig gives more freedom(pixels as agents), small nsig is more fluid.
        :return: Returns a 1D Gaussian kernel.
        '''
        x = np.linspace(-nsig, nsig, kernlen + 1)
        kern1d = np.diff(st.norm.cdf(x))
        kern1d = kern1d / kern1d.sum()
        return torch.tensor(kern1d, requires_grad=False).float()

    def gkern1D_xyz(self, kernlen=None, nsig=None):
        """Returns 3 1D Gaussian kernel on xyz direction."""
        kernel_1d = self.gkern1D(kernlen, nsig)
        kernel_x = kernel_1d.view(1, 1, -1, 1, 1)
        kernel_y = kernel_1d.view(1, 1, 1, -1, 1)
        kernel_z = kernel_1d.view(1, 1, 1, 1, -1)
        return kernel_x, kernel_y, kernel_z

    def forward(self, x):
        pad = int((self.win - 1) / 2)
        weight = self.kernel.repeat(x.size(1), 1, *([1] * self.ndim))
        if self.ndim == 2:
            return F.conv2d(x, weight, padding=pad, groups=x.size(1))
        return F.conv3d(x, weight, padding=pad, groups=x.size(1))


class AveragingKernel(torch.nn.Module):
    def __init__(self, win=11, ndim=3):
        super(AveragingKernel, self).__init__()
        self.win = win
        self.ndim = ndim

    def window_averaging(self, v):
        win_size = self.win
        v = v.double()

        half_win = int(win_size / 2)
        pad = [half_win + 1, half_win] * 3

        v_padded = F.pad(v, pad=pad, mode='constant', value=0)  # [x+pad, y+pad, z+pad]

        # Run the cumulative sum across all 3 dimensions
        v_cs_x = torch.cumsum(v_padded, dim=2)
        v_cs_xy = torch.cumsum(v_cs_x, dim=3)
        v_cs_xyz = torch.cumsum(v_cs_xy, dim=4)

        x, y, z = v.shape[2:]

        # Use subtraction to calculate the window sum
        v_win = v_cs_xyz[:, :, win_size:, win_size:, win_size:] \
                - v_cs_xyz[:, :, win_size:, win_size:, :z] \
                - v_cs_xyz[:, :, win_size:, :y, win_size:] \
                - v_cs_xyz[:, :, :x, win_size:, win_size:] \
                + v_cs_xyz[:, :, win_size:, :y, :z] \
                + v_cs_xyz[:, :, :x, win_size:, :z] \
                + v_cs_xyz[:, :, :x, :y, win_size:] \
                - v_cs_xyz[:, :, :x, :y, :z]

        # Normalize by number of elements
        v_win = v_win / (win_size ** 3)
        v_win = v_win.float()
        return v_win

    def forward(self, v):
        if self.ndim == 2:
            return F.avg_pool2d(v, kernel_size=self.win, stride=1, padding=self.win // 2)
        return self.window_averaging(v)


class BrainNet(ODEF):
    def __init__(self, img_sz, smoothing_kernel, smoothing_win, smoothing_pass, ds, bs,
                 time_channels=0, time_encoding="raw", time_scale=1.0):
        super(BrainNet, self).__init__()
        padding_mode = 'replicate'
        bias = True
        self.ds = ds
        self.bs = bs
        self.img_sz = img_sz
        self.smoothing_kernel = smoothing_kernel
        self.smoothing_pass = smoothing_pass
        self.time_channels = time_channels
        self.time_encoding = time_encoding
        self.time_scale = time_scale
        # self.enc_conv1 = nn.Conv3d(3, 32, kernel_size=3, stride=2, padding=1, padding_mode=padding_mode, bias=bias)
        self.enc_conv2 = nn.Conv3d(3 + self.time_channels, 32, kernel_size=3, stride=2, padding=1, padding_mode=padding_mode, bias=bias)
        self.enc_conv3 = nn.Conv3d(32, 32, kernel_size=3, stride=2, padding=1, padding_mode=padding_mode, bias=bias)
        self.enc_conv4 = nn.Conv3d(32, 32, kernel_size=3, stride=2, padding=1, padding_mode=padding_mode, bias=bias)
        self.enc_conv5 = nn.Conv3d(32, 32, kernel_size=3, stride=2, padding=1, padding_mode=padding_mode, bias=bias)
        self.enc_conv6 = nn.Conv3d(32, 32, kernel_size=3, stride=2, padding=1, padding_mode=padding_mode, bias=bias)
        self.bottleneck_sz = int(
            math.ceil(img_sz[0] / pow(2, self.ds)) * math.ceil(img_sz[1] / pow(2, self.ds)) * math.ceil(
                img_sz[2] / pow(2, self.ds)))
        self.lin1 = nn.Linear(864, self.bs, bias=bias)
        self.lin2 = nn.Linear(self.bs, self.bottleneck_sz * 3, bias=bias)
        self.relu = nn.ReLU()

        # Create smoothing kernels
        if self.smoothing_kernel == 'AK':
            self.sk = AveragingKernel(win=smoothing_win, ndim=len(img_sz))
        else:
            self.sk = GaussianKernel(win=smoothing_win, nsig=0.1, ndim=len(img_sz))

    def _append_time_channels(self, x, t):
        return append_time_channels(x, t, self.time_channels, self.time_encoding, self.time_scale)

    def forward(self, x, t=None):

        imgx = self.img_sz[0]
        imgy = self.img_sz[1]
        imgz = self.img_sz[2]
        x = self._append_time_channels(x, t)
        # x = self.relu(self.enc_conv1(x))
        x = F.interpolate(x, scale_factor=0.5, mode='trilinear')  # Optional to downsample the image
        x = self.relu(self.enc_conv2(x))
        x = self.relu(self.enc_conv3(x))
        x = self.relu(self.enc_conv4(x))
        x = self.relu(self.enc_conv5(x))
        x = self.enc_conv6(x)
        x = F.adaptive_avg_pool3d(x, (3, 3, 3))
        x = x.view(-1)
        x = self.relu(self.lin1(x))
        x = self.lin2(x)
        x = x.view(1, 3, int(math.ceil(imgx / pow(2, self.ds))), int(math.ceil(imgy / pow(2, self.ds))),
                   int(math.ceil(imgz / pow(2, self.ds))))
        for _ in range(self.ds):
            x = F.upsample(x, scale_factor=2, mode='trilinear')
        x = x[:, :, :imgx, :imgy, :imgz]
        # Apply Gaussian/Averaging smoothing
        for _ in range(self.smoothing_pass):
            if self.smoothing_kernel == 'AK':
                x = self.sk(x)
            else:
                x_x = self.sk(x[:, 0, :, :, :].unsqueeze(1))
                x_y = self.sk(x[:, 1, :, :, :].unsqueeze(1))
                x_z = self.sk(x[:, 2, :, :, :].unsqueeze(1))
                x = torch.cat([x_x, x_y, x_z], 1)
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ConvTimeNet(ODEF):
    def __init__(self, img_sz, smoothing_kernel, smoothing_win, smoothing_pass,
                 time_channels=1, time_encoding="raw", time_scale=1.0,
                 base_channels=16, velocity_scale=1.0):
        super(ConvTimeNet, self).__init__()
        self.img_sz = img_sz
        self.time_channels = time_channels
        self.smoothing_kernel = smoothing_kernel
        self.smoothing_pass = smoothing_pass
        self.velocity_scale = velocity_scale
        self.time_encoding = time_encoding
        self.time_scale = time_scale

        in_channels = 3 + self.time_channels
        c = base_channels
        self.enc0 = ConvBlock(in_channels, c)
        self.down1 = nn.Conv3d(c, c * 2, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.enc1 = ConvBlock(c * 2, c * 2)
        self.down2 = nn.Conv3d(c * 2, c * 4, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.bottleneck = ConvBlock(c * 4, c * 4)
        self.dec1 = ConvBlock(c * 4 + c * 2, c * 2)
        self.dec0 = ConvBlock(c * 2 + c, c)
        self.out = nn.Conv3d(c, 3, kernel_size=3, padding=1, padding_mode="replicate")

        if self.smoothing_kernel == 'AK':
            self.sk = AveragingKernel(win=smoothing_win, ndim=len(img_sz))
        else:
            self.sk = GaussianKernel(win=smoothing_win, nsig=0.1, ndim=len(img_sz))

    def _append_time_channels(self, x, t):
        return append_time_channels(x, t, self.time_channels, self.time_encoding, self.time_scale)

    def forward(self, x, t=None):
        imgx, imgy, imgz = self.img_sz
        x = self._append_time_channels(x, t)
        e0 = self.enc0(x)
        e1 = self.enc1(self.down1(e0))
        b = self.bottleneck(self.down2(e1))
        d1 = F.interpolate(b, size=e1.shape[2:], mode="trilinear", align_corners=True)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        d0 = F.interpolate(d1, size=e0.shape[2:], mode="trilinear", align_corners=True)
        d0 = self.dec0(torch.cat([d0, e0], dim=1))
        v = self.out(d0)
        v = v[:, :, :imgx, :imgy, :imgz] * self.velocity_scale
        for _ in range(self.smoothing_pass):
            if self.smoothing_kernel == 'AK':
                v = self.sk(v)
            else:
                v_x = self.sk(v[:, 0, :, :, :].unsqueeze(1))
                v_y = self.sk(v[:, 1, :, :, :].unsqueeze(1))
                v_z = self.sk(v[:, 2, :, :, :].unsqueeze(1))
                v = torch.cat([v_x, v_y, v_z], 1)
        return v


class MonaiUNetTimeNet(ODEF):
    def __init__(self, img_sz, smoothing_kernel, smoothing_win, smoothing_pass,
                 time_channels=1, time_encoding="raw", time_scale=1.0,
                 channels=(16, 32, 64, 128), strides=(2, 2, 2), num_res_units=2, velocity_scale=1.0):
        super(MonaiUNetTimeNet, self).__init__()
        try:
            from monai.networks.nets import UNet
        except ImportError as exc:
            raise ImportError(
                "MONAI is required for --network monai_unet. Install it with `pip install monai` "
                "or add it from requirements.txt."
            ) from exc

        if len(channels) != len(strides) + 1:
            raise ValueError("monai_channels must contain exactly len(monai_strides) + 1 values.")

        self.img_sz = img_sz
        self.spatial_dims = len(img_sz)
        self.time_channels = time_channels
        self.time_encoding = time_encoding
        self.time_scale = time_scale
        self.smoothing_kernel = smoothing_kernel
        self.smoothing_pass = smoothing_pass
        self.velocity_scale = velocity_scale
        self.spatial_multiple = int(np.prod(strides))
        self.unet = UNet(
            spatial_dims=self.spatial_dims,
            in_channels=self.spatial_dims + self.time_channels,
            out_channels=self.spatial_dims,
            channels=tuple(channels),
            strides=tuple(strides),
            num_res_units=num_res_units,
            act="PRELU",
            norm="INSTANCE",
        )

        if self.smoothing_kernel == 'AK':
            self.sk = AveragingKernel(win=smoothing_win, ndim=self.spatial_dims)
        else:
            self.sk = GaussianKernel(win=smoothing_win, nsig=0.1, ndim=self.spatial_dims)

    def _append_time_channels(self, x, t):
        return append_time_channels(x, t, self.time_channels, self.time_encoding, self.time_scale)

    def _smooth_velocity(self, v):
        for _ in range(self.smoothing_pass):
            v = self.sk(v)
        return v

    def _pad_to_unet_multiple(self, x):
        spatial = x.shape[2:]
        pads = []
        for size in reversed(spatial):
            remainder = size % self.spatial_multiple
            pads.extend([0, 0 if remainder == 0 else self.spatial_multiple - remainder])
        return F.pad(x, pads, mode="replicate")

    def forward(self, x, t=None):
        x = self._append_time_channels(x, t)
        x = self._pad_to_unet_multiple(x)
        v = self.unet(x)
        slices = (slice(None), slice(None)) + tuple(slice(0, size) for size in self.img_sz)
        v = v[slices] * self.velocity_scale
        return self._smooth_velocity(v)


class NestedEfficientAttention3D(nn.Module):
    def __init__(self, channels, key_channels=None, value_channels=None, head_count=1):
        super(NestedEfficientAttention3D, self).__init__()
        key_channels = channels if key_channels is None else key_channels
        value_channels = channels if value_channels is None else value_channels
        if key_channels % head_count != 0 or value_channels % head_count != 0:
            raise ValueError("NestedMorph attention channels must be divisible by head_count")
        self.key_channels = key_channels
        self.value_channels = value_channels
        self.head_count = head_count
        self.keys = nn.Conv3d(channels, key_channels, kernel_size=1)
        self.queries = nn.Conv3d(channels, key_channels, kernel_size=1)
        self.values = nn.Conv3d(channels, value_channels, kernel_size=1)
        self.reprojection = nn.Conv3d(value_channels, channels, kernel_size=1)

    def forward(self, x):
        batch, _, depth, height, width = x.shape
        keys = self.keys(x).reshape(batch, self.key_channels, -1)
        queries = self.queries(x).reshape(batch, self.key_channels, -1)
        values = self.values(x).reshape(batch, self.value_channels, -1)
        head_key_channels = self.key_channels // self.head_count
        head_value_channels = self.value_channels // self.head_count
        attended = []
        for i_head in range(self.head_count):
            key = keys[:, i_head * head_key_channels:(i_head + 1) * head_key_channels]
            query = queries[:, i_head * head_key_channels:(i_head + 1) * head_key_channels]
            value = values[:, i_head * head_value_channels:(i_head + 1) * head_value_channels]
            key = F.softmax(key, dim=2)
            query = F.softmax(query, dim=1)
            context = key @ value.transpose(1, 2)
            attended_value = (context.transpose(1, 2) @ query).reshape(
                batch, head_value_channels, depth, height, width
            )
            attended.append(attended_value)
        return self.reprojection(torch.cat(attended, dim=1))


class NestedChannelAttention3D(nn.Module):
    def __init__(self, channels, reduction=8):
        super(NestedChannelAttention3D, self).__init__()
        hidden = max(4, channels // reduction)
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.attn(x)


class NestedMixFFN3D(nn.Module):
    def __init__(self, channels, expansion=4):
        super(NestedMixFFN3D, self).__init__()
        hidden = channels * expansion
        self.net = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.Conv3d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv3d(hidden, channels, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


class NestedDualAttentionBlock3D(nn.Module):
    def __init__(self, channels, head_count=1, ffn_expansion=4):
        super(NestedDualAttentionBlock3D, self).__init__()
        self.norm1 = nn.GroupNorm(1, channels)
        self.efficient_attn = NestedEfficientAttention3D(channels, head_count=head_count)
        self.norm2 = nn.GroupNorm(1, channels)
        self.channel_attn = NestedChannelAttention3D(channels)
        self.norm3 = nn.GroupNorm(1, channels)
        self.ffn = NestedMixFFN3D(channels, expansion=ffn_expansion)

    def forward(self, x):
        x = x + self.efficient_attn(self.norm1(x))
        x = x + self.channel_attn(self.norm2(x))
        x = x + self.ffn(self.norm3(x))
        return x


class NestedLargeKernelAttention3D(nn.Module):
    def __init__(self, channels):
        super(NestedLargeKernelAttention3D, self).__init__()
        self.proj_in = nn.Conv3d(channels, channels, kernel_size=1)
        self.dw5 = nn.Conv3d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.dw7 = nn.Conv3d(channels, channels, kernel_size=7, padding=9, dilation=3, groups=channels)
        self.proj_out = nn.Conv3d(channels, channels, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x):
        shortcut = x
        attn = self.proj_in(x)
        attn = self.act(attn)
        attn = self.dw5(attn)
        attn = self.dw7(attn)
        attn = self.proj_out(attn)
        return shortcut + shortcut * attn


class NestedGatedFusion3D(nn.Module):
    def __init__(self, channels):
        super(NestedGatedFusion3D, self).__init__()
        self.local = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=1),
        )
        self.global_proj = nn.Sequential(
            nn.Conv3d(2, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.selection = nn.Conv3d(channels, 2, kernel_size=1)
        self.proj = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=1),
            nn.GroupNorm(1, channels),
            nn.GELU(),
        )

    def forward(self, decoder, encoder):
        if decoder.shape[2:] != encoder.shape[2:]:
            decoder = F.interpolate(decoder, size=encoder.shape[2:], mode="trilinear", align_corners=True)
        local = self.local(decoder)
        global_context = self.global_proj(torch.cat([
            encoder.mean(dim=1, keepdim=True),
            encoder.max(dim=1, keepdim=True)[0],
        ], dim=1))
        fused = local + encoder * global_context
        weights = F.softmax(self.selection(fused), dim=1)
        dec_weight, enc_weight = weights.split(1, dim=1)
        dec_att = decoder * dec_weight + decoder
        enc_att = encoder * enc_weight + encoder
        interaction = (dec_att * torch.sigmoid(enc_att)) * (enc_att * torch.sigmoid(dec_att))
        return self.proj(interaction) + decoder


class NestedMorphTimeNet(ODEF):
    def __init__(self, img_sz, smoothing_kernel, smoothing_win, smoothing_pass,
                 time_channels=1, time_encoding="raw", time_scale=1.0, channels=(16, 32, 64),
                 head_count=1, blocks_per_stage=1, velocity_scale=1.0):
        super(NestedMorphTimeNet, self).__init__()
        if len(img_sz) != 3:
            raise ValueError("NestedMorphTimeNet is a 3D velocity network; got image shape %s" % (img_sz,))
        if len(channels) != 3:
            raise ValueError("nestedmorph_channels must contain exactly three values")
        self.img_sz = img_sz
        self.time_channels = time_channels
        self.time_encoding = time_encoding
        self.time_scale = time_scale
        self.smoothing_pass = smoothing_pass
        self.velocity_scale = velocity_scale
        in_channels = 3 + self.time_channels
        c0, c1, c2 = channels

        self.patch0 = nn.Conv3d(in_channels, c0, kernel_size=7, stride=1, padding=3)
        self.enc0 = nn.Sequential(*[
            NestedDualAttentionBlock3D(c0, head_count=head_count) for _ in range(blocks_per_stage)
        ])
        self.patch1 = nn.Conv3d(c0, c1, kernel_size=3, stride=2, padding=1)
        self.enc1 = nn.Sequential(*[
            NestedDualAttentionBlock3D(c1, head_count=head_count) for _ in range(blocks_per_stage)
        ])
        self.patch2 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2 = nn.Sequential(*[
            NestedDualAttentionBlock3D(c2, head_count=head_count) for _ in range(blocks_per_stage)
        ])

        self.up1 = nn.Conv3d(c2, c1, kernel_size=1)
        self.fuse1 = NestedGatedFusion3D(c1)
        self.lka1 = NestedLargeKernelAttention3D(c1)
        self.up0 = nn.Conv3d(c1, c0, kernel_size=1)
        self.fuse0 = NestedGatedFusion3D(c0)
        self.lka0 = NestedLargeKernelAttention3D(c0)
        self.out = nn.Conv3d(c0, 3, kernel_size=3, padding=1)
        self.out.weight = nn.Parameter(torch.randn_like(self.out.weight) * 1e-5)
        self.out.bias = nn.Parameter(torch.zeros_like(self.out.bias))

        if smoothing_kernel == 'AK':
            self.sk = AveragingKernel(win=smoothing_win, ndim=3)
        else:
            self.sk = GaussianKernel(win=smoothing_win, nsig=0.1, ndim=3)

    def _smooth_velocity(self, v):
        for _ in range(self.smoothing_pass):
            v = self.sk(v)
        return v

    def forward(self, x, t=None):
        x = append_time_channels(x, t, self.time_channels, self.time_encoding, self.time_scale)
        e0 = self.enc0(self.patch0(x))
        e1 = self.enc1(self.patch1(e0))
        e2 = self.enc2(self.patch2(e1))
        d1 = F.interpolate(self.up1(e2), size=e1.shape[2:], mode="trilinear", align_corners=True)
        d1 = self.lka1(self.fuse1(d1, e1))
        d0 = F.interpolate(self.up0(d1), size=e0.shape[2:], mode="trilinear", align_corners=True)
        d0 = self.lka0(self.fuse0(d0, e0))
        v = self.out(d0)
        slices = (slice(None), slice(None)) + tuple(slice(0, size) for size in self.img_sz)
        v = v[slices] * self.velocity_scale
        return self._smooth_velocity(v)


class PerVoxelMLPNet(ODEF):
    def __init__(self, img_sz, smoothing_kernel, smoothing_win, smoothing_pass,
                 time_channels=1, time_encoding="raw", time_scale=1.0,
                 hidden_channels=128, hidden_layers=4,
                 velocity_scale=1.0, chunk_size=262144):
        super(PerVoxelMLPNet, self).__init__()
        self.img_sz = img_sz
        self.time_channels = time_channels
        self.time_encoding = time_encoding
        self.time_scale = time_scale
        self.smoothing_kernel = smoothing_kernel
        self.smoothing_pass = smoothing_pass
        self.velocity_scale = velocity_scale
        self.chunk_size = chunk_size

        layers = []
        in_features = len(img_sz) + self.time_channels
        for i_layer in range(hidden_layers):
            layers.append(nn.Linear(in_features if i_layer == 0 else hidden_channels, hidden_channels))
            layers.append(nn.SiLU())
        layers.append(nn.Linear(hidden_channels, len(img_sz)))
        self.mlp = nn.Sequential(*layers)

        if self.smoothing_kernel == 'AK':
            self.sk = AveragingKernel(win=smoothing_win, ndim=len(img_sz))
        else:
            self.sk = GaussianKernel(win=smoothing_win, nsig=0.1, ndim=len(img_sz))

    def _time_features(self, num_points, t, dtype, device):
        return make_time_features(num_points, t, self.time_channels, self.time_encoding, dtype, device, self.time_scale)

    def _smooth_velocity(self, v):
        for _ in range(self.smoothing_pass):
            v = self.sk(v)
        return v

    def forward(self, x, t=None):
        batch, channels = x.shape[:2]
        spatial_shape = x.shape[2:]
        permute_order = (0,) + tuple(range(2, x.dim())) + (1,)
        points = x.permute(permute_order).reshape(-1, channels)
        t_features = self._time_features(points.size(0), t, points.dtype, points.device)
        if t_features is not None:
            points = torch.cat([points, t_features], dim=1)

        chunks = []
        for start in range(0, points.size(0), self.chunk_size):
            chunks.append(self.mlp(points[start:start + self.chunk_size]))
        v = torch.cat(chunks, dim=0)
        v = v.view((batch,) + tuple(spatial_shape) + (len(self.img_sz),))
        v = v.permute(0, v.dim() - 1, *range(1, v.dim() - 1))
        slices = (slice(None), slice(None)) + tuple(slice(0, size) for size in self.img_sz)
        v = v[slices]
        return self._smooth_velocity(v * self.velocity_scale)
