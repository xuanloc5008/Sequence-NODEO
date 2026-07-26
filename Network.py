import math

import numpy as np
import scipy.stats as st
import torch
import torch.nn.functional as F
from torch import nn

from NeuralODE import ODEF


class GaussianKernel(torch.nn.Module):
    def __init__(self, win=11, nsig=0.1):
        super(GaussianKernel, self).__init__()
        self.win = win
        self.nsig = nsig
        kernel_x, kernel_y, kernel_z = self.gkern1D_xyz(self.win, self.nsig)
        kernel = kernel_x * kernel_y * kernel_z
        self.register_buffer("kernel_x", kernel_x)
        self.register_buffer("kernel_y", kernel_y)
        self.register_buffer("kernel_z", kernel_z)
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
        # Apply Gaussian by 3D kernel
        x = F.conv3d(x, self.kernel, padding=pad)
        return x


class AveragingKernel(torch.nn.Module):
    def __init__(self, win=11):
        super(AveragingKernel, self).__init__()
        self.win = win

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
        return self.window_averaging(v)


class BrainNet(ODEF):
    def __init__(self, img_sz, smoothing_kernel, smoothing_win, smoothing_pass, ds, bs, time_channels=0):
        super(BrainNet, self).__init__()
        padding_mode = 'replicate'
        bias = True
        self.ds = ds
        self.bs = bs
        self.img_sz = img_sz
        self.smoothing_kernel = smoothing_kernel
        self.smoothing_pass = smoothing_pass
        self.time_channels = time_channels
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
            self.sk = AveragingKernel(win=smoothing_win)
        else:
            self.sk = GaussianKernel(win=smoothing_win, nsig=0.1)

    def _append_time_channels(self, x, t):
        if self.time_channels == 0:
            return x
        if t is None:
            t = torch.zeros((), dtype=x.dtype, device=x.device)
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(())
        channels = []
        if self.time_channels >= 1:
            channels.append(torch.ones_like(x[:, :1]) * t)
        if self.time_channels >= 2:
            channels.append(torch.ones_like(x[:, :1]) * torch.sin(t))
        if self.time_channels >= 3:
            channels.append(torch.ones_like(x[:, :1]) * torch.cos(t))
        while len(channels) < self.time_channels:
            channels.append(torch.ones_like(x[:, :1]) * (t ** (len(channels) + 1)))
        return torch.cat([x] + channels[:self.time_channels], dim=1)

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
                 time_channels=3, base_channels=16, velocity_scale=1.0):
        super(ConvTimeNet, self).__init__()
        self.img_sz = img_sz
        self.time_channels = time_channels
        self.smoothing_kernel = smoothing_kernel
        self.smoothing_pass = smoothing_pass
        self.velocity_scale = velocity_scale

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
            self.sk = AveragingKernel(win=smoothing_win)
        else:
            self.sk = GaussianKernel(win=smoothing_win, nsig=0.1)

    def _append_time_channels(self, x, t):
        if self.time_channels == 0:
            return x
        if t is None:
            t = torch.zeros((), dtype=x.dtype, device=x.device)
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(())
        channels = []
        if self.time_channels >= 1:
            channels.append(torch.ones_like(x[:, :1]) * t)
        if self.time_channels >= 2:
            channels.append(torch.ones_like(x[:, :1]) * torch.sin(t))
        if self.time_channels >= 3:
            channels.append(torch.ones_like(x[:, :1]) * torch.cos(t))
        while len(channels) < self.time_channels:
            channels.append(torch.ones_like(x[:, :1]) * (t ** (len(channels) + 1)))
        return torch.cat([x] + channels[:self.time_channels], dim=1)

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
                 time_channels=3, channels=(16, 32, 64, 128), strides=(2, 2, 2),
                 num_res_units=2, velocity_scale=1.0):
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
        self.time_channels = time_channels
        self.smoothing_kernel = smoothing_kernel
        self.smoothing_pass = smoothing_pass
        self.velocity_scale = velocity_scale
        self.unet = UNet(
            spatial_dims=3,
            in_channels=3 + self.time_channels,
            out_channels=3,
            channels=tuple(channels),
            strides=tuple(strides),
            num_res_units=num_res_units,
            act="PRELU",
            norm="INSTANCE",
        )

        if self.smoothing_kernel == 'AK':
            self.sk = AveragingKernel(win=smoothing_win)
        else:
            self.sk = GaussianKernel(win=smoothing_win, nsig=0.1)

    def _append_time_channels(self, x, t):
        if self.time_channels == 0:
            return x
        if t is None:
            t = torch.zeros((), dtype=x.dtype, device=x.device)
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(())
        channels = []
        if self.time_channels >= 1:
            channels.append(torch.ones_like(x[:, :1]) * t)
        if self.time_channels >= 2:
            channels.append(torch.ones_like(x[:, :1]) * torch.sin(t))
        if self.time_channels >= 3:
            channels.append(torch.ones_like(x[:, :1]) * torch.cos(t))
        while len(channels) < self.time_channels:
            channels.append(torch.ones_like(x[:, :1]) * (t ** (len(channels) + 1)))
        return torch.cat([x] + channels[:self.time_channels], dim=1)

    def _smooth_velocity(self, v):
        for _ in range(self.smoothing_pass):
            if self.smoothing_kernel == 'AK':
                v = self.sk(v)
            else:
                v_x = self.sk(v[:, 0, :, :, :].unsqueeze(1))
                v_y = self.sk(v[:, 1, :, :, :].unsqueeze(1))
                v_z = self.sk(v[:, 2, :, :, :].unsqueeze(1))
                v = torch.cat([v_x, v_y, v_z], 1)
        return v

    def forward(self, x, t=None):
        imgx, imgy, imgz = self.img_sz
        x = self._append_time_channels(x, t)
        v = self.unet(x)
        v = v[:, :, :imgx, :imgy, :imgz] * self.velocity_scale
        return self._smooth_velocity(v)


class PerVoxelMLPNet(ODEF):
    def __init__(self, img_sz, smoothing_kernel, smoothing_win, smoothing_pass,
                 time_channels=3, hidden_channels=128, hidden_layers=4,
                 velocity_scale=1.0, chunk_size=262144):
        super(PerVoxelMLPNet, self).__init__()
        self.img_sz = img_sz
        self.time_channels = time_channels
        self.smoothing_kernel = smoothing_kernel
        self.smoothing_pass = smoothing_pass
        self.velocity_scale = velocity_scale
        self.chunk_size = chunk_size

        layers = []
        in_features = 3 + self.time_channels
        for i_layer in range(hidden_layers):
            layers.append(nn.Linear(in_features if i_layer == 0 else hidden_channels, hidden_channels))
            layers.append(nn.SiLU())
        layers.append(nn.Linear(hidden_channels, 3))
        self.mlp = nn.Sequential(*layers)

        if self.smoothing_kernel == 'AK':
            self.sk = AveragingKernel(win=smoothing_win)
        else:
            self.sk = GaussianKernel(win=smoothing_win, nsig=0.1)

    def _time_features(self, num_points, t, dtype, device):
        if self.time_channels == 0:
            return None
        if t is None:
            t = torch.zeros((), dtype=dtype, device=device)
        t = torch.as_tensor(t, dtype=dtype, device=device).reshape(())
        features = []
        if self.time_channels >= 1:
            features.append(torch.ones(num_points, 1, dtype=dtype, device=device) * t)
        if self.time_channels >= 2:
            features.append(torch.ones(num_points, 1, dtype=dtype, device=device) * torch.sin(t))
        if self.time_channels >= 3:
            features.append(torch.ones(num_points, 1, dtype=dtype, device=device) * torch.cos(t))
        while len(features) < self.time_channels:
            features.append(torch.ones(num_points, 1, dtype=dtype, device=device) * (t ** (len(features) + 1)))
        return torch.cat(features[:self.time_channels], dim=1)

    def _smooth_velocity(self, v):
        for _ in range(self.smoothing_pass):
            if self.smoothing_kernel == 'AK':
                v = self.sk(v)
            else:
                v_x = self.sk(v[:, 0, :, :, :].unsqueeze(1))
                v_y = self.sk(v[:, 1, :, :, :].unsqueeze(1))
                v_z = self.sk(v[:, 2, :, :, :].unsqueeze(1))
                v = torch.cat([v_x, v_y, v_z], 1)
        return v

    def forward(self, x, t=None):
        batch, channels, imgx, imgy, imgz = x.shape
        points = x.permute(0, 2, 3, 4, 1).reshape(-1, channels)
        t_features = self._time_features(points.size(0), t, points.dtype, points.device)
        if t_features is not None:
            points = torch.cat([points, t_features], dim=1)

        chunks = []
        for start in range(0, points.size(0), self.chunk_size):
            chunks.append(self.mlp(points[start:start + self.chunk_size]))
        v = torch.cat(chunks, dim=0)
        v = v.view(batch, imgx, imgy, imgz, 3).permute(0, 4, 1, 2, 3)
        v = v[:, :, :self.img_sz[0], :self.img_sz[1], :self.img_sz[2]]
        return self._smooth_velocity(v * self.velocity_scale)
