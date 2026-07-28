import torch
import torch.nn.functional as F

class NCC(torch.nn.Module):
    """
    NCC with cumulative sum implementation for acceleration. local (over window) normalized cross correlation.
    """

    def __init__(self, win=21, eps=1e-5):
        super(NCC, self).__init__()
        self.eps = eps
        self.win = win
        self.win_raw = win

    def window_sum_cs3D(self, I, win_size):
        half_win = int(win_size / 2)
        pad = [half_win + 1, half_win] * 3

        I_padded = F.pad(I, pad=pad, mode='constant', value=0)  # [x+pad, y+pad, z+pad]

        # Run the cumulative sum across all 3 dimensions
        I_cs_x = torch.cumsum(I_padded, dim=2)
        I_cs_xy = torch.cumsum(I_cs_x, dim=3)
        I_cs_xyz = torch.cumsum(I_cs_xy, dim=4)

        x, y, z = I.shape[2:]

        # Use subtraction to calculate the window sum
        I_win = I_cs_xyz[:, :, win_size:, win_size:, win_size:] \
                - I_cs_xyz[:, :, win_size:, win_size:, :z] \
                - I_cs_xyz[:, :, win_size:, :y, win_size:] \
                - I_cs_xyz[:, :, :x, win_size:, win_size:] \
                + I_cs_xyz[:, :, win_size:, :y, :z] \
                + I_cs_xyz[:, :, :x, win_size:, :z] \
                + I_cs_xyz[:, :, :x, :y, win_size:] \
                - I_cs_xyz[:, :, :x, :y, :z]

        return I_win

    def window_sum_conv(self, I, win_size):
        spatial_dims = I.dim() - 2
        if spatial_dims == 2:
            weight = torch.ones((1, 1, win_size, win_size), dtype=I.dtype, device=I.device)
            return F.conv2d(I, weight, padding=win_size // 2)
        if spatial_dims == 3:
            return self.window_sum_cs3D(I, win_size)
        raise ValueError("NCC expects 2D or 3D tensors, got %d spatial dimensions" % spatial_dims)

    def forward(self, I, J):
        # compute CC squares
        I = I.double()
        J = J.double()

        I2 = I * I
        J2 = J * J
        IJ = I * J

        # compute local sums via cumsum trick
        I_sum_cs = self.window_sum_conv(I, self.win)
        J_sum_cs = self.window_sum_conv(J, self.win)
        I2_sum_cs = self.window_sum_conv(I2, self.win)
        J2_sum_cs = self.window_sum_conv(J2, self.win)
        IJ_sum_cs = self.window_sum_conv(IJ, self.win)

        win_size_cs = (self.win * 1.) ** (I.dim() - 2)

        u_I_cs = I_sum_cs / win_size_cs
        u_J_cs = J_sum_cs / win_size_cs

        cross_cs = IJ_sum_cs - u_J_cs * I_sum_cs - u_I_cs * J_sum_cs + u_I_cs * u_J_cs * win_size_cs
        I_var_cs = I2_sum_cs - 2 * u_I_cs * I_sum_cs + u_I_cs * u_I_cs * win_size_cs
        J_var_cs = J2_sum_cs - 2 * u_J_cs * J_sum_cs + u_J_cs * u_J_cs * win_size_cs

        cc_cs = cross_cs * cross_cs / (I_var_cs * J_var_cs + self.eps)
        cc2 = cc_cs  # cross correlation squared

        # return negative cc.
        return 1. - torch.mean(cc2).float()

def JacboianDet(J):
    if J.size(-1) not in (2, 3):
        if J.dim() == 4:
            J = J.permute(0, 2, 3, 1)
        else:
            J = J.permute(0, 2, 3, 4, 1)
    J = J + 1
    J = J / 2.
    spatial_dims = J.size(-1)
    if spatial_dims == 2:
        scale_factor = torch.tensor([J.size(1), J.size(2)]).to(J).view(1, 1, 1, 2) * 1.
        J = J * scale_factor
        dy = J[:, 1:, :-1, :] - J[:, :-1, :-1, :]
        dx = J[:, :-1, 1:, :] - J[:, :-1, :-1, :]
        return dx[:, :, :, 0] * dy[:, :, :, 1] - dx[:, :, :, 1] * dy[:, :, :, 0]

    scale_factor = torch.tensor([J.size(1), J.size(2), J.size(3)]).to(J).view(1, 1, 1, 1, 3) * 1.
    J = J * scale_factor

    dy = J[:, 1:, :-1, :-1, :] - J[:, :-1, :-1, :-1, :]
    dx = J[:, :-1, 1:, :-1, :] - J[:, :-1, :-1, :-1, :]
    dz = J[:, :-1, :-1, 1:, :] - J[:, :-1, :-1, :-1, :]

    Jdet0 = dx[:, :, :, :, 0] * (dy[:, :, :, :, 1] * dz[:, :, :, :, 2] - dy[:, :, :, :, 2] * dz[:, :, :, :, 1])
    Jdet1 = dx[:, :, :, :, 1] * (dy[:, :, :, :, 0] * dz[:, :, :, :, 2] - dy[:, :, :, :, 2] * dz[:, :, :, :, 0])
    Jdet2 = dx[:, :, :, :, 2] * (dy[:, :, :, :, 0] * dz[:, :, :, :, 1] - dy[:, :, :, :, 1] * dz[:, :, :, :, 0])

    Jdet = Jdet0 - Jdet1 + Jdet2
    return Jdet

def neg_Jdet_loss(J, eps=1e-6):
    Jdet = JacboianDet(J)
    selected_neg_Jdet = F.relu(-(Jdet + eps))
    return torch.mean(selected_neg_Jdet ** 2)

def jacobian_volume_loss(J):
    Jdet = JacboianDet(J)
    return torch.mean(torch.abs(torch.abs(Jdet) - 1.0))

def smoothloss_loss(df):
    terms = []
    for dim in range(2, df.dim()):
        if df.size(dim) <= 1:
            continue
        forward = [slice(None)] * df.dim()
        backward = [slice(None)] * df.dim()
        forward[dim] = slice(1, None)
        backward[dim] = slice(None, -1)
        terms.append(((df[tuple(forward)] - df[tuple(backward)]) ** 2).mean())
    if len(terms) == 0:
        return torch.zeros((), dtype=df.dtype, device=df.device)
    return sum(terms)

def magnitude_loss(all_v):
    return torch.mean(torch.sum(all_v * all_v, dim=2))
