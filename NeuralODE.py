import numpy as np
import torch
from torch import Tensor
from torch import nn


ESRK15_A = (
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.0243586417803786, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0258303808904268, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0667956303329210, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0140960387721938, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0412105997557866, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0149469583607297, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.414086419082813, 0, 0, 0, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.00395908281378477, 0, 0, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.480561088337756, 0, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.00661245794721050, 0.319660987317690, 0, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.00661245794721050, 0.216746869496930, 0.00668808071535874, 0, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.00661245794721050, 0.216746869496930, 0, 0.0374638233561973, 0, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.00661245794721050, 0.216746869496930, 0, 0.422645975498266, 0.439499983548480, 0, 0),
    (0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.0358989324994081, 0.00661245794721050, 0.216746869496930, 0, 0.422645975498266, 0.0327614907498598, 0.367805790222090, 0),
)
ESRK15_B = (
    0.035898932499408134, 0.035898932499408134, 0.035898932499408134,
    0.035898932499408134, 0.035898932499408134, 0.035898932499408134,
    0.035898932499408134, 0.035898932499408134, 0.006612457947210495,
    0.21674686949693006, 0.0, 0.42264597549826616,
    0.03276149074985981, 0.0330623263939421, 0.0009799086295048407,
)
ESRK15_C = tuple(sum(row) for row in ESRK15_A)


def _esrk15_coefficients(device, dtype):
    a = torch.tensor(ESRK15_A, device=device, dtype=dtype)
    b = torch.tensor(ESRK15_B, device=device, dtype=dtype)
    c = torch.tensor(ESRK15_C, device=device, dtype=dtype)
    return a, b, c


def _is_nonzero(value):
    return abs(float(value)) > 0.0


def RK(z0, n_steps, f, h):
    '''
    4th Order Runge Kutta Numerical Solver
    Input:
      z0: initial condition
      t0: initial time (not actual time, but the index of time)
      n_steps: the number of steps to integrate
      f: vector field
      h: step size
    Return:
      z: the state after n_steps
    '''
    z = z0
    for i in range(int(n_steps)):
        k1 = h * f(z)
        k2 = h * f(z + 0.5 * k1)
        k3 = h * f(z + 0.5 * k2)
        k4 = h * f(z + k3)
        z = z + (1.0 / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return z


RK4 = RK


def ERK(z0, n_steps, f, h):
    '''
    15-stage extended-stability explicit Runge-Kutta solver from
    "Extended-stability Runge-Kutta solvers for Neural ODE".
    '''
    z = z0
    a, b, _ = _esrk15_coefficients(z0.device, z0.dtype)
    stages = b.numel()
    for _ in range(int(n_steps)):
        k = []
        for i in range(stages):
            z_stage = z
            if i > 0:
                acc = None
                for j in range(i):
                    if _is_nonzero(a[i, j]):
                        term = a[i, j] * k[j]
                        acc = term if acc is None else acc + term
                if acc is not None:
                    z_stage = z + h * acc
            k.append(f(z_stage))
        z = z + h * sum(b[i] * k[i] for i in range(stages) if _is_nonzero(b[i]))
    return z

def Euler(z0, n_steps, f, step_size):
    '''
    Simplest Euler ODE initial value solver
    Input:
      z0: initial condition
      t0: initial time (not actual time, but the index of time)
      n_steps: the number of steps to integrate
      f: input phi -> output vector field
      h: step size
    Return:
      z: the state after n_steps
    '''
    z = z0
    for i_step in range(int(n_steps)):
        z = z + step_size * f(z)
    return z

def _call_func(func, z, t):
    try:
        return func(z, t)
    except TypeError:
        return func(z)


def Euler_time(z0, t0, t1, steps, func, step_size, return_velocities=False):
    z = z0
    velocities = []
    dt = (t1 - t0) / steps
    for i_step in range(steps):
        t_cur = t0 + dt * i_step
        v = _call_func(func, z, t_cur)
        z = z + step_size * dt * v
        if return_velocities:
            velocities.append(v)
    if return_velocities:
        return z, velocities
    return z


def RK_time(z0, t0, t1, steps, func, step_size, return_velocities=False):
    z = z0
    velocities = []
    dt = (t1 - t0) / steps
    h = step_size * dt
    for i_step in range(steps):
        t_cur = t0 + dt * i_step
        k1 = _call_func(func, z, t_cur)
        k2 = _call_func(func, z + 0.5 * h * k1, t_cur + 0.5 * dt)
        k3 = _call_func(func, z + 0.5 * h * k2, t_cur + 0.5 * dt)
        k4 = _call_func(func, z + h * k3, t_cur + dt)
        v = (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        z = z + h * v
        if return_velocities:
            velocities.append(v)
    if return_velocities:
        return z, velocities
    return z


RK4_time = RK_time


def ERK_time(z0, t0, t1, steps, func, step_size, return_velocities=False):
    z = z0
    velocities = []
    dt = (t1 - t0) / steps
    h = step_size * dt
    a, b, c = _esrk15_coefficients(z0.device, z0.dtype)
    stages = b.numel()
    for i_step in range(steps):
        t_cur = t0 + dt * i_step
        k = []
        for i in range(stages):
            z_stage = z
            if i > 0:
                acc = None
                for j in range(i):
                    if _is_nonzero(a[i, j]):
                        term = a[i, j] * k[j]
                        acc = term if acc is None else acc + term
                if acc is not None:
                    z_stage = z + h * acc
            k.append(_call_func(func, z_stage, t_cur + c[i] * dt))
        v = sum(b[i] * k[i] for i in range(stages) if _is_nonzero(b[i]))
        z = z + h * v
        if return_velocities:
            velocities.append(v)
    if return_velocities:
        return z, velocities
    return z


def _select_solver(ode_solve, time_dependent=False):
    solvers = {
        'Euler': Euler_time if time_dependent else Euler,
        'RK': ERK_time if time_dependent else ERK,
        'ERK': ERK_time if time_dependent else ERK,
        'ESRK': ERK_time if time_dependent else ERK,
        'RK4': RK4_time if time_dependent else RK4,
    }
    try:
        return solvers[ode_solve]
    except KeyError:
        valid = ', '.join(solvers)
        raise ValueError(f"Unknown ODE solver {ode_solve!r}. Expected one of: {valid}.")

class ODEF(nn.Module):
    def forward_with_grad(self, z, grad_outputs):
        """Compute f and a df/dz, a df/dp, a df/dt"""
        batch_size = z.shape[0]
        out = self.forward(z)

        a = grad_outputs
        adfdz, *adfdp = torch.autograd.grad(
            # concatenating tuples
            (out,), (z,) + tuple(self.parameters()), grad_outputs=(a),
            allow_unused=True, retain_graph=True
        )
        # grad method automatically sums gradients for batch items, we have to expand them back
        if adfdp is not None:
            adfdp = torch.cat([p_grad.flatten() for p_grad in adfdp]).unsqueeze(
                0)  # unsqueeze(0) add dimension 1 to the position 0
            adfdp = adfdp.expand(batch_size, -1) / batch_size  # passing -1 does not change dimension in that position
        return out, adfdz, adfdp

    def flatten_parameters(self):
        p_shapes = []
        flat_parameters = []
        for p in self.parameters():
            p_shapes.append(p.size())
            flat_parameters.append(p.flatten())
        return torch.cat(flat_parameters)


class ODEAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z0, t, flat_parameters, func, ode_solve, STEP_SIZE):
        assert isinstance(func, ODEF)
        bs, *z_shape = z0.size()
        time_len = t.size(0)

        with torch.no_grad():
            # initialize z to len of time and type of z0
            z = torch.zeros(time_len, bs, *z_shape).to(z0)
            z[0] = z0
            # solving throughout time
            for i_t in range(time_len - 1):
                # z0 updated to next step
                z0 = ode_solve(z0, torch.abs(t[i_t + 1] - t[i_t]), func, STEP_SIZE)
                z[i_t + 1] = z0

        ctx.func = func
        ctx.save_for_backward(t, z.clone(), flat_parameters)
        ctx.ode_solve = ode_solve
        ctx.STEP_SIZE = STEP_SIZE
        return z

    @staticmethod
    def backward(ctx, dLdz):
        """
        dLdz shape: time_len, batch_size, *z_shape
        """
        func = ctx.func
        t, z, flat_parameters = ctx.saved_tensors
        time_len, bs, *z_shape = z.size()
        n_dim = np.prod(z_shape)
        n_params = flat_parameters.size(0)
        ode_solve = ctx.ode_solve
        STEP_SIZE = ctx.STEP_SIZE

        # Dynamics of augmented system to be calculated backwards in time
        def augmented_dynamics(aug_z_i):
            """
            tensors here are temporal slices
            t_i - is tensor with size: bs, 1
            aug_z_i - is tensor with size: bs, n_dim*2 + n_params + 1
            """
            z_i, a = aug_z_i[:, :n_dim], aug_z_i[:, n_dim:2 * n_dim]  # ignore parameters and time
            # Unflatten z and a
            z_i = z_i.view(bs, *z_shape)
            a = a.view(bs, *z_shape)

            with torch.set_grad_enabled(True):
                z_i = z_i.detach().requires_grad_(True)
                func_eval, adfdz, adfdp = func.forward_with_grad(z_i, grad_outputs=a)  # bs, *z_shape
                adfdz = adfdz.to(z_i) if adfdz is not None else torch.zeros(bs, *z_shape).to(z_i)
                adfdp = adfdp.to(z_i) if adfdp is not None else torch.zeros(bs, n_params).to(z_i)

            # Flatten f and adfdz
            func_eval = func_eval.view(bs, n_dim)
            adfdz = adfdz.view(bs, n_dim)
            return torch.cat((func_eval, -adfdz, -adfdp), dim=1)

        dLdz = dLdz.view(time_len, bs, n_dim)  # flatten dLdz for convenience

        with torch.no_grad():
            ## Create placeholders for output gradients
            # Prev computed backwards adjoints to be adjusted by direct gradients
            adj_z = torch.zeros(bs, n_dim).to(dLdz)
            adj_p = torch.zeros(bs, n_params).to(dLdz)
            # In contrast to z and p we need to return gradients for all times
            # adj_t = torch.zeros(time_len, bs, 1).to(dLdz)
            for i_t in range(time_len - 1, 0, -1):
                z_i = z[i_t]
                t_i = t[i_t]
                # f_i = func(z_i).view(bs, n_dim)
                # Compute direct gradients
                dLdz_i = dLdz[i_t]
                # Adjusting adjoints with direct gradients
                adj_z += dLdz_i

                # Pack augmented variable
                aug_z = torch.cat((z_i.view(bs, n_dim), adj_z, torch.zeros(bs, n_params).to(z)), dim=-1)

                # Solve augmented system backwards
                aug_ans = ode_solve(aug_z, torch.abs(t_i - t[i_t - 1]), augmented_dynamics, -STEP_SIZE)

                # Unpack solved backwards augmented system
                adj_z[:] = aug_ans[:, n_dim:2 * n_dim]
                adj_p[:] += aug_ans[:, 2 * n_dim:2 * n_dim + n_params]

                del aug_z, aug_ans

            ## Adjust 0 time adjoint with direct gradients
            # Compute direct gradients
            dLdz_0 = dLdz[0]

            # Adjust adjoints
            adj_z += dLdz_0
        return adj_z.view(bs, *z_shape), None, adj_p, None, None, None


class NeuralODE(nn.Module):
    def __init__(self, func, ode_solve, STEP_SIZE):
        super(NeuralODE, self).__init__()
        assert isinstance(func, ODEF)
        self.func = func
        self.ode_solve = _select_solver(ode_solve)
        self.STEP_SIZE = STEP_SIZE

    def forward(self, z0, t=Tensor([0., 1.]), return_whole_sequence=False):
        t = t.to(z0)
        z = ODEAdjoint.apply(z0, t, self.func.flatten_parameters(), self.func, self.ode_solve, self.STEP_SIZE)
        if return_whole_sequence:
            return z
        else:
            return z[-1]


class SequentialODEAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z0, frame_times, flat_parameters, func, ode_solve, steps_per_interval, step_size):
        assert isinstance(func, ODEF)
        time_len = frame_times.size(0)

        with torch.no_grad():
            z = torch.zeros(time_len, *z0.size()).to(z0)
            z[0] = z0
            z_i = z0
            for i_t in range(time_len - 1):
                z_i = ode_solve(z_i, frame_times[i_t], frame_times[i_t + 1], steps_per_interval, func, step_size)
                z[i_t + 1] = z_i

        ctx.func = func
        ctx.ode_solve = ode_solve
        ctx.steps_per_interval = steps_per_interval
        ctx.step_size = step_size
        ctx.save_for_backward(frame_times, z, flat_parameters)
        return z

    @staticmethod
    def backward(ctx, dLdz):
        func = ctx.func
        ode_solve = ctx.ode_solve
        steps_per_interval = ctx.steps_per_interval
        step_size = ctx.step_size
        frame_times, z, flat_parameters = ctx.saved_tensors
        params = tuple(func.parameters())
        adj_z = dLdz[-1]
        adj_p = [torch.zeros_like(p) for p in params]

        for i_t in range(frame_times.size(0) - 2, -1, -1):
            z_start = z[i_t].detach().requires_grad_(True)
            with torch.enable_grad():
                z_end = ode_solve(
                    z_start,
                    frame_times[i_t],
                    frame_times[i_t + 1],
                    steps_per_interval,
                    func,
                    step_size,
                )
            grads = torch.autograd.grad(
                z_end,
                (z_start,) + params,
                grad_outputs=adj_z,
                allow_unused=True,
                retain_graph=False,
            )
            adj_z = grads[0] if grads[0] is not None else torch.zeros_like(z_start)
            for i_param, grad in enumerate(grads[1:]):
                if grad is not None:
                    adj_p[i_param] = adj_p[i_param] + grad
            adj_z = adj_z + dLdz[i_t]

        flat_grad = torch.cat([g.flatten() for g in adj_p]).to(flat_parameters)
        return adj_z, None, flat_grad, None, None, None, None


class SequentialNeuralODE(nn.Module):
    def __init__(self, func, steps_per_interval=1, step_size=0.001, ode_solve='Euler', use_adjoint=True):
        super(SequentialNeuralODE, self).__init__()
        assert isinstance(func, ODEF)
        self.func = func
        self.steps_per_interval = max(1, int(steps_per_interval))
        self.step_size = step_size
        self.ode_solve_name = ode_solve
        self.ode_solve = _select_solver(ode_solve, time_dependent=True)
        self.use_adjoint = use_adjoint

    def forward(self, z0, frame_times):
        """
        Sequence-aware ODE registration over all observation times.
        The same parameter set is reused across all frame intervals.
        """
        frame_times = frame_times.to(z0)
        if self.use_adjoint:
            states = SequentialODEAdjoint.apply(
                z0,
                frame_times,
                self.func.flatten_parameters(),
                self.func,
                self.ode_solve,
                self.steps_per_interval,
                self.step_size,
            )
            dt_shape = (-1,) + (1,) * (states.dim() - 1)
            velocities = (states[1:] - states[:-1]) / (frame_times[1:] - frame_times[:-1]).view(dt_shape)
            return states, velocities

        z = z0
        states = [z0]
        velocities = []
        for i_t in range(frame_times.size(0) - 1):
            t0 = frame_times[i_t]
            t1 = frame_times[i_t + 1]
            z, interval_velocities = self.ode_solve(
                z,
                t0,
                t1,
                self.steps_per_interval,
                self.func,
                self.step_size,
                return_velocities=True,
            )
            velocities.extend(interval_velocities)
            states.append(z)
        return torch.stack(states, dim=0), torch.stack(velocities, dim=0)
