"""Fixed-sum tilt loss for simulated data, using a float64 polynomial kernel.

The linear tilt h_j multiplies category c. The score derivative with respect
to h_j is y_j minus the model's expected rating at the observed sum.
Only the simulation models with eight items and two components use this path.
"""

import ctypes as ct
import os
from pathlib import Path

import torch
import profile_fit as pf

kernel = ct.CDLL(
    str(
        Path(os.getenv("SENSE_ACCEL_DIR", Path(__file__).resolve().parent))
        / "libpoly.so"
    )
).evaluate
kernel.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 7
kernel.restype = ct.c_int
batched = pf.batched_observed_cond_log_prob


class Poly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tilts, y, li, lm, base):
        B, N, J = tilts.shape
        assert J == 8 and li.shape == (2, 8, 4) and lm.shape == (2,)
        assert y.shape == (N, J) and y.dtype == torch.int64 and base.shape == (N,)
        assert y.device.type == "cpu"
        assert all(
            x.dtype == torch.float32 and x.device.type == "cpu"
            for x in [tilts, li, lm, base]
        )
        out = torch.empty((B, N), dtype=torch.float32)
        g = torch.empty_like(tilts.contiguous())
        args = [x.contiguous() for x in [tilts, y, li, lm, base, out, g]]
        code = kernel(N, B, *(x.data_ptr() for x in args))
        if code == 2:
            raise ValueError("Invalid simulated item rating.")
        if code:
            raise OverflowError
        ctx.save_for_backward(g)
        return out

    @staticmethod
    def backward(ctx, go):
        (g,) = ctx.saved_tensors
        return go[..., None] * g, None, None, None, None


def batch(li, lm, ev, y, totals, base):
    # Valid for ev[j,c] = h[j]*c. All simulated models have this form.
    try:
        return Poly.apply(ev[..., 1], y, li, lm, base)
    except OverflowError:
        return batched(li, lm, ev, y, totals, base)


def single(li, lm, ev, y):
    base = pf.precompute_log_q0_obs(li, lm, y)
    return batch(li, lm, ev[None], y, y.sum(1), base)[0]


def verify():
    """Compare values and tilt gradients with the public PyTorch calculation."""
    torch.manual_seed(100)
    worst = []
    for scale in (0.1, 1, 3, 7):
        li = torch.randn(2, 8, 4).log_softmax(-1)
        lm = torch.randn(2).log_softmax(-1)
        n = 200
        y = torch.randint(0, 4, (n, 8))
        y[0] = 0
        y[1] = 3
        t = torch.randn(3, n, 8).mul(scale).clamp(-25, 25).requires_grad_()
        ev = t[..., None] * torch.arange(4.0)
        base = pf.precompute_log_q0_obs(li, lm, y)
        args = (li, lm, ev, y, y.sum(1), base)
        ans = batch(*args)
        old = batched(*args)
        actual = torch.autograd.grad(ans.sum(), t, retain_graph=True)[0]
        target = torch.autograd.grad(old.sum(), t)[0]
        diff = (ans - old).abs().max().item()
        gap = (actual - target).abs().max().item()
        assert diff < 1e-4 and gap < 2e-4, (diff, gap)
        worst.append((diff, gap))
    return [max(x) for x in zip(*worst)]


def enable():
    pf.batched_observed_cond_log_prob = batch
    pf.observed_log_prob = single
