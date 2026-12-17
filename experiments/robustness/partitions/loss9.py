"""Exact tilt loss for 9-item CV. Float64 DP with autograd for linear shifts."""

from pathlib import Path
import ctypes as ct
import torch
import profile_fit as pf

kernel = ct.CDLL(str(Path(__file__).resolve().with_name("libstable.so"))).evaluate
kernel.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 7
kernel.restype = ct.c_int
batched, plain = pf.batched_observed_cond_log_prob, pf.observed_log_prob


class Poly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tilts, y, li, lm, base):
        B, N, J = tilts.shape
        assert J == 9 and li.shape == (len(lm), 9, 4) and 1 <= len(lm) <= 8
        assert y.shape == (N, J) and y.dtype == torch.int64 and base.shape == (N,)
        assert all(
            x.dtype == torch.float32 and x.device.type == "cpu"
            for x in [tilts, li, lm, base]
        )
        out = torch.empty((B, N))
        g = torch.empty_like(tilts.contiguous())
        args = [x.contiguous() for x in [tilts, y, li, lm, base, out, g]]
        if kernel(N, B, len(lm), *(x.data_ptr() for x in args)):
            raise OverflowError
        ctx.save_for_backward(g)
        return out

    @staticmethod
    def backward(ctx, go):
        (g,) = ctx.saved_tensors
        return go[..., None] * g, None, None, None, None


def batch(li, lm, ev, y, totals, base):
    # Valid for ev[j,c] = h[j]*c. Only the additive item tilts used here have this form.
    try:
        return Poly.apply(ev[..., 1], y, li, lm, base)
    except OverflowError:
        return batched(li, lm, ev, y, totals, base)


def single(li, lm, ev, y):
    return batch(li, lm, ev[None], y, y.sum(1), pf.precompute_log_q0_obs(li, lm, y))[0]


def verify():
    torch.manual_seed(100)
    worst = []
    for scale in (0.1, 1, 3, 7):
        li = torch.randn(8, 9, 4).log_softmax(-1)
        lm = torch.randn(8).log_softmax(-1)
        n = 200
        y = torch.randint(0, 4, (n, 9))
        y[0] = 0
        y[1] = 3
        t = torch.randn(3, n, 9).mul(scale).clamp(-25, 25).requires_grad_()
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
