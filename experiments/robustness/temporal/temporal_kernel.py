"""Optional CPU acceleration for 9-item full-precision shift gradients."""

import ctypes as ct
import os
from pathlib import Path
import torch

lib = ct.CDLL(
    str(
        Path(os.getenv("SENSE_ACCEL_DIR", Path(__file__).resolve().parent))
        / "libtemporal.so"
    )
).evaluate
lib.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 7
lib.restype = ct.c_int


class ShiftLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b, y, li, lm):
        n, j = b.shape
        assert j == 9 and li.shape == (len(lm), 9, 4) and 1 <= len(lm) <= 8
        assert (
            y.shape == b.shape
            and y.dtype == torch.int64
            and 0 <= y.min()
            and y.max() <= 3
        )
        assert all(
            x.dtype == torch.float64 and x.device.type == "cpu" for x in (b, li, lm)
        )
        out = torch.empty(n, dtype=torch.float64)
        g = torch.empty_like(b.contiguous())
        args = [x.contiguous() for x in (b, y, li, lm, torch.zeros_like(out), out, g)]
        if lib(n, 1, len(lm), *(x.data_ptr() for x in args)):
            raise OverflowError
        ctx.save_for_backward(g)
        return -out

    @staticmethod
    def backward(ctx, go):
        (g,) = ctx.saved_tensors
        return -go[:, None] * g, None, None, None


def fast_loss(data, b):
    return ShiftLoss.apply(b, data["y"], data["li"], data["lm"])
