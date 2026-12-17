"""Compare accelerated losses and gradients with the reference on simulated data."""

import torch
from temporal_kernel import fast_loss
from temporal_fit import log_loss

torch.manual_seed(42)
for k in [1, 2, 4, 8]:
    n = 600
    d = dict(
        y=torch.randint(0, 4, (n, 9)),
        li=torch.randn(k, 9, 4, dtype=torch.double).log_softmax(2),
        lm=torch.randn(k, dtype=torch.double).log_softmax(0),
    )
    for scale in [0.1, 1, 4]:
        x = (torch.randn(n, 9, dtype=torch.double) * scale).requires_grad_()
        a = fast_loss(d, x)
        b = log_loss(d, x)
        g = torch.autograd.grad(a.sum(), x)[0]
        h = torch.autograd.grad(b.sum(), x)[0]
        assert (a - b).abs().max() < 1e-10 and (g - h).abs().max() < 1e-10
print("Loss and score gradients agree within 1e-10")
