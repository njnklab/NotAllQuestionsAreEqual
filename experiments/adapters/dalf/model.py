"""Execute the published DALF modules with native PyTorch equivalents of their fastai wrappers.

The upstream path is the checked-out IntelliDAL/Speech repository at
c9aa4b69c25bd580ea7cc49c6a343d2997997563. The author's files import several
unused training/model families. Loading only the named class definitions retains
their forward methods while avoiding those optional packages.
"""

import ast
import math
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def definitions(path, names, **imports):
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    if len(nodes) != len(names):
        raise ValueError(
            f"Missing definition in {path}: {names - {n.name for n in nodes}}"
        )
    source = ast.Module(body=nodes, type_ignores=[])
    scope = dict(torch=torch, nn=nn, F=F, np=np, math=math, **imports)
    exec(compile(source, str(path), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


def conv_block(ni, nf, ks, act=nn.ReLU):
    layers = [nn.Conv1d(ni, nf, ks, padding=ks // 2, bias=False), nn.BatchNorm1d(nf)]
    if act is not None:
        layers.append(act())
    return nn.Sequential(*layers)


class FastaiModule(nn.Module):
    # fastai's Module metaclass initializes module storage before subclass __init__.
    def __new__(cls, *args, **kwargs):
        result = super().__new__(cls)
        nn.Module.__init__(result)
        return result


class Add(nn.Module):
    def forward(self, x, y):
        return x + y


class Squeeze(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.squeeze(self.dim)


def parallel_ema(ema, x):
    # Inclusive affine scan of y[t] = c*x[t] + (1-c)*y[t-1], y[0] = x[0].
    coefficient = ema._weights.clamp(0.0, 1.0)[None, :, None]
    decay = 1 - coefficient
    values = torch.cat((x[:, :, :1], x[:, :, 1:] * coefficient), dim=-1)
    offset = 1
    while offset < x.shape[-1]:
        values = torch.cat(
            (
                values[:, :, :offset],
                values[:, :, offset:] + decay * values[:, :, :-offset],
            ),
            dim=-1,
        )
        decay = decay.square()
        offset *= 2
    return values


def build_model(upstream, accelerated=True):
    """Return InfoAttentionClassifier with its native two-logit ResNet.fc head.

    The original initializer and Kaiser window allocate on the current CUDA device.
    """
    root = Path(upstream)
    if (root / "LearnableFilter_Voice").is_dir():
        root = root / "LearnableFilter_Voice"
    m = root / "model"
    bank = m / "Filter_files"
    impulse = definitions(
        bank / "impulse_responses.py",
        {
            "gabor_filters",
            "gabor_impulse_response",
            "gabor_impulse_response_legacy_complex",
            "Kaiser_windows",
        },
        special=torch.special,
    )
    util = definitions(bank / "utils.py", {"get_padding_value"})
    filters = definitions(bank / "filters.py", {"GaborFilter", "FreqConstraint"})
    init = definitions(
        bank / "initializers.py",
        {"LowAndHighFreq", "GaborInit"},
        GaborFilter=filters.GaborFilter,
    )
    convolution = definitions(
        bank / "convolution.py",
        {"GaborConv1d", "freqNorm_Const"},
        Callable=Callable,
        gabor_filters=impulse.gabor_filters,
        get_padding_value=util.get_padding_value,
    )
    pool = definitions(
        bank / "pooling.py",
        {"Adaptpooling"},
        impulse_responses=impulse,
        get_padding_value=util.get_padding_value,
    )
    pcen = definitions(
        bank / "postprocessing.py", {"PCENLayer", "ExponentialMovingAverage"}
    )
    front = definitions(
        bank / "LearnableFilters.py",
        {"LearnableFilters", "SquaredModulus"},
        convolution=convolution,
        initializers=init,
        pooling=pool,
        postprocessing=pcen,
    )
    attention = definitions(
        m / "attention/attention_model.py",
        {
            "SelfAttentionlayer",
            "ChannelTimeSenseAttentionSELayer",
            "Conv_Attention_Block",
        },
    )
    head = definitions(
        m / "Classifler/models/ResNet.py",
        {"ResNet", "ResBlock"},
        Module=FastaiModule,
        ConvBlock=conv_block,
        BN1d=nn.BatchNorm1d,
        Squeeze=Squeeze,
        Add=Add,
    )
    net_type = definitions(
        m / "model_main.py",
        {"InfoAttentionClassifier", "AudioInfoCollect", "AudioSpectral"},
        LearnableFilters=front.LearnableFilters,
        ResNet=head.ResNet,
        ChannelTimeSenseAttentionSELayer=attention.ChannelTimeSenseAttentionSELayer,
    )
    args = SimpleNamespace(
        output_channels=64,
        hidden_channels=64,
        skip_channels=64,
        n_layers=6,
        n_blocks=3,
        dilation=2,
        kernel_size=2,
        fs=16000,
        input_dim=96000,
        initializer="LowAndHighFreq",
    )
    network = net_type.InfoAttentionClassifier(args)
    if accelerated:
        ema = network.AudioSpectral.LearnableFilters.compression.ema
        ema.forward = partial(parallel_ema, ema)
    return network
