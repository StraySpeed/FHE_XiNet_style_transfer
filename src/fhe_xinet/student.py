"""Configurable FHE encoder/decoder; normalized BGR input and raw normalized output."""
import torch
from torch import nn
import torch.nn.functional as F
from .activations import Polynomial, AESPAHerPN
from .blocks import Residual

WIDTHS = {"c64": (16, 32, 64), "c96": (24, 48, 96)}


class FHEStyleNet(nn.Module):
    def __init__(self, width="c64", *, activation="poly", residual_blocks=3, exported=False):
        super().__init__()
        if width not in WIDTHS:
            raise ValueError(f"Unknown width {width!r}")
        if activation not in ("poly", "relu", "aespa_herpn"):
            raise ValueError(f"Unknown activation {activation!r}")
        if residual_blocks < 1:
            raise ValueError("residual_blocks must be positive")
        self.activation = activation
        self.residual_blocks = residual_blocks
        self.width = width
        c0, c1, c2 = WIDTHS[width]
        self.stem = nn.Conv2d(3, c0, 3, padding=1)
        self.pool = nn.AvgPool2d(2, 2)
        self.enc64 = nn.Conv2d(c0, c1, 3, padding=1)
        self.act64 = Polynomial(c1)
        self.enc32 = nn.Conv2d(c1, c2, 3, padding=1)
        self.act32 = Polynomial(c2)
        self.body = nn.Sequential(*(Residual(c2, 1. if exported else 0.1) for _ in range(residual_blocks)))
        self.reduce32 = nn.Conv2d(c2, c1, 1)
        self.dec64 = nn.Conv2d(c1, c1, 3, padding=1)
        self.dec_act = Polynomial(c1)
        self.reduce64 = nn.Conv2d(c1, c0, 1)
        self.head = nn.Conv2d(c0, 3, 3, padding=1)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        # Replace after Conv initialization to preserve matched initialization.
        if activation != "poly":
            for name, layer in list(self.named_modules()):
                if isinstance(layer, Polynomial):
                    parent, _, attr = name.rpartition(".")
                    act = nn.ReLU() if activation == "relu" else AESPAHerPN(layer.a.shape[0])
                    setattr(self.get_submodule(parent), attr, act)

    def forward(self, x):
        e128 = self.stem(x)
        e64 = self.act64(self.enc64(self.pool(e128)))
        e32 = self.act32(self.enc32(self.pool(e64)))
        body = self.body(e32)
        d64 = self.dec_act(self.dec64(F.interpolate(self.reduce32(body), scale_factor=2, mode="nearest")) + e64)
        d128 = F.interpolate(self.reduce64(d64), scale_factor=2, mode="nearest") + e128
        return self.head(d128)

    def export(self):
        from .folding import fold_student
        return fold_student(self)


def make_model(activation="poly", *, width="c64", residual_blocks=3, seed=11, exported=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return FHEStyleNet(width, activation=activation, residual_blocks=residual_blocks, exported=exported)
