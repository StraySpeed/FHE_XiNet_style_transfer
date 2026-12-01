"""Channelwise nonlinearities; legacy learned Hermite and AESPA stay distinct."""
import math
import torch
from torch import nn


class Polynomial(nn.Module):
    """Per-channel quadratic with training-time coefficient projection only."""

    def __init__(self, channels):
        super().__init__()
        self.a = nn.Parameter(torch.full((channels, 1, 1), 0.05))
        self.b = nn.Parameter(torch.ones(channels, 1, 1))
        self.c = nn.Parameter(torch.zeros(channels, 1, 1))

    def forward(self, x):
        return self.a * x.square() + self.b * x + self.c

    @torch.no_grad()
    def project(self):
        self.a.clamp_(-0.25, 0.25)
        self.b.clamp_(-1.5, 1.5)
        self.c.clamp_(-0.5, 0.5)


class Quadratic(nn.Module):
    """Fixed per-channel polynomial used by the inference model."""

    def __init__(self, channels):
        super().__init__()
        self.register_buffer("coefficients", torch.zeros(3, channels, 1, 1))

    def forward(self, x):
        a, b, c = self.coefficients.unbind()
        return a * x.square() + b * x + c


class LegacyHerPN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.linear_norm = nn.BatchNorm2d(channels, affine=False)
        self.quadratic_norm = nn.BatchNorm2d(channels, affine=False)
        self.linear = nn.Parameter(torch.full((channels, 1, 1), 0.5))
        self.quadratic = nn.Parameter(torch.full((channels, 1, 1), 0.25))
        self.bias = nn.Parameter(torch.zeros(channels, 1, 1))

    def forward(self, x):
        h2 = (x.square() - 1) / math.sqrt(2)
        return self.linear * self.linear_norm(x) + self.quadratic * self.quadratic_norm(h2) + self.bias

    @torch.no_grad()
    def folded(self):
        first, second = self.linear_norm, self.quadratic_norm
        b = self.linear / (first.running_var[:, None, None] + first.eps).sqrt()
        h = self.quadratic / (second.running_var[:, None, None] + second.eps).sqrt()
        a = h / math.sqrt(2)
        c = self.bias - b * first.running_mean[:, None, None] - h * second.running_mean[:, None, None] - a
        poly = Quadratic(len(b)).to(b)
        poly.coefficients.copy_(torch.stack((a, b, c)))
        return poly


class AESPAHerPN(nn.Module):
    def __init__(self, channels, eps=1e-5, momentum=.1):
        super().__init__()
        self.norms = nn.ModuleList(nn.BatchNorm2d(channels, eps=eps, momentum=momentum,
                                                affine=False, track_running_stats=True) for _ in range(3))
        self.register_buffer("weights", torch.tensor([1/math.sqrt(2*math.pi), .5, 1/math.sqrt(4*math.pi)]))
        self.gamma = nn.Parameter(torch.ones(channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(channels, 1, 1))

    def forward(self, x):
        h0 = self.norms[0](torch.ones_like(x))
        h1 = self.norms[1](x)
        h2 = self.norms[2]((x.square()-1)/math.sqrt(2))
        return self.gamma*(self.weights[0]*h0 + self.weights[1]*h1 + self.weights[2]*h2) + self.beta

    @torch.no_grad()
    def folded(self):
        if self.training or any(int(b.num_batches_tracked) == 0 for b in self.norms):
            raise ValueError("HerPN export requires eval mode and populated running statistics")
        n0,n1,n2 = self.norms
        s0,s1,s2 = [(b.running_var[:,None,None]+b.eps).sqrt() for b in self.norms]
        m0,m1,m2 = [b.running_mean[:,None,None] for b in self.norms]
        w0,w1,w2 = self.weights
        a = self.gamma*w2/(math.sqrt(2)*s2)
        b = self.gamma*w1/s1
        c = self.beta+self.gamma*(w0*(1-m0)/s0-w1*m1/s1-w2*m2/s2)-a
        poly = Polynomial(self.gamma.shape[0]).to(self.gamma)
        poly.a.copy_(a); poly.b.copy_(b); poly.c.copy_(c)
        return poly.eval().requires_grad_(False)
