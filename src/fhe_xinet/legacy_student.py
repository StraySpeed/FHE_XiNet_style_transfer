"""Original weight-initialized XiNet student; forward returns client-side logits."""
import copy
import torch
from torch import nn
from .teacher import XiNet
from .activations import Quadratic, LegacyHerPN


class StudentXiNet(nn.Module):
    """Copies the author's Conv modules. forward() returns logits for the client."""

    def __init__(self, blocks=2, *, teacher=None, folded=False):
        super().__init__()
        if blocks not in (2, 5):
            raise ValueError("blocks must be 2 or 5")
        self.blocks = blocks
        source = XiNet() if teacher is None else teacher
        activation = Quadratic if folded else LegacyHerPN
        self.encoder = copy.deepcopy(source.ConvBlock)
        for i, block in enumerate(self.encoder):
            block.mp = nn.Identity() if i == 0 else nn.AvgPool2d(2, 2)
            block.act = activation(block.main_conv.out_channels)
        self.residual = copy.deepcopy(source.ResidualBlock[:blocks])
        for block in self.residual:
            block.relu = activation(block.conv1.conv_layer.out_channels)
        self.decoder = nn.ModuleList()
        for i in (1, 3, 5):
            block = source.DeconvBlock[i]
            self.decoder.append(nn.Sequential(
                copy.deepcopy(block.compression_conv), copy.deepcopy(source.DeconvBlock[i - 1]),
                copy.deepcopy(block.main_conv), activation(block.main_conv.out_channels),
            ))
        self.head = copy.deepcopy(source.DeconvBlock[6])
        self.requires_grad_(True)  # A frozen teacher can be used for initialization.

    def activation_pairs(self):
        """Original teacher activation names and corresponding student modules."""
        for i, block in enumerate(self.encoder):
            yield f"ConvBlock.{i}.act", block.act
        for i, block in enumerate(self.residual):
            yield f"ResidualBlock.{i}.relu", block.relu
        for i, block in enumerate(self.decoder):
            yield f"DeconvBlock.{2*i+1}.act", block[3]

    def forward_features(self, x):
        encoded = self.encoder(x)
        residual = self.residual(encoded)
        x = residual
        for block in self.decoder:
            x = block(x)
        return self.head(x), (encoded, residual)

    def forward(self, x):
        return self.forward_features(x)[0]

    def folded(self):
        result = copy.deepcopy(self).eval()
        for parent in list(result.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, LegacyHerPN):
                    setattr(parent, name, child.folded())
        return result.requires_grad_(False)
