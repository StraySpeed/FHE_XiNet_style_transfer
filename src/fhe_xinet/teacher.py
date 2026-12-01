"""Public-checkpoint XiNet architecture, isolated from the untouched author file."""
import torch
from torch import nn, Tensor
from .blocks import XiConv, XiResidual, ConvLayer, OutputScale


class CheckpointTransformerNetworkXiNet(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, gamma=4, lite=False, num_pool=0, bn_instead_of_in=False, folded_bn=False):
        super(CheckpointTransformerNetworkXiNet, self).__init__()
        self.num_pool = num_pool
        norm = 'instancenorm2d' if not bn_instead_of_in else 'batchnorm'
        if folded_bn and not bn_instead_of_in:
            raise ValueError('folded_bn requires bn_instead_of_in=True')
        if folded_bn:
            norm = 'folded_batchnorm'
        residual_norm = 'folded_batch' if folded_bn else ('batch' if bn_instead_of_in else 'instance')
        self.ConvBlock = nn.Sequential(
            XiConv(3, 16*alpha, 9  if not lite else 3, pool = 1 if not lite else 2, norm=norm, compression=gamma),
            XiConv(16*alpha, 64*alpha, 3, pool = 2, norm=norm, compression=gamma),
            XiConv(64*alpha, 128*alpha*beta, 3, pool = 2, norm=norm, compression=gamma),
        )
        self.ResidualBlock = nn.Sequential(
            XiResidual(int(128*alpha*beta), 3, norm=residual_norm),
            XiResidual(int(128*alpha*beta), 3, norm=residual_norm),
            XiResidual(int(128*alpha*beta), 3, norm=residual_norm),
            XiResidual(int(128*alpha*beta), 3, norm=residual_norm),
            XiResidual(int(128*alpha*beta), 3, norm=residual_norm)
        )
        self.DeconvBlock = nn.Sequential(
            torch.nn.Upsample(scale_factor=2, mode='nearest'),
            XiConv(128*alpha*beta, 64*alpha, 3, norm=norm, compression=gamma),
            torch.nn.Upsample(scale_factor=2, mode='nearest'),
            XiConv(64*alpha, 32*alpha, 3, norm=norm, compression=gamma),
            torch.nn.Upsample(scale_factor=2, mode='nearest') if lite else torch.nn.Identity(),
            XiConv(32*alpha, 16*alpha, 3, norm=norm, compression=gamma),
            ConvLayer(int(16*alpha), 3, 9 if not lite else 5, 1, norm="None"),
            nn.Sigmoid()
        )

        self.output_scale = OutputScale()

    def forward(self, x):
        x = self.ConvBlock(x)
        x = self.ResidualBlock(x)
        out = self.DeconvBlock(x)
        out = self.output_scale(out)
        return out
    
    def forward_multiscale(self, x):
        x = self.ConvBlock(x)
        x = self.ResidualBlock(x)
        out = self.DeconvBlock(x)
        out = self.output_scale(out)
        ret = [out]
        x = out
        for i in range(self.num_pool):
            x = nn.functional.avg_pool2d(x, 2)
            ret.append(x)
        return ret

ARCHITECTURE = "xinet_upstream_a075_b1_g4_folded_bn_v2"
IMPLEMENTATION = "fhe_xinet.teacher.XiNet(folded_bn=True)"


class XiNet(CheckpointTransformerNetworkXiNet):
    """Checkpoint adapter with folded BN; BGR NCHW float32 on scale 0..255.

    Keep ARCHITECTURE and state-dict names stable for existing checkpoints.
    """

    def __init__(self):
        super().__init__(alpha=0.75, beta=1.0, gamma=4, lite=False,
                         bn_instead_of_in=True, folded_bn=True)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected NCHW input with three BGR channels")
        if any(n < 8 or n % 4 for n in x.shape[-2:]):
            raise ValueError("Height and width must be multiples of 4 and >= 8")
        return super().forward(x)

    def onnx_module_map(self) -> dict[str, str]:
        """Semantic ONNX node names -> author's module paths (46 boundaries)."""
        result = {}
        for i in range(3):
            prefix = f"/ConvBlock/ConvBlock.{i}"
            for suffix, module in [
                ("compression_conv/Conv", "compression_conv"), ("mp/MaxPool", "mp"),
                ("main_conv/Conv", "main_conv"), ("act/Clip", "act"),
            ]:
                result[f"{prefix}/{suffix}"] = f"ConvBlock.{i}.{module}"
        for i in range(5):
            prefix = f"/ResidualBlock/ResidualBlock.{i}"
            for suffix, module in [
                ("conv1/conv_layer/Conv", "conv1.conv_layer"), ("relu/Relu", "relu"),
                ("conv2/conv_layer/Conv", "conv2.conv_layer"), ("Add", "add"),
            ]:
                result[f"{prefix}/{suffix}"] = f"ResidualBlock.{i}.{module}"
        for i, original_index in enumerate([1, 3, 5]):
            if i < 2:
                result[f"/DeconvBlock/DeconvBlock.{i * 2}/Resize"] = f"DeconvBlock.{i * 2}"
            prefix = f"/DeconvBlock/DeconvBlock.{original_index}"
            for suffix, module in [
                ("compression_conv/Conv", "compression_conv"),
                ("main_conv/Conv", "main_conv"), ("act/Clip", "act"),
            ]:
                result[f"{prefix}/{suffix}"] = f"DeconvBlock.{original_index}.{module}"
        result["/DeconvBlock/DeconvBlock.6/conv_layer/Conv"] = "DeconvBlock.6.conv_layer"
        result["/DeconvBlock/DeconvBlock.7/Sigmoid"] = "DeconvBlock.7"
        result["/Mul"] = "output_scale"
        return result
