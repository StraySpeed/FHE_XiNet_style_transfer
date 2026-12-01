"""Pure model transformations: no I/O, datasets, optimizers or CKKS runtime."""
import copy
import torch
from .activations import AESPAHerPN


@torch.no_grad()
def fold_student(model):
    result = copy.deepcopy(model).eval().requires_grad_(False)
    for layer in result.body:
        layer.conv2.weight.mul_(layer.gain)
        layer.conv2.bias.mul_(layer.gain)
        layer.gain = 1.
    for name, layer in list(result.named_modules()):
        if isinstance(layer, AESPAHerPN):
            parent, _, attribute = name.rpartition('.')
            setattr(result.get_submodule(parent), attribute, layer.folded())
    return result
