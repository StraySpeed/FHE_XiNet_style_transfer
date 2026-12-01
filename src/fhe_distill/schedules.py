"""Training-only optimizer and normalization policies."""
import hashlib
import torch
from torch import nn
from fhe_xinet.activations import Polynomial


def bn_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if 'running_' in name or 'num_batches_tracked' in name:
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def training_phase(model, completed_steps, freeze_after=None):
    model.train()
    frozen = freeze_after is not None and completed_steps >= freeze_after
    if frozen:
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
    return frozen


@torch.no_grad()
def project_coefficients(model):
    for layer in model.modules():
        if isinstance(layer, Polynomial):
            layer.project()


def optimize(model, optimizer, loss, gradient_clip=1.):
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite training objective')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    return norm
