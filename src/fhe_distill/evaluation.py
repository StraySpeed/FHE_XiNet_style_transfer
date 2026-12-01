"""Shared reconstruction metrics, activation ranges and operation counts."""
from statistics import median
import hashlib
import torch
from torch import nn
import torch.nn.functional as F
from fhe_xinet.activations import Polynomial, AESPAHerPN
from .curriculum import activation_sites


def image_scores(actual, target):
    """Per-image PSNR, Gaussian-window SSIM and MAE on full-range BGR."""
    x, y = actual / 255, target / 255
    delta = (x - y).flatten(1)
    coords = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    g = (-coords.square() / (2 * 1.5**2)).softmax(0)
    window = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()
    def smooth(t):
        return F.conv2d(t, window, groups=3)
    mx, my = smooth(x), smooth(y)
    vx, vy = smooth(x.square()) - mx.square(), smooth(y.square()) - my.square()
    cov = smooth(x*y) - mx*my
    ssim = ((2*mx*my + 0.01**2) * (2*cov + 0.03**2)
            / ((mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2)))
    return {"mae": delta.abs().mean(1) * 255, "psnr": -10 * delta.square().mean(1).clamp_min(1e-12).log10(),
            "ssim": ssim.flatten(1).mean(1)}


def sobel_error(actual, target):
    k = actual.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    kernels = torch.stack((k, k.T))[:, None].repeat(3, 1, 1, 1)
    a, b = (F.conv2d(t / 255, kernels, groups=3) for t in (actual, target))
    return (a-b).abs().flatten(1).mean(1) / (b.abs().flatten(1).mean(1)+1e-8)


@torch.inference_mode()
def evaluate(model, inputs, targets, filenames, batch_size=8, reference=None):
    model.eval()
    if reference is not None:
        reference.eval()
    device = next(model.parameters()).device
    ranges, rows, handles = {}, [], []
    max_export_delta = 0.
    def collect(name):
        def hook(module, args, output):
            entry = ranges.setdefault(name, {})
            for key, value in (("input", args[0]), ("output", output)):
                if not torch.isfinite(value).all():
                    raise FloatingPointError(f"Nonfinite activation {name}.{key}")
                value = value.abs()
                stat = entry.setdefault(key, {"max_abs": 0., "above_2": 0, "above_4": 0, "count": 0})
                stat["max_abs"] = max(stat["max_abs"], value.max().item())
                stat["above_2"] += (value > 2).sum().item()
                stat["above_4"] += (value > 4).sum().item()
                stat["count"] += value.numel()
        return hook
    for name, layer in activation_sites(model):
        handles.append(layer.register_forward_hook(collect(name)))
    try:
        for offset in range(0, len(inputs), batch_size):
            x, y = inputs[offset:offset+batch_size].to(device), targets[offset:offset+batch_size].to(device)
            raw = model(x)
            if not torch.isfinite(raw).all():
                raise FloatingPointError(f"Nonfinite output at image {offset}")
            if reference is not None:
                delta = (raw-reference(x)).abs()
                if not torch.isfinite(delta).all():
                    raise FloatingPointError("Nonfinite export difference")
                max_export_delta = max(max_export_delta, delta.max().item())
            pixels, target = (raw+1)*127.5, (y+1)*127.5
            scores = {"raw_"+k: v for k,v in image_scores(pixels, target).items()}
            scores.update({"display_"+k: v for k,v in image_scores(pixels.clamp(0,255), target).items()})
            scores["raw_sobel_error"] = sobel_error(pixels, target)
            scores["mse_normalized"] = (raw-y).square().flatten(1).mean(1)
            scores["output_max_abs"] = raw.abs().flatten(1).amax(1)
            scores["out_of_range_fraction"] = (raw.abs() > 1).float().flatten(1).mean(1)
            for key, values in scores.items():
                if not torch.isfinite(values).all():
                    raise FloatingPointError(f"Nonfinite metric {key}")
            for j in range(len(x)):
                rows.append({"filename": filenames[offset+j], **{k:v[j].item() for k,v in scores.items()}})
    finally:
        for handle in handles:
            handle.remove()
    medians = {key: median(row[key] for row in rows) for key in rows[0] if key != "filename"}
    return {"count": len(rows), "median": medians,
            "mean_mse_normalized": sum(r["mse_normalized"] for r in rows)/len(rows),
            "max_abs_output": max(r["output_max_abs"] for r in rows),
            "mean_out_of_range_fraction": sum(r["out_of_range_fraction"] for r in rows)/len(rows),
            "min_raw_psnr": min(r["raw_psnr"] for r in rows),
            "max_export_delta_normalized": max_export_delta if reference is not None else None,
            "activation_ranges": ranges, "per_image": rows}


@torch.inference_mode()
def _architecture(model):
    macs, handles = [], []
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            handles.append(layer.register_forward_hook(lambda m, x, y: macs.append(
                y.numel()*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1])))
    try:
        model(torch.zeros(1,3,128,128,device=next(model.parameters()).device))
    finally:
        for handle in handles:
            handle.remove()
    return {"parameters": sum(p.numel() for p in model.parameters()), "conv_count": len(macs),
            "conv_macs_128": sum(macs), "activation_ct_ct_depth": 6,
            "depth_note": "Only sequential quadratic ciphertext squarings; not total CKKS levels or measured FHE cost."}


def conv_digest(model):
    h = hashlib.sha256()
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            h.update(name.encode())
            for value in module.parameters():
                h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def architecture(model):
    modes = {m: m.training for m in model.modules()}
    try:
        model.eval()
        result = _architecture(model)
    finally:
        for module, training in modes.items():
            module.training = training
    quadratic = sum(isinstance(m, Polynomial) for m in model.modules())
    herpn = any(isinstance(m, AESPAHerPN) for m in model.modules())
    result.update(activation_ct_ct_depth=quadratic if quadratic and not herpn else None,
                  activation="aespa_herpn" if herpn else ("poly" if quadratic else "relu"),
                  fhe_arithmetic_compatible=bool(quadratic) and not herpn)
    if herpn:
        result['depth_note'] = 'Training graph contains BN; fold before FHE inference.'
    elif not quadratic:
        result['depth_note'] = 'ReLU is a plaintext control, not an FHE implementation.'
    return result
