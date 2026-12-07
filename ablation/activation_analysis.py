"""Plaintext activation errors in activation units (not output pixel units)."""
import copy
import math
import warnings
from pathlib import Path
import numpy as np
import torch
from fhe_xinet.activations import AESPAHerPN
from ablation.common import new_dir, save, sha, source_hashes
from ablation.export import load_unfolded, inputs


def metrics(actual, reference):
    d = np.asarray(actual, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    return {"mae": float(np.abs(d).mean()), "rmse": float(np.sqrt(np.mean(d*d))),
            "max_abs": float(np.abs(d).max()), "p99_abs": float(np.quantile(np.abs(d), .99))}


def svg_curves(path, curves, title):
    from ablation.plotting import curves as plot_curves
    try:
        plot_curves(path, curves, title)
    except RuntimeError as exc:
        # Preserve numerical measurements even when optional plotting is absent.
        warnings.warn(str(exc), RuntimeWarning)


@torch.inference_mode()
def analyze(checkpoint, paths, output):
    paths = list(dict.fromkeys(Path(p) for p in paths))
    if not paths:
        raise ValueError("Provide validation images or --image-root")
    model32, metadata = load_unfolded(checkpoint)
    model = copy.deepcopy(model32).double()
    out = new_dir(output)
    stats, handles = {}, []
    for name, module in model.named_modules():
        if not isinstance(module, AESPAHerPN):
            continue
        poly = module.folded()
        record = stats[name] = {"count": 0, "sum_abs": 0., "sum_sq": 0., "relu_sq": 0.,
                               "max_abs": 0., "fold_max_abs": 0., "input_min": float("inf"),
                               "input_max": float("-inf"), "samples": [], "channels": module.gamma.shape[0]}
        def hook(m, args, result, record=record, poly=poly):
            x = args[0]
            relu = x.relu()
            d = result-relu
            if not torch.isfinite(d).all():
                raise FloatingPointError("Nonfinite activation")
            record["count"] += d.numel()
            record["sum_abs"] += d.abs().sum().item()
            record["sum_sq"] += d.square().sum().item()
            record["relu_sq"] += relu.square().sum().item()
            record["max_abs"] = max(record["max_abs"], d.abs().max().item())
            record["fold_max_abs"] = max(record["fold_max_abs"], (poly(x)-result).abs().max().item())
            record["input_min"] = min(record["input_min"], x.min().item())
            record["input_max"] = max(record["input_max"], x.max().item())
            # Deterministic spatial subsample per channel for quantiles, not for MAE/RMSE.
            values = torch.stack((x[0].flatten(1), d[0].flatten(1)), dim=0)
            idx = torch.linspace(0, values.shape[-1]-1, 32).long()
            record["samples"].append(values[:, :, idx].cpu().numpy())
        handles.append(module.register_forward_hook(hook))
    for _, x in inputs(paths):
        model(x.double())
    for h in handles:
        h.remove()
    result = {"checkpoint_sha256": sha(checkpoint), "step": metadata.get("step"), "source_hashes": source_hashes(),
              "images": [{"path": str(p), "sha256": sha(p)} for p in paths],
              "units": "activation units; not pixels", "distribution": "observed evaluation set, not fitted calibration bounds",
              "quantiles": "deterministic 32 spatial samples per image/channel; MAE/RMSE/max use all elements",
              "layers": {}}
    for name, m in model.named_modules():
        if name not in stats:
            continue
        s = stats[name];samples = np.concatenate(s.pop("samples"), axis=2)
        count = s["count"]
        s["mae"] = s.pop("sum_abs")/count
        s["rmse"] = math.sqrt(s.pop("sum_sq")/count)
        s["nrmse_relu_rms"] = s["rmse"]/(math.sqrt(s.pop("relu_sq")/count)+1e-12)
        s["sampled_p99_abs"] = float(np.quantile(np.abs(samples[1]), .99))
        s["sampled_input_quantiles"] = np.quantile(samples[0], [.001, .01, .5, .99, .999]).tolist()
        s["sampled_per_channel_rmse"] = np.sqrt(np.mean(samples[1]**2, axis=1)).tolist()
        s["uniform_grids"] = {}
        p = m.folded()
        for radius in (1, 2, 4, 8):
            z = torch.linspace(-radius, radius, 2049, dtype=torch.float64).reshape(1, 1, 1, -1).expand(1, s["channels"], 1, -1)
            h, folded, relu = m(z), p(z), z.relu()
            s["uniform_grids"][str(radius)] = {"vs_relu": metrics(h.numpy(), relu.numpy()), "folding_fp64": metrics(folded.numpy(), h.numpy())}
            if radius == 4:
                x = z[0, 0, 0].numpy()
                h_values = h[0, :, 0].numpy()
                pure = .5*x+(x*x+1)/(2*math.sqrt(2*math.pi))
                svg_curves(out / (name + ".svg"), [("ReLU", np.maximum(x, 0)), ("trained HerPN: channel median", np.median(h_values, axis=0)), ("un-normalized Hermite", pure)], name)
                np.savez_compressed(out / (name + "_curves.npz"), x=x, learned_channels=h_values, pure_hermite=pure)
        result["layers"][name] = s
    save(out / "activation.json", result)
    lines = ["# HerPN activation analysis", "", "These errors compare functions at the SAME input. They are not teacher/student image error.",
             "Frozen HerPN -> polynomial is algebraically exact; ReLU -> trained HerPN is not.", "",
             "| Layer | MAE vs ReLU | RMSE vs ReLU | Max vs ReLU | FP64 folding max | Observed input range |",
             "|---|---:|---:|---:|---:|---|"]
    for name, s in result["layers"].items():
        lines.append(f"| {name} | {s['mae']:.6g} | {s['rmse']:.6g} | {s['max_abs']:.6g} | {s['fold_max_abs']:.6g} | [{s['input_min']:.4g}, {s['input_max']:.4g}] |")
    (out / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result
