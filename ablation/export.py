"""Export pre-folding checkpoints; folded final.pt cannot reconstruct BN statistics."""
import copy
import math
from pathlib import Path
import numpy as np
import torch
from fhe_distill.data import image_tensor
from fhe_tools.ckks_io import write_tensors, error
from fhe_xinet.activations import AESPAHerPN
from fhe_xinet.student import make_model
from ablation.common import new_dir, save, sha, source_hashes


def load_unfolded(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state.get("config", {})
    weights = state.get("model", {})
    if not any("norms.0.running_mean" in k for k in weights):
        raise ValueError("An UNFOLDED training checkpoint (usually last.pt) is required; final.pt has lost BN statistics")
    if cfg.get("width", "c64") != "c64" or cfg.get("residual_blocks", 3) != 3:
        raise ValueError("This protocol supports c64 with three residual blocks only")
    if any(".old." in k or ".new." in k for k in weights):
        raise ValueError("A completed pure-HerPN checkpoint is required, not an intermediate transition")
    if any(".herpn." in k for k in weights):
        if state.get("transition_alpha") != 1.:
            raise ValueError("ReLU-to-HerPN transition must be complete (alpha=1)")
        weights = {k.replace(".herpn.", "."): v for k, v in weights.items()}
    model = make_model("aespa_herpn", width="c64", residual_blocks=3).eval().requires_grad_(False)
    model.load_state_dict(weights, strict=True)
    for module in model.modules():
        if isinstance(module, AESPAHerPN):
            if any(int(b.num_batches_tracked) == 0 for b in module.norms):
                raise ValueError("HerPN running statistics are unpopulated")
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError("Nonfinite checkpoint")
    return model, state


@torch.no_grad()
def partial_fold(model, herpn, gain):
    result = copy.deepcopy(model).eval().requires_grad_(False)
    if gain:
        for block in result.body:
            block.conv2.weight.mul_(block.gain)
            block.conv2.bias.mul_(block.gain)
            block.gain = 1.
    if herpn:
        for name, module in list(result.named_modules()):
            if isinstance(module, AESPAHerPN):
                parent, _, attr = name.rpartition(".")
                setattr(result.get_submodule(parent), attr, module.folded())
    return result


def inputs(paths):
    for path in paths:
        yield Path(path), image_tensor(path)[None] / 127.5 - 1


@torch.inference_mode()
def prepare(checkpoint, paths, output):
    checkpoint = Path(checkpoint)
    paths = [Path(p) for p in paths]
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError("At least one existing input image is required")
    stems = [p.stem.casefold() for p in paths]
    if len(set(stems)) != len(stems) or "weights" in stems:
        raise ValueError("Image stems must be unique and cannot be 'weights'")
    original_sha = sha(checkpoint)
    model, state = load_unfolded(checkpoint)
    model64 = copy.deepcopy(model).double()  # cast BEFORE coefficient formation
    variants = {(h, g): partial_fold(model64, h, g) for h in (0, 1) for g in (0, 1)}
    variants32 = {(h, g): partial_fold(model, h, g) for h in (0, 1) for g in (0, 1)}
    tensors = {}
    for name, m in model64.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            tensors[name + ".weight"] = m.weight.numpy()
            tensors[name + ".bias"] = m.bias.numpy()
        elif isinstance(m, AESPAHerPN):
            poly = m.folded()
            for key in ("a", "b", "c"):
                tensors[name + "." + key] = getattr(poly, key).numpy()
            # rows: means(3), stddevs(3), Hermite weights(3), gamma, beta
            rows = [b.running_mean for b in m.norms]
            rows += [(b.running_var + b.eps).sqrt() for b in m.norms]
            rows += [torch.full_like(m.norms[0].running_mean, float(w)) for w in m.weights]
            rows += [m.gamma.flatten(), m.beta.flatten()]
            tensors[name + ".herpn"] = torch.stack(rows).numpy()
    for i, block in enumerate(model64.body):
        tensors[f"body.{i}.gain"] = np.array([block.gain])
    out = new_dir(output)
    write_tensors(out / "weights.bin", tensors)
    manifest = {"schema": 1, "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": original_sha,
                "step": state.get("step"), "config": state.get("config"), "source_hashes": source_hashes(),
                "weights": "FP64 raw tensors only; cast before folding; no encoded plaintext cache",
                "preprocessing": "EXIF transpose; RGB center-fit BILINEAR 128; normalized BGR /127.5-1",
                "samples": [], "folding_validation": []}
    parity = True
    for path, x in inputs(paths):
        refs = {f"h{h}g{g}": m(x.double())[0].numpy() for (h, g), m in variants.items()}
        if any(not np.isfinite(y).all() for y in refs.values()):
            raise FloatingPointError(f"Nonfinite output: {path}")
        payload = {"input": x[0].numpy(), **refs}
        write_tensors(out / (path.stem + ".bin"), payload)
        manifest["samples"].append({"id": path.stem, "image": str(path.resolve()),
                                    "sha256": sha(path), "payload": path.stem + ".bin"})
        baseline32 = variants32[0, 0](x)[0].numpy()
        for (h, g), m in variants32.items():
            e64 = error(refs[f"h{h}g{g}"], refs["h0g0"])
            close = bool(np.allclose(refs[f"h{h}g{g}"], refs["h0g0"], atol=1e-9, rtol=1e-9))
            parity &= close
            manifest["folding_validation"].append({"image": path.stem, "herpn_fold": h, "gain_fold": g,
                "fp64_vs_unfolded": e64, "fp64_pass": close,
                "fp32_vs_unfolded": error(m(x)[0].numpy(), baseline32)})
    manifest["fp64_folding_pass"] = parity
    manifest["files"] = {p.name: sha(p) for p in out.glob("*.bin")}
    if sha(checkpoint) != original_sha:
        raise RuntimeError("Source checkpoint changed")
    save(out / "manifest.json", manifest)
    if not parity:
        raise RuntimeError("FP64 folding parity failed; details saved in manifest.json")
    return manifest
