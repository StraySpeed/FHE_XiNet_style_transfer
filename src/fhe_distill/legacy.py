"""Initialization and objective for the preserved XiNet student family."""
import math
import json
from pathlib import Path
from statistics import median
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from fhe_tools.assets import sha256
from fhe_tools.conversion import load_checkpoint
from fhe_xinet.legacy_student import StudentXiNet
from .data import image_tensor, training_batches
from .losses import PerceptualStyle, loss_terms
from .evaluation import image_scores
from .checkpoints import atomic_target, save, LEGACY_FORMAT as FORMAT
from .schedules import optimize

STYLE_IMAGES = {"picasso": "picasso_muse_256.jpg", "spaghetti": "spaghetti.jpg"}


@torch.no_grad()
def teacher_outputs(teacher, x):
    enc = teacher.ConvBlock(x)
    res = teacher.ResidualBlock(enc)
    return teacher.DeconvBlock(res) * 255, (enc, res)


@torch.no_grad()
def fit_activations(student, teacher, batches):
    """Fit standardized teacher basis terms by streaming channelwise ridge regression."""
    totals = {}

    def collect(name):
        def hook(module, args, target):
            x = args[0].flatten(2)
            # Sample spatial positions in every image, retaining the channel dimension.
            stride = max(1, x.shape[-1] // 256)
            x = x[:, :, ::stride].transpose(0, 1).flatten(1).double()
            y = target.flatten(2)[:, :, ::stride].transpose(0, 1).flatten(1).double()
            terms = torch.stack((x, (x.square() - 1) / math.sqrt(2), y), dim=1)
            sums = terms.sum(dim=2)
            products = terms @ terms.transpose(1, 2)
            if name not in totals:
                totals[name] = [x.shape[1], sums, products]
            else:
                totals[name][0] += x.shape[1]
                totals[name][1] += sums
                totals[name][2] += products
        return hook

    handles = [teacher.get_submodule(n).register_forward_hook(collect(n))
               for n, _ in student.activation_pairs()]
    try:
        for x in batches:
            teacher(x)
    finally:
        for handle in handles:
            handle.remove()
    for name, act in student.activation_pairs():
        count, sums, products = totals[name]
        mean = sums / count
        cov = products / count - mean.unsqueeze(2) * mean.unsqueeze(1)
        var = cov.diagonal(dim1=1, dim2=2)[:, :2].clamp_min(0)
        std = (var + act.linear_norm.eps).sqrt()
        corr = cov[:, :2, :2] / (std.unsqueeze(2) * std.unsqueeze(1))
        ridge = torch.eye(2, device=corr.device, dtype=corr.dtype) * 1e-3
        slopes = torch.linalg.solve(corr + ridge, (cov[:, :2, 2] / std).unsqueeze(2)).squeeze(2)
        for i, norm in enumerate((act.linear_norm, act.quadratic_norm)):
            norm.running_mean.copy_(mean[:, i])
            norm.running_var.copy_(var[:, i])
        act.linear.copy_(slopes[:, 0, None, None])
        # Composing 8/11 full-strength local fits can amplify rare values at each
        # square. Start with a damped curvature; distillation trains it freely.
        act.quadratic.copy_(0.25 * slopes[:, 1, None, None])
        act.bias.copy_(mean[:, 2, None, None])


@torch.no_grad()
def validate(student, teacher, val, device):
    student.eval()
    folded = student.folded()
    scores = {"mae": [], "psnr": [], "ssim": []}
    max_fold_error = 0.
    for x in val:
        x = x.to(device)
        logits = folded(x)
        delta = (student(x) - logits).abs()
        if not torch.isfinite(delta).all():
            raise FloatingPointError("Nonfinite validation logits; check activation ranges and calibration data")
        max_fold_error = max(max_fold_error, delta.max().item())
        for key, values in image_scores(logits.sigmoid() * 255, teacher(x)).items():
            scores[key].extend(values.tolist())
    summary = {f"median_{k}": median(v) for k, v in scores.items()}
    return folded, {**summary, "count": len(scores["mae"]), "max_fold_logit_delta": max_fold_error}


def make_optimizer(student, args):
    conv = [p for layer in student.modules() if isinstance(layer, nn.Conv2d) for p in layer.parameters()]
    acts = [p for _, layer in student.activation_pairs() for p in layer.parameters()]
    optimizer = torch.optim.AdamW([{"params": conv, "lr": args.conv_lr},
                                   {"params": acts, "lr": args.act_lr}], weight_decay=1e-4)
    return optimizer, conv


@torch.no_grad()
def initialize(student, teacher, data, perceptual, args, device):
    rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(data), generator=rng)[:args.calibration_images].tolist()
    batches = DataLoader(Subset(data, indices), batch_size=args.batch_size)
    fit_activations(student, teacher, (x.to(device) for x in batches))
    # Pooling and block deletion change the preactivation distribution. Warm up
    # normalization on the actual student, using training data only.
    norms = [m for m in student.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None
    student.train()
    sums = {}
    count = 0
    for x in batches:
        x = x.to(device)
        output = student.forward_features(x)
        if count < 4:
            target = teacher_outputs(teacher, x) if args.mode != "direct" else None
            for k, v in loss_terms(x, output, target, perceptual).items():
                sums[k] = sums.get(k, 0.) + v.item()
            count += 1
    for m in norms:
        m.momentum = 0.1
    if not all(math.isfinite(v) for v in sums.values()):
        raise FloatingPointError("Nonfinite initial training losses")
    return {k: max(v / count, 1e-6) for k, v in sums.items()}


def run_training(args, spec, train, val, folder, device):
    torch.manual_seed(args.seed)
    teacher, meta = load_checkpoint(spec.checkpoint_path)
    if (meta["style"], meta["source_sha256"]) != (spec.style, spec.sha256):
        raise ValueError("Teacher style or source digest mismatch")
    student = StudentXiNet(args.blocks, teacher=teacher).to(device)
    teacher.eval().requires_grad_(False).to(device)
    opt, conv = make_optimizer(student, args)
    style_path = Path("images") / STYLE_IMAGES[spec.style]
    cfg = {k: getattr(args, k) for k in ("blocks", "batch_size", "seed", "mode", "warmup",
                                         "act_lr", "conv_lr", "feature_weight", "calibration_images")}
    cfg.update(style=spec.style, source_sha256=spec.sha256, teacher_sha256=sha256(spec.checkpoint_path),
               train_sha256=train.fingerprint, val_sha256=val.fingerprint,
               style_image_sha256=sha256(style_path) if args.mode != "kd-only" else None)
    cfg.update(training_implementation="fhe_distill_v2", code_sha256=getattr(args, 'source_sha256', {}))
    latest = folder / "last.pt"
    resume_here = args.resume and latest.is_file()
    if args.resume and not resume_here and args.style != "all":
        raise FileNotFoundError(f"No resumable checkpoint at {latest}")
    if not resume_here and any(p.name != ".lock" for p in folder.iterdir()):
        raise FileExistsError(f"Output already exists: {folder}. Use --resume or another --output.")
    perceptual = None
    if args.mode != "kd-only":
        perceptual = PerceptualStyle(image_tensor(style_path)[None].to(device), device)
    if resume_here:
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        if ck["format"] != FORMAT or ck["config"] != cfg:
            raise ValueError("Resume requires the same model, data, loss and training configuration")
        student.load_state_dict(ck["student"])
        opt.load_state_dict(ck["optimizer"])
        start, scales, history = ck["step"], ck["loss_scales"], ck["history"]
        if args.steps < start:
            raise ValueError(f"--steps is a total and must be >= the saved step {start}")
    else:
        scales = initialize(student, teacher, train, perceptual, args, device)
        start, history = 0, []
    val_batches = DataLoader(val, batch_size=args.batch_size)
    weights = {"content": 1., "style": 1., "image": 1., "feature": args.feature_weight}
    for step, x in training_batches(train, args.batch_size, args.seed, start, args.steps):
        student.train()
        for p in conv:
            p.requires_grad_(step >= args.warmup)
        x = x.to(device)
        target = teacher_outputs(teacher, x) if args.mode != "direct" else None
        terms = loss_terms(x, student.forward_features(x), target, perceptual)
        loss = sum(weights[k] * value / scales[k] for k, value in terms.items())
        optimize(student, opt, loss)
        done = step + 1
        if done % args.validate_every and done != args.steps:
            continue
        folded, summary = validate(student, teacher, val_batches, device)
        record = {"step": done, "loss": loss.item(), "training_batch": {k: v.item() for k, v in terms.items()},
                  **summary}
        if not history or record["median_psnr"] > max(row["median_psnr"] for row in history):
            save({"format": FORMAT, "kind": "folded", "config": cfg, "step": done, "validation": summary,
                  "student": folded.state_dict()}, folder / "best.pt")
        history.append(record)
        save({"format": FORMAT, "config": cfg, "step": done, "student": student.state_dict(),
              "optimizer": opt.state_dict(), "history": history, "loss_scales": scales}, latest)
        with atomic_target(folder / "metrics.json") as tmp:
            tmp.write_text(json.dumps({"config": cfg, "train_count": len(train), "history": history},
                                      indent=2, allow_nan=False), encoding="utf-8")
        print(f"{spec.style} r{args.blocks} step {done}: median PSNR {summary['median_psnr']:.2f} dB, "
              f"SSIM {summary['median_ssim']:.4f}, MAE {summary['median_mae']:.3f}", flush=True)
