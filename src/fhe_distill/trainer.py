"""One training loop for c64/c96, ReLU, quadratic and scheduled AESPA HerPN."""
import math
from pathlib import Path
import time
import torch
from torch import nn
from fhe_xinet.student import make_model
from fhe_tools.assets import sha256
from .checkpoints import FORMAT, save, json_save
from .data import batches
from .evaluation import conv_digest, evaluate, architecture
from .losses import penalized, pixel_objective, TeacherOutputLoss
from .schedules import bn_digest, training_phase, project_coefficients, optimize
from .curriculum import enabled, attach, set_step, expected_bn_updates, evaluation_model


def run_training(args, pairs, manifest, cfg, folder):
    """Train in a new directory, or resume an exactly matching v2 run.

    Existing v1 inference checkpoints are supported by checkpoints.load_inference.
    Source-frozen v1 training runs are not silently resumed with changed code.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    activation = args.activation
    width = getattr(args, 'width', 'c64')
    blocks = getattr(args, 'residual_blocks', 3)
    freeze_after = getattr(args, 'freeze_after', None)
    device = getattr(args, 'device', 'cpu')
    if activation != 'aespa_herpn' and freeze_after is not None:
        raise ValueError('BN freeze is only valid for aespa_herpn')
    if freeze_after is not None and freeze_after < 1:
        raise ValueError('BN freeze requires at least one statistics-update step')
    model = make_model(activation, width=width, residual_blocks=blocks, seed=args.seed).to(device)
    if enabled(args):
        attach(model)
    initial_digest = conv_digest(model)
    if cfg.get('baseline_initial_conv_sha256', initial_digest) != initial_digest:
        raise ValueError('Initial convolutions differ from baseline')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                 weight_decay=getattr(args, 'weight_decay', 1e-4))
    auxiliary_weights = {k: getattr(args, k+'_weight', 0.) for k in ('perceptual','gram','edge')}
    auxiliary = (TeacherOutputLoss(**{k+'_weight':v for k,v in auxiliary_weights.items()}).to(device)
                 if any(auxiliary_weights.values()) else None)
    if auxiliary is not None and auxiliary.features is not None:
        weights_path = Path(torch.hub.get_dir())/'checkpoints/vgg19-dcbb9e9d.pth'
        cfg = dict(cfg, perceptual_weights_sha256=sha256(weights_path),
                   perceptual_layers=list(TeacherOutputLoss.indices),
                   perceptual_input='unclipped normalized BGR -> RGB [nominal 0,1] -> ImageNet normalization')
    history, start, frozen_digest, warmup_verified = [], 0, None, False
    if args.resume:
        state = torch.load(folder/'last.pt', weights_only=True, map_location='cpu')
        if state.get('format') != FORMAT or state['config'] != cfg or state['step'] > args.steps:
            raise ValueError('Resume requires identical v2 configuration, source and cache; use a new output for a new experiment')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start, history = state['step'], state['history']
        frozen_digest = state.get('frozen_bn_sha256')
        warmup_verified = state.get('warmup_reference_exact_match', False)
        if freeze_after is not None and start >= freeze_after:
            if not frozen_digest or bn_digest(model) != frozen_digest:
                raise ValueError('Resume checkpoint has inconsistent frozen BN statistics')
    elif any(p.name != '.lock' for p in folder.iterdir()):
        raise FileExistsError('Output exists; use --resume or a new output')
    began = time.perf_counter()
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    for step, indices in batches(len(pairs['train']['inputs']), args.batch_size, args.seed, start, args.steps):
        frozen = training_phase(model, step, freeze_after)
        schedule = set_step(model,args,step)
        x, target = (pairs['train'][key][indices].to(device) for key in ('inputs', 'targets'))
        prediction, soft, peak = penalized(model, x, getattr(args, 'soft_bound', 2.), getattr(args, 'peak_bound', 4.))
        pixel, terms = pixel_objective(prediction, target)
        loss = pixel + getattr(args, 'range_weight', .01)*soft + getattr(args, 'peak_weight', .01)*peak
        auxiliary_terms = {}
        if auxiliary is not None:
            extra, auxiliary_terms = auxiliary(prediction, target)
            loss = loss + extra
        norm = optimize(model, optimizer, loss, getattr(args, 'gradient_clip', 1.))
        if activation == 'poly':
            project_coefficients(model)
        done = step + 1
        if activation == 'aespa_herpn':
            expected_updates = expected_bn_updates(args,done)
            counts = {int(m.num_batches_tracked) for m in model.modules() if isinstance(m, nn.BatchNorm2d)}
            if counts != {expected_updates}:
                raise RuntimeError(f'Unexpected BN update count at {done}: {counts}')
        if done == freeze_after:
            frozen_digest = bn_digest(model)
        if frozen and bn_digest(model) != frozen_digest:
            raise RuntimeError(f'Frozen BN state changed at {done}')
        progress = dict(step=done, loss=loss.item(), mse=terms['mse'].item(), l1=terms['l1'].item(),
                        soft=soft.item(), peak=peak.item(), gradient_norm_before_clip=norm.item(),
                        elapsed_seconds=time.perf_counter()-began, device=device,
                        phase='frozen_bn' if frozen else ('batch_bn' if activation == 'aespa_herpn' else 'train'),
                        frozen_bn_sha256=frozen_digest)
        progress['auxiliary'] = {k:v.item() for k,v in auxiliary_terms.items()}
        if enabled(args):
            progress.update(phase=schedule['phase'],transition_alpha=schedule['alpha'])
        if str(device).startswith('cuda'):
            progress['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            progress['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        if done % 100 == 0 or done == args.steps:
            json_save(progress, folder/'progress.json')
            print(f'TRAIN {args.style} {activation} {done}/{args.steps}: loss={loss.item():.5f}', flush=True)
        boundaries=(args.relu_steps,args.relu_steps+args.blend_steps) if enabled(args) else ()
        if done % args.eval_every and done not in (args.steps, freeze_after,*boundaries):
            continue
        model.eval()
        exported, inference_activation = evaluation_model(model)
        progress['inference_activation'] = inference_activation
        if done == freeze_after and 'warmup_reference_checkpoint' in cfg:
            path = Path(cfg['warmup_reference_checkpoint'])
            if sha256(path) != cfg['warmup_reference_sha256']:
                raise ValueError('Warmup reference checkpoint changed')
            warmup = torch.load(path, weights_only=True, map_location='cpu')
            if warmup['step'] != done or warmup['model'].keys() != exported.state_dict().keys():
                raise ValueError('Warmup checkpoint mismatch')
            if not all(torch.equal(v.cpu(), warmup['model'][k]) for k, v in exported.state_dict().items()):
                raise ValueError('Warmup is not bit-identical to reference HerPN')
            warmup_verified = True
        results = {}
        for split in ('train', 'val'):
            pair = pairs[split]
            names = manifest['dataset']['splits'][split]['filenames']
            if split == 'train':
                pair = {key: value[:128] for key, value in pair.items()}
                names = names[:128]
            key='train_probe128' if split == 'train' else split
            try:
                results[key] = evaluate(exported, pair['inputs'], pair['targets'], names, args.batch_size)
            except FloatingPointError as exc:
                if not getattr(args,'record_unstable_eval',False):
                    raise
                results[key] = dict(count=len(names),finite=False,error=str(exc))
                print(f'EVAL_UNSTABLE {args.style} {done} {key}: {exc}',flush=True)
        metadata = dict(format=FORMAT, config=cfg, step=done, initial_conv_sha256=initial_digest,
                        frozen_bn_sha256=frozen_digest, warmup_reference_exact_match=warmup_verified,
                        curriculum_phase=progress['phase'],transition_alpha=schedule['alpha'] if enabled(args) else None)
        if inference_activation is not None:
            inference_config=dict(cfg,activation=inference_activation) if enabled(args) else cfg
            export = dict(metadata, config=inference_config, kind='exported', model=exported.state_dict(), metrics=results)
            prior = min((h['val']['mean_mse_normalized'] for h in history
                         if 'mean_mse_normalized' in h['val']
                         and h.get('inference_activation',inference_activation)==inference_activation), default=math.inf)
            if results['val'].get('mean_mse_normalized',math.inf) < prior:
                best_name='best_relu_val_mse.pt' if enabled(args) and inference_activation=='relu' else 'best_val_mse.pt'
                save(export, folder/best_name)
            if done in (1000, 3000, args.steps, freeze_after,*boundaries):
                save(export, folder/f'step{done}.pt')
            if done == args.steps:
                save(export, folder/'final.pt')
        history.append(dict(progress, **results))
        training = dict(metadata, kind='training', model=model.state_dict(),
                        optimizer=optimizer.state_dict(), history=history)
        save(training, folder/'last.pt')
        if done == freeze_after:
            save(training, folder/'warmup_training.pt')
        if done in boundaries:
            save(training, folder/f'stage{done}_training.pt')
        json_save(dict(config=cfg, architecture=architecture(model), export_architecture=architecture(exported),
                       history=history, initial_conv_sha256=initial_digest, frozen_bn_sha256=frozen_digest,
                       warmup_reference_exact_match=warmup_verified), folder/'metrics.json')
        if 'median' in results['val']:
            print(f"EVAL {args.style} {activation} {done}: SSIM={results['val']['median']['raw_ssim']:.5f}", flush=True)
