"""Single distillation entry point, configured by a checked JSON experiment file."""
import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]

DEFAULTS = dict(style='spaghetti', architecture='fhe_style', width='c64', residual_blocks=3,
                activation='aespa_herpn', cache='assets/activation_pairs_1800_v1', data=None,
                output='models/distill_v2', device='cpu', steps=3000, batch_size=8, seed=11,
                lr=.001, eval_every=500, threads=2, freeze_after=None, weight_decay=1e-4,
                gradient_clip=1., range_weight=.01, peak_weight=.01, soft_bound=2., peak_bound=4.,
                perceptual_weight=0., gram_weight=0., edge_weight=0.,
                curriculum='none', relu_steps=3000, blend_steps=1000, bn_settle_steps=500,
                record_unstable_eval=False,
                blocks=2, mode='distill', warmup=200, act_lr=3e-4, conv_lr=1e-4,
                feature_weight=.1, calibration_images=128)
SECTIONS = {
    'teacher': {'style': 'style'},
    'student': {k: k for k in ('architecture','width','residual_blocks','activation')},
    'data': {'cache': 'cache', 'images': 'data'},
    'training': {**{k: k for k in ('device','steps','batch_size','seed','lr','eval_every','threads',
                                  'weight_decay','gradient_clip','record_unstable_eval')}, 'bn_freeze_after': 'freeze_after'},
    'curriculum': {'type':'curriculum', 'relu_steps':'relu_steps', 'blend_steps':'blend_steps',
                   'bn_settle_steps':'bn_settle_steps'},
    'loss': {k: k for k in ('range_weight','peak_weight','soft_bound','peak_bound',
                           'perceptual_weight','gram_weight','edge_weight')},
    'legacy': {k: k for k in ('blocks','mode','warmup','act_lr','conv_lr','feature_weight','calibration_images')},
}


def read_config(path):
    values = dict(DEFAULTS)
    if path is None:
        return values
    source = json.loads(Path(path).read_text(encoding='utf-8'))
    unknown = set(source) - set(SECTIONS) - {'output'}
    if unknown:
        raise ValueError(f'Unknown configuration sections: {sorted(unknown)}')
    for section, mapping in SECTIONS.items():
        content = source.get(section, {})
        if not isinstance(content, dict) or set(content) - set(mapping):
            raise ValueError(f'Unknown or invalid {section} configuration')
        values.update({mapping[k]: v for k, v in content.items()})
    if 'output' in source:
        values['output'] = source['output']
    return values


def validate_config(v):
    if v['architecture'] not in ('fhe_style', 'legacy_xinet'):
        raise ValueError('architecture must be fhe_style or legacy_xinet')
    if v['style'] not in ('picasso', 'spaghetti', 'all') or v['width'] not in ('c64', 'c96'):
        raise ValueError('Unknown style or width')
    if v['activation'] not in ('poly', 'relu', 'aespa_herpn'):
        raise ValueError('activation must be poly, relu or aespa_herpn')
    if v['device'] not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    if v['curriculum'] not in ('none','relu_to_herpn'):
        raise ValueError('Unknown activation curriculum')
    if type(v['record_unstable_eval']) is not bool:
        raise ValueError('record_unstable_eval must be boolean')
    if v['curriculum']!='none':
        if v['architecture']!='fhe_style' or v['activation']!='aespa_herpn':
            raise ValueError('ReLU to HerPN curriculum requires the HerPN fhe_style model')
        for k in ('relu_steps','blend_steps'):
            if type(v[k]) is not int or v[k]<1:
                raise ValueError(f'{k} must be a positive integer')
        if type(v['bn_settle_steps']) is not int or v['bn_settle_steps']<0:
            raise ValueError('bn_settle_steps must be nonnegative')
        if v['freeze_after']!=v['relu_steps']+v['blend_steps']+v['bn_settle_steps']:
            raise ValueError('BN freeze must follow ReLU, blend and pure-HerPN settling phases')
    for name in ('steps','batch_size','eval_every','threads','residual_blocks','calibration_images'):
        if type(v[name]) is not int or v[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name in ('lr','gradient_clip','act_lr','conv_lr','soft_bound','peak_bound'):
        if not isinstance(v[name], (int, float)) or not math.isfinite(v[name]) or v[name] <= 0:
            raise ValueError(f'{name} must be finite and positive')
    for name in ('weight_decay','range_weight','peak_weight','feature_weight',
                 'perceptual_weight','gram_weight','edge_weight'):
        if not isinstance(v[name], (int, float)) or not math.isfinite(v[name]) or v[name] < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if type(v['seed']) is not int or v['seed'] < 0:
        raise ValueError('seed must be a nonnegative integer')
    freeze = v['freeze_after']
    if freeze is not None and (type(freeze) is not int or freeze < 1 or v['activation'] != 'aespa_herpn' or v['architecture'] != 'fhe_style'):
        raise ValueError('bn_freeze_after requires AESPA HerPN and a positive integer')
    if v['architecture'] == 'legacy_xinet':
        if any(v[k] for k in ('perceptual_weight','gram_weight','edge_weight')):
            raise ValueError('Teacher-output auxiliary losses require fhe_style architecture')
        if not v['data'] or v['blocks'] not in (2, 5) or v['mode'] not in ('distill','kd-only','direct'):
            raise ValueError('Legacy XiNet needs data.images, blocks 2 or 5 and a valid mode')
        if type(v['warmup']) is not int or v['warmup'] < 0:
            raise ValueError('legacy.warmup must be a nonnegative integer')


def source_hashes():
    from fhe_tools.assets import sha256
    return {p.relative_to(ROOT).as_posix(): sha256(p)
            for pkg in ('fhe_xinet','fhe_distill','fhe_tools')
            for p in sorted((ROOT/'src'/pkg).glob('*.py'))}


def run(values, resume=False):
    validate_config(values)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if values['device'] == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    from filelock import FileLock
    from fhe_tools.assets import MODELS, sha256
    from .data import Images, load_training_pairs
    torch.set_num_threads(values['threads'])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if values['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable; refusing a silent CPU fallback')
    styles = list(MODELS) if values['style'] == 'all' else [values['style']]
    for style in styles:
        args = SimpleNamespace(**dict(values, style=style, resume=resume))
        if args.architecture == 'legacy_xinet':
            from .legacy import run_training
            train, val = Images(Path(args.data)/'train'), Images(Path(args.data)/'val')
            if set(train.hashes).intersection(val.hashes):
                raise ValueError('Train/validation overlap')
            args.validate_every = args.eval_every
            args.source_sha256 = source_hashes()
            folder = Path(args.output)/style/f'legacy_r{args.blocks}'/args.mode
            folder.mkdir(parents=True, exist_ok=True)
            with FileLock(str(folder/'.lock'), timeout=0):
                run_training(args, MODELS[style], train, val, folder, args.device)
        else:
            from .trainer import run_training
            pairs, manifest = load_training_pairs(Path(args.cache), style)
            cfg = {k: getattr(args, k) for k in ('style','architecture','width','residual_blocks','activation',
                   'device','seed','batch_size','lr','eval_every','threads','freeze_after','weight_decay',
                   'gradient_clip','range_weight','peak_weight','soft_bound','peak_bound',
                   'perceptual_weight','gram_weight','edge_weight',
                   'curriculum','relu_steps','blend_steps','bn_settle_steps','record_unstable_eval')}
            cfg.update(source_sha256=source_hashes(), cache_manifest_sha256=sha256(Path(args.cache)/'manifest.json'),
                       teacher_sha256=manifest['teachers'][style], training_count=len(pairs['train']['inputs']),
                       input_format='BGR NCHW pixel/127.5-1; output raw normalized pixels',
                       objective='MSE + .25 L1 + range_weight*soft + peak_weight*peak + weighted teacher-output perceptual/Gram/edge',
                       runtime={'torch':str(torch.__version__), 'cuda':torch.version.cuda,
                                'cudnn':torch.backends.cudnn.version(), 'tf32':False,
                                'deterministic':True, 'device_name':torch.cuda.get_device_name() if args.device=='cuda' else 'CPU'})
            suffix = args.activation + (f'_freeze{args.freeze_after}' if args.freeze_after is not None else '')
            folder = Path(args.output)/style/args.width/suffix
            folder.mkdir(parents=True, exist_ok=True)
            with FileLock(str(folder/'.lock'), timeout=0):
                run_training(args, pairs, manifest, cfg, folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='JSON experiment configuration')
    parser.add_argument('--style', choices=('picasso','spaghetti','all'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--device', choices=('cpu','cuda'))
    parser.add_argument('--threads', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Validate and print resolved settings without loading data or training')
    args = parser.parse_args(argv)
    try:
        values = read_config(args.config)
        for key in ('style','output','steps','device','threads'):
            if getattr(args, key) is not None:
                values[key] = str(args.output) if key == 'output' else getattr(args, key)
        validate_config(values)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(values, indent=2))
        return
    run(values, args.resume)
