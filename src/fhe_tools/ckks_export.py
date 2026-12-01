"""Export a folded c64 student and 128x128 inputs for the CKKS backends."""
import argparse
import copy
import json
from pathlib import Path

import torch
from fhe_distill.checkpoints import load_inference
from fhe_distill.data import image_tensor
from fhe_xinet.student import FHEStyleNet
from .assets import sha256
from .ckks_io import write_tensors


def validate_model(model):
    if (not isinstance(model, FHEStyleNet) or model.width != 'c64'
            or model.residual_blocks != 3 or model.activation != 'poly'):
        raise ValueError('CKKS requires a folded c64 student with three residual blocks and quadratic activations')
    if any(block.gain != 1 for block in model.body):
        raise ValueError('Residual gains must be folded into the convolution weights')
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError('Checkpoint contains nonfinite coefficients')


@torch.inference_mode()
def export(checkpoint, images, output):
    checkpoint, output = Path(checkpoint), Path(output)
    images = [Path(path) for path in images]
    if output.exists():
        raise FileExistsError('Use a new export directory')
    if not images or any(not path.is_file() for path in images):
        raise ValueError('Provide at least one existing input image')
    names = [path.stem.casefold() for path in images]
    if len(set(names)) != len(names) or 'weights' in names:
        raise ValueError('Input image stems must be unique and cannot be weights')
    digest = sha256(checkpoint)
    model, state = load_inference(checkpoint)
    validate_model(model)
    double = copy.deepcopy(model).double()
    output.mkdir(parents=True)
    write_tensors(output / 'weights.bin', {k: v.numpy() for k, v in model.state_dict().items()})
    samples = []
    for path in images:
        x = image_tensor(path)[None] / 127.5 - 1
        y, y64 = model(x), double(x.double())
        if not torch.isfinite(y).all() or not torch.isfinite(y64).all():
            raise FloatingPointError(f'Nonfinite plaintext output for {path}')
        payload = path.stem + '.bin'
        write_tensors(output / payload, {'input': x[0].numpy(),
                                        'pytorch_fp32': y[0].numpy(),
                                        'pytorch_fp64': y64[0].numpy()})
        samples.append({'filename': path.as_posix(), 'image_sha256': sha256(path), 'payload': payload,
                        'fp32_fp64_max_error_pixels': (y.double() - y64).abs().max().item() * 127.5,
                        'output_max_abs_normalized': y64.abs().max().item()})
    if sha256(checkpoint) != digest:
        raise RuntimeError('Checkpoint changed during export')
    manifest = {'model': checkpoint.as_posix(), 'checkpoint_sha256': digest,
                'style': state.get('config', {}).get('style'), 'step': state.get('step'),
                'device': 'cpu', 'width': 'c64', 'input_shape': [3, 128, 128],
                'preprocessing': 'EXIF transpose; RGB center fit 128x128 BILINEAR; BGR /127.5 -1',
                'output': 'Raw normalized BGR; no clipping; finiteness is not a stability qualification',
                'weights_export': 'Float32 tensors represented as float64; no CKKS plaintext encoding or encoded-weight cache',
                'target_error_pixels': {'max_abs': .1, 'rmse': .01}, 'samples': samples,
                'files': {p.name: sha256(p) for p in output.glob('*.bin')}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Exported final.pt, not training last.pt')
    parser.add_argument('--images', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(json.dumps(export(args.checkpoint, args.images, args.output), indent=2))


if __name__ == '__main__':
    main()
