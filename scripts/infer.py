"""CPU image inference for preserved teachers, legacy students and current students."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new file')
    if args.threads < 1:
        parser.error('threads must be positive')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    from PIL import Image
    from fhe_distill.checkpoints import load_inference, LEGACY_FORMAT
    from fhe_distill.data import image_tensor
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model, state = load_inference(args.checkpoint)
    x = image_tensor(args.image)[None]
    fmt = state.get('format')
    with torch.inference_mode():
        y = model(x if fmt in (None, LEGACY_FORMAT) else x/127.5-1)
        if fmt == LEGACY_FORMAT:
            y = y.sigmoid()*255
        elif fmt is not None:
            y = (y+1)*127.5
    if not torch.isfinite(y).all():
        raise FloatingPointError('Nonfinite image output')
    rgb = y[0].flip(0).permute(1,2,0).clamp(0,255).round().byte().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
