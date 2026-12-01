"""Prepare teacher pairs separately from training, without overwriting valid caches."""
import argparse
import os


def main():
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--count', type=int, default=1800)
    parser.add_argument('--format', choices=('mapped','pilot'), default='mapped')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if min(args.count, args.batch_size, args.threads) < 1:
        parser.error('Counts must be positive')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    from fhe_distill.data import prepare, prepare_pilot
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.format == 'mapped':
        prepare(args.data, args.cache, args.seed, args.count, args.batch_size)
    else:
        prepare_pilot(args.data, args.cache, args.count, args.seed, args.batch_size)


if __name__ == '__main__':
    main()
