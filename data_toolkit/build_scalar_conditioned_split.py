import os
import glob
import json
import argparse
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description='Build train/test manifests for scalar-conditioned flow training using the original SC-VAE split.')
    parser.add_argument('--source_dir', type=str, required=True, help='Original O-Voxel directory used for SC-VAE training.')
    parser.add_argument('--latent_dir', type=str, required=True, help='Directory containing extracted latent .npz files.')
    parser.add_argument('--conditioning_dir', type=str, required=True, help='Directory containing scalar conditioning .npz files.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save train/test manifest files.')
    parser.add_argument('--seed', type=int, default=20260310, help='Split seed. Must match SC-VAE training.')
    parser.add_argument('--test_ratio', type=float, default=0.1, help='Test ratio. Must match SC-VAE training.')
    parser.add_argument('--source_pattern', type=str, default='*.npz')
    parser.add_argument('--latent_pattern', type=str, default='*.npz')
    parser.add_argument('--latent_suffixes_to_strip', nargs='*', default=['_ovox'])
    return parser.parse_args()


def strip_suffixes(name, suffixes):
    for suffix in suffixes:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return name


def split_indices(num_items, test_ratio, seed):
    if not 0 < test_ratio < 1:
        raise ValueError(f'test_ratio must be between 0 and 1, got {test_ratio}')
    if num_items < 2:
        raise ValueError('Need at least 2 items to split.')
    indices = np.arange(num_items)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    num_test = int(round(len(indices) * test_ratio))
    num_test = min(max(num_test, 1), len(indices) - 1)
    test_indices = indices[:num_test].tolist()
    train_indices = indices[num_test:].tolist()
    return train_indices, test_indices


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    source_paths = sorted(glob.glob(os.path.join(args.source_dir, args.source_pattern)))
    if not source_paths:
        raise FileNotFoundError(f'No source files found in {args.source_dir}')

    source_instances = [
        strip_suffixes(os.path.splitext(os.path.basename(path))[0], args.latent_suffixes_to_strip)
        for path in source_paths
    ]
    train_indices, test_indices = split_indices(len(source_instances), args.test_ratio, args.seed)
    train_instances = [source_instances[i] for i in train_indices]
    test_instances = [source_instances[i] for i in test_indices]

    latent_paths = sorted(glob.glob(os.path.join(args.latent_dir, args.latent_pattern)))
    latent_instances = {
        strip_suffixes(os.path.splitext(os.path.basename(path))[0], args.latent_suffixes_to_strip)
        for path in latent_paths
    }
    conditioning_instances = {
        os.path.splitext(os.path.basename(path))[0]
        for path in glob.glob(os.path.join(args.conditioning_dir, '*.npz'))
    }
    available_instances = latent_instances & conditioning_instances

    train_filtered = [instance for instance in train_instances if instance in available_instances]
    test_filtered = [instance for instance in test_instances if instance in available_instances]

    with open(os.path.join(args.output_dir, 'train_instances.txt'), 'w') as f:
        f.write('\n'.join(train_filtered) + ('\n' if train_filtered else ''))
    with open(os.path.join(args.output_dir, 'test_instances.txt'), 'w') as f:
        f.write('\n'.join(test_filtered) + ('\n' if test_filtered else ''))

    summary = {
        'seed': args.seed,
        'test_ratio': args.test_ratio,
        'num_source_instances': len(source_instances),
        'num_train_instances_original': len(train_instances),
        'num_test_instances_original': len(test_instances),
        'num_latent_instances': len(latent_instances),
        'num_conditioning_instances': len(conditioning_instances),
        'num_available_intersection': len(available_instances),
        'num_train_instances_filtered': len(train_filtered),
        'num_test_instances_filtered': len(test_filtered),
        'excluded_from_train_due_to_missing_match': len(train_instances) - len(train_filtered),
        'excluded_from_test_due_to_missing_match': len(test_instances) - len(test_filtered),
    }
    with open(os.path.join(args.output_dir, 'split_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    print(json.dumps(summary, indent=4))


if __name__ == '__main__':
    main()
