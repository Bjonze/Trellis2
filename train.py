import os
import sys
import json
import glob
import socket
import argparse
from easydict import EasyDict as edict

import torch
import torch.multiprocessing as mp
import numpy as np
import random

from trellis2 import models, datasets, trainers
from trellis2.datasets.components import DatasetSubset
from trellis2.utils.dist_utils import setup_dist


def _can_bind_master_port(master_addr, master_port):
    try:
        port = int(master_port)
    except (TypeError, ValueError):
        raise ValueError(f'Invalid master_port: {master_port}')

    bind_addr = master_addr
    if master_addr in ('localhost', '127.0.0.1'):
        bind_addr = '127.0.0.1'
    elif master_addr == '0.0.0.0':
        bind_addr = '0.0.0.0'

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((bind_addr, port))
        except OSError:
            return False
    return True


def _find_free_master_port(master_addr):
    bind_addr = '127.0.0.1' if master_addr in ('localhost', '127.0.0.1') else master_addr
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((bind_addr, 0))
        return str(sock.getsockname()[1])


def resolve_master_port(cfg):
    if cfg.num_gpus <= 1:
        return cfg

    requested_port = str(cfg.master_port)
    if requested_port == 'auto':
        cfg.master_port = _find_free_master_port(cfg.master_addr)
        print(f'[DIST] Using auto-selected master port: {cfg.master_port}')
        return cfg

    if _can_bind_master_port(cfg.master_addr, requested_port):
        cfg.master_port = requested_port
        return cfg

    if cfg.num_nodes > 1:
        raise RuntimeError(
            f'Master port {requested_port} is already in use on {cfg.master_addr}. '
            'Please choose a free --master_port and use the same value on all nodes.'
        )

    fallback_port = _find_free_master_port(cfg.master_addr)
    print(
        f'[DIST] Master port {requested_port} is already in use; '
        f'falling back to free port {fallback_port}.'
    )
    cfg.master_port = fallback_port
    return cfg


def find_ckpt(cfg):
    # Load checkpoint
    cfg['load_ckpt'] = None
    if cfg.load_dir != '':
        if cfg.ckpt == 'latest':
            files = glob.glob(os.path.join(cfg.load_dir, 'ckpts', 'misc_*.pt'))
            if len(files) != 0:
                cfg.load_ckpt = max([
                    int(os.path.basename(f).split('step')[-1].split('.')[0])
                    for f in files
                ])
        elif cfg.ckpt == 'none':
            cfg.load_ckpt = None
        else:
            cfg.load_ckpt = int(cfg.ckpt)
    return cfg


def setup_rng(rank):
    torch.manual_seed(rank)
    torch.cuda.manual_seed_all(rank)
    np.random.seed(rank)
    random.seed(rank)


def split_dataset(dataset, test_ratio=0.1, seed=20260310):
    if not 0 < test_ratio < 1:
        raise ValueError(f'test_ratio must be between 0 and 1, got {test_ratio}')
    if len(dataset) < 2:
        raise ValueError('Dataset must contain at least 2 samples to create a train/test split.')

    indices = np.arange(len(dataset))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    num_test = int(round(len(indices) * test_ratio))
    num_test = min(max(num_test, 1), len(indices) - 1)
    test_indices = indices[:num_test].tolist()
    train_indices = indices[num_test:].tolist()

    train_dataset = DatasetSubset(dataset, train_indices, name='train')
    test_dataset = DatasetSubset(dataset, test_indices, name='test')
    return train_dataset, test_dataset


def build_datasets(cfg):
    if 'train_dataset' in cfg and 'eval_dataset' in cfg:
        train_dataset = getattr(datasets, cfg.train_dataset.name)(cfg.data_dir, **cfg.train_dataset.args)
        eval_dataset = getattr(datasets, cfg.eval_dataset.name)(cfg.data_dir, **cfg.eval_dataset.args)
        return train_dataset, eval_dataset, None

    dataset = getattr(datasets, cfg.dataset.name)(cfg.data_dir, **cfg.dataset.args)
    split_cfg = cfg.get('data_split', {'test_ratio': 0.1, 'seed': 20260310})
    train_dataset, test_dataset = split_dataset(
        dataset,
        test_ratio=split_cfg.get('test_ratio', 0.1),
        seed=split_cfg.get('seed', 20260310),
    )
    return train_dataset, test_dataset, split_cfg


def get_model_summary(model):
    model_summary = 'Parameters:\n'
    model_summary += '=' * 128 + '\n'
    model_summary += f'{"Name":<{72}}{"Shape":<{32}}{"Type":<{16}}{"Grad"}\n'
    num_params = 0
    num_trainable_params = 0
    for name, param in model.named_parameters():
        model_summary += f'{name:<{72}}{str(param.shape):<{32}}{str(param.dtype):<{16}}{param.requires_grad}\n'
        num_params += param.numel()
        if param.requires_grad:
            num_trainable_params += param.numel()
    model_summary += '\n'
    model_summary += f'Number of parameters: {num_params}\n'
    model_summary += f'Number of trainable parameters: {num_trainable_params}\n'
    return model_summary


def get_model_overview(model, model_name):
    num_params = sum(param.numel() for param in model.parameters())
    num_trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return '\n'.join([
        f'Backbone: {model_name}',
        f'  Number of parameters: {num_params}',
        f'  Number of trainable parameters: {num_trainable_params}',
    ])


def main(local_rank, cfg):
    # Set up distributed training
    rank = cfg.node_rank * cfg.num_gpus + local_rank
    world_size = cfg.num_nodes * cfg.num_gpus
    if world_size > 1:
        setup_dist(rank, local_rank, world_size, cfg.master_addr, cfg.master_port)

    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')

    # Seed rngs
    setup_rng(rank)

    # Load data
    train_dataset, test_dataset, split_cfg = build_datasets(cfg)

    # Build model
    model_dict = {
        name: getattr(models, model.name)(**model.args).to(device)
        for name, model in cfg.models.items()
    }

    # Model summary
    if rank == 0:
        if split_cfg is None:
            print(f'\nDataset split: train={len(train_dataset)} | test={len(test_dataset)} | explicit datasets')
        else:
            print(f'\nDataset split: train={len(train_dataset)} | test={len(test_dataset)} | seed={split_cfg.get("seed", 20260310)}')
        for name, backbone in model_dict.items():
            model_summary = get_model_summary(backbone)
            print(f'\n\n{get_model_overview(backbone, name)}')
            with open(os.path.join(cfg.output_dir, f'{name}_model_summary.txt'), 'w') as fp:
                print(model_summary, file=fp)

    # Build trainer
    trainer = getattr(trainers, cfg.trainer.name)(
        model_dict,
        train_dataset,
        eval_dataset=test_dataset,
        **cfg.trainer.args,
        output_dir=cfg.output_dir,
        load_dir=cfg.load_dir,
        step=cfg.load_ckpt,
    )

    # Train
    if not cfg.tryrun:
        if cfg.profile:
            trainer.profile()
        else:
            trainer.run()


if __name__ == '__main__':
    # Arguments and config
    parser = argparse.ArgumentParser()
    ## config
    parser.add_argument('--config', type=str, required=True, help='Experiment config file')
    ## io and resume
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--load_dir', type=str, default='', help='Load directory, default to output_dir')
    parser.add_argument('--ckpt', type=str, default='latest', help='Checkpoint step to resume training, default to latest')
    parser.add_argument('--data_dir', type=str, default='./data/', help='Data directory')
    parser.add_argument('--auto_retry', type=int, default=0, help='Number of retries on error')
    ## dubug
    parser.add_argument('--tryrun', action='store_true', help='Try run without training')
    parser.add_argument('--profile', action='store_true', help='Profile training')
    ## multi-node and multi-gpu
    parser.add_argument('--num_nodes', type=int, default=1, help='Number of nodes')
    parser.add_argument('--node_rank', type=int, default=0, help='Node rank')
    parser.add_argument('--num_gpus', type=int, default=-1, help='Number of GPUs per node, default to all')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Master address for distributed training')
    parser.add_argument('--master_port', type=str, default='12345', help='Port for distributed training')
    opt = parser.parse_args()
    opt.load_dir = opt.load_dir if opt.load_dir != '' else opt.output_dir
    opt.num_gpus = torch.cuda.device_count() if opt.num_gpus == -1 else opt.num_gpus
    ## Load config
    config = json.load(open(opt.config, 'r'))
    ## Combine arguments and config
    cfg = edict()
    cfg.update(opt.__dict__)
    cfg.update(config)
    print('\n\nConfig:')
    print('=' * 80)
    print(json.dumps(cfg.__dict__, indent=4))

    # Prepare output directory
    if cfg.node_rank == 0:
        os.makedirs(cfg.output_dir, exist_ok=True)
        ## Save command and config
        with open(os.path.join(cfg.output_dir, 'command.txt'), 'w') as fp:
            print(' '.join(['python'] + sys.argv), file=fp)
        with open(os.path.join(cfg.output_dir, 'config.json'), 'w') as fp:
            json.dump(config, fp, indent=4)

    cfg = resolve_master_port(cfg)

    # Run
    if cfg.auto_retry == 0:
        cfg = find_ckpt(cfg)
        if cfg.num_gpus > 1:
            mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
        else:
            main(0, cfg)
    else:
        for rty in range(cfg.auto_retry):
            try:
                cfg = find_ckpt(cfg)
                if cfg.num_gpus > 1:
                    mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
                else:
                    main(0, cfg)
                break
            except Exception as e:
                print(f'Error: {e}')
                print(f'Retrying ({rty + 1}/{cfg.auto_retry})...')
            