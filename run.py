import argparse
from pathlib import Path

from configuration import DATASETS, SEEDS, load_config


def train_model(cfg):
    import torch

    from data import load_training_split
    from randomness import seed_all
    from training.linear_probe import train_head
    from training.pretrain import pretrain

    if not torch.cuda.is_available():
        raise RuntimeError('DDAF-HAR requires CUDA and the CUDA Mamba kernels')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    seed_all(cfg['seed'])
    device = torch.device('cuda:0')
    data = load_training_split(cfg)
    pretrained = pretrain(cfg, data, device)
    return train_head(cfg, data, pretrained, device)


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate DDAF-HAR from scratch.')
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('dataset'))
    args = parser.parse_args()

    from data import load_test_split
    from evaluation import evaluate_subsets

    cfg = load_config(args.dataset, args.seed, args.data_root)
    model = train_model(cfg)
    test = load_test_split(cfg)
    rows = evaluate_subsets(model, test, cfg)
    nodes = cfg['dataset_cfg']['node_num']
    print(f'Held-out test results | {args.dataset} | seed {args.seed} | {len(test[1])} windows')
    print(f'{"Devices":>9} {"Subsets":>8} {"Accuracy (%)":>14} {"Macro F1 (%)":>14}')
    for row in rows:
        devices = f'{row.available}/{nodes}'
        print(f'{devices:>9} {row.subsets:>8} {100 * row.accuracy:>14.2f} {100 * row.macro_f1:>14.2f}')


if __name__ == '__main__':
    main()
