from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def split_indices(window_count, seed):
    rng = np.random.RandomState(seed)
    permutation = rng.permutation(window_count)
    train_count = int(window_count * 0.9)
    training_order = rng.permutation(train_count)
    return permutation[:train_count][training_order], permutation[train_count:]


def load_subjects(cfg, subjects):
    data_cfg = cfg['dataset_cfg']
    if "subject_dir" in cfg:
        folder = Path(cfg["subject_dir"])
    else:
        dataset = cfg['dataset']
        folder = Path(cfg['data_root']) / dataset / f"{dataset}_{cfg['dataset_version']}"
    inputs, labels = [], []
    for subject in subjects:
        windows = np.load(folder / f'sub_{subject}_data.npy').astype(np.float32)
        raw_labels = np.load(folder / f'sub_{subject}_label.npy')
        targets = raw_labels.astype(np.int64)
        if targets.ndim != 1 or not np.array_equal(raw_labels, targets):
            raise ValueError(f'Expected one integer label per window for subject {subject}')
        if windows.shape != (len(targets), data_cfg['seq_len'], data_cfg['dimension']):
            raise ValueError(f'Unexpected window shape for subject {subject}: {windows.shape}')
        if not np.isfinite(windows).all() or np.any((targets < 0) | (targets >= data_cfg['activity_label_size'])):
            raise ValueError(f'Invalid windows or labels for subject {subject}')
        inputs.append(windows)
        labels.append(targets)

    return np.concatenate(inputs), np.concatenate(labels)


def load_training_split(cfg):
    subjects = [subject for subject in range(cfg['dataset_cfg']['user_label_size'])
                if subject not in cfg['test_user']]
    windows, targets = load_subjects(cfg, subjects)
    if len(windows) < 2:
        raise ValueError('Training and validation each require at least one window')
    train_indices, valid_indices = split_indices(len(windows), cfg['split_seed'])
    train = torch.from_numpy(windows[train_indices]), torch.from_numpy(targets[train_indices])
    valid = torch.from_numpy(windows[valid_indices]), torch.from_numpy(targets[valid_indices])
    return train, valid


def load_test_split(cfg):
    windows, targets = load_subjects(cfg, cfg['test_user'])
    if not len(windows):
        raise ValueError('Final evaluation requires at least one test window')
    return torch.from_numpy(windows), torch.from_numpy(targets)


def loader(data, cfg, shuffle=False):
    return DataLoader(TensorDataset(*data), batch_size=cfg["batch_size"], shuffle=shuffle,
                      num_workers=0, pin_memory=True, drop_last=False)
