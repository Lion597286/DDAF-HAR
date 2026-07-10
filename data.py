import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class IMUDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __getitem__(self, index):
        return torch.from_numpy(self.data[index]).float(), torch.tensor(self.labels[index]).long()

    def __len__(self):
        return len(self.data)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_data_dir(explicit_path=None):
    base_dir = Path(__file__).resolve().parent
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    candidates.extend(
        [
            base_dir / "dataset" / "opp_30_60",
            base_dir.parent / "dataset" / "opp" / "opp_30_60",
        ]
    )
    for candidate in candidates:
        candidate = candidate.resolve()
        if all((candidate / f"sub_{i}_data.npy").is_file() for i in range(4)) and all(
            (candidate / f"sub_{i}_label.npy").is_file() for i in range(4)
        ):
            return candidate
    checked = "\n".join(str(path.resolve()) for path in candidates)
    raise FileNotFoundError(f"OPPORTUNITY data was not found. Checked:\n{checked}")


def split_windows(data, labels, training_rate):
    order = np.arange(data.shape[0])
    np.random.shuffle(order)
    data = data[order]
    labels = labels[order]
    split = int(data.shape[0] * training_rate)
    label_offset = int(labels.min())
    return data[:split], labels[:split] - label_offset, data[split:], labels[split:] - label_offset


def load_opportunity(data_dir, test_users=(0,), user_count=4):
    train_data = []
    train_labels = []
    test_data = []
    test_labels = []
    for user_id in range(user_count):
        data = np.load(data_dir / f"sub_{user_id}_data.npy").astype(np.float32)
        labels = np.load(data_dir / f"sub_{user_id}_label.npy").astype(np.int64)
        if user_id in test_users:
            test_data.append(data)
            test_labels.append(labels)
        else:
            train_data.append(data)
            train_labels.append(labels)
    if not train_data or not test_data:
        raise ValueError("Both training users and test users are required.")
    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)
    test_data = np.concatenate(test_data, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)
    train_data, train_labels, valid_data, valid_labels = split_windows(train_data, train_labels, 0.9)
    train_data, train_labels, _, _ = split_windows(train_data, train_labels, 1.0)
    return {
        "train_data": train_data,
        "train_labels": train_labels,
        "valid_data": valid_data,
        "valid_labels": valid_labels,
        "test_data": test_data,
        "test_labels": test_labels,
    }


def build_loader(data, labels, batch_size, shuffle, num_workers, pin_memory):
    return DataLoader(
        IMUDataset(data, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
