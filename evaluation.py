from itertools import combinations
from statistics import mean
from typing import NamedTuple

import torch
from sklearn.metrics import f1_score

from training.frozen_features import padded_forward


class DeviceCountMetrics(NamedTuple):
    available: int
    subsets: int
    accuracy: float
    macro_f1: float


@torch.inference_mode()
def evaluate_subsets(model, test, cfg):
    model.eval()
    windows, labels = test
    nodes, batch_size = cfg['dataset_cfg']['node_num'], cfg['batch_size']
    device = next(model.parameters()).device
    batches = windows.to(device).unflatten(-1, (nodes, -1)).split(batch_size)
    targets = labels.cpu().numpy()
    summary = []
    for count in range(nodes, 0, -1):
        accuracies, macro_f1s = [], []
        for kept in combinations(range(nodes), count):
            keep = torch.zeros(nodes, dtype=torch.bool, device=device)
            keep[list(kept)] = True
            predictions = torch.cat([
                padded_forward(model, (batch * keep[:, None]).flatten(-2), batch_size).argmax(dim=1)
                for batch in batches
            ]).cpu().numpy()
            accuracies.append(float((predictions == targets).mean()))
            macro_f1s.append(float(f1_score(targets, predictions, average='macro', zero_division=0)))
        summary.append(DeviceCountMetrics(count, len(accuracies), mean(accuracies), mean(macro_f1s)))
    return summary
