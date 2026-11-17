import copy

import torch
from sklearn.metrics import f1_score
from torch import nn

from models.classifier import DDAFClassifier
from randomness import seed_all

from .frozen_features import cache_features
from .objectives import three_view_loss


def subset_indices(batch, nodes, low, high, generator, device):
    levels = torch.arange(low, high + 1, device=device)
    counts = levels.repeat((batch + len(levels) - 1) // len(levels))[:batch]
    counts = counts[torch.randperm(batch, generator=generator, device=device)]
    permutation = torch.rand(batch, nodes, generator=generator, device=device).argsort(dim=1)
    missing = torch.zeros(batch, nodes, dtype=torch.bool, device=device)
    missing.scatter_(1, permutation, torch.arange(nodes, device=device)[None, :] < counts[:, None])
    bits = 2 ** torch.arange(nodes, device=device)
    return ((~missing).long() * bits).sum(1)


@torch.no_grad()
def selection_score(head, features, labels, batch_size):
    head.eval()
    logits = torch.cat([head(part) for part in features.split(batch_size)])
    return f1_score(labels.cpu().numpy(), logits.argmax(1).cpu().numpy(), average='macro', zero_division=0)


def train_candidate(head, initial, features, valid_features, labels, valid_labels, cfg, lr, device):
    head.load_state_dict(initial)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['fine_epoch'], eta_min=1e-6)
    shuffle_rng = torch.Generator().manual_seed(cfg['seed'] + 1000)
    augmentation_rng = torch.Generator(device=device).manual_seed(cfg['seed'] + 2000)
    nodes, batch_size = cfg['dataset_cfg']['node_num'], cfg['batch_size']
    full = (1 << nodes) - 1
    best_f1, best_state, wait = -1.0, None, 0
    for _ in range(cfg['fine_epoch']):
        head.train()
        order = torch.randperm(len(labels), generator=shuffle_rng).to(device)
        for indices in order.split(batch_size):
            mild = subset_indices(len(indices), nodes, 1, nodes // 2, augmentation_rng, device)
            severe = subset_indices(len(indices), nodes, nodes // 2 + 1, nodes - 1, augmentation_rng, device)
            views = torch.cat([features[full, indices], features[mild, indices], features[severe, indices]])
            clean_logits, mild_logits, severe_logits = head(views).chunk(3)
            y = labels[indices]
            loss = three_view_loss(clean_logits, mild_logits, severe_logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite head loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        f1 = selection_score(head, valid_features, valid_labels, batch_size)
        if f1 > best_f1:
            best_f1, wait = f1, 0
            best_state = copy.deepcopy(head.state_dict())
        else:
            wait += 1
        if wait >= 30:
            break
    return best_f1, best_state


def train_head(cfg, data, pretrained, device):
    model = DDAFClassifier(cfg)
    model.spatial_encoder.load_state_dict(pretrained['spatial_encoder'])
    model.temporal_encoder.load_state_dict(pretrained['temporal_encoder'])
    seed_all(cfg['seed'] + 3000)
    nn.init.trunc_normal_(model.head.weight, std=2e-5)
    nn.init.zeros_(model.head.bias)
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    model.to(device).eval()
    initial = copy.deepcopy(model.head.state_dict())
    features, valid_features = cache_features(model, cfg, data, device)
    labels, valid_labels = data[0][1].to(device), data[1][1].to(device)
    candidates = [train_candidate(model.head, initial, features, valid_features, labels, valid_labels,
                                  cfg, lr, device) for lr in (0.005, 0.001, 0.0001)]
    _, weights = max(candidates, key=lambda candidate: candidate[0])
    model.head.load_state_dict(weights)
    return model.eval()
