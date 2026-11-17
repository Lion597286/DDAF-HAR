import torch
from torch.nn import functional as F


def temporal_reconstruction(batch):
    per_time = (batch.reconstructed - batch.target).square().mean(dim=(2, 3))
    return (per_time.masked_fill(~batch.time_mask, 0.0).sum(dim=1) / batch.time_mask.sum(dim=1)).mean()


def spatial_reconstruction(batch):
    per_device = (batch.reconstructed - batch.target).square().mean(dim=(1, 3))
    return (per_device.masked_fill(~batch.device_mask, 0.0).sum(dim=1) / batch.device_mask.sum(dim=1)).mean()


def representation_consistency(incomplete, complete):
    incomplete = F.normalize(incomplete.mean(dim=1), dim=-1)
    complete = F.normalize(complete.detach().mean(dim=1), dim=-1)
    return F.mse_loss(incomplete, complete)


def feature_variance(incomplete):
    pooled = incomplete.mean(dim=1)
    std = torch.sqrt(pooled.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(0.5 - std).mean()


def pretraining_loss(batch, cfg):
    temporal = temporal_reconstruction(batch)
    spatial = spatial_reconstruction(batch)
    consistency = representation_consistency(batch.incomplete_features, batch.complete_features)
    loss = temporal + cfg['spatial_weight'] * spatial + cfg['consistency_weight'] * consistency
    if cfg['variance_weight']:
        loss = loss + cfg['variance_weight'] * feature_variance(batch.incomplete_features)
    return loss


def three_view_loss(full, mild, severe, labels):
    return F.cross_entropy(full, labels) + 0.5 * F.cross_entropy(mild, labels) + F.cross_entropy(severe, labels)
