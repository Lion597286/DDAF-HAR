import math

import torch
from torch import nn

from data import loader
from models.pretraining import DDAFPretraining

from .objectives import pretraining_loss, temporal_reconstruction


@torch.no_grad()
def validate_pretraining(model, batches, device, progress):
    model.eval()
    total, samples = 0.0, 0
    for inputs, _ in batches:
        reconstruction = model(inputs.to(device), progress)
        total += float(temporal_reconstruction(reconstruction)) * len(inputs)
        samples += len(inputs)
    loss = total / samples
    if not math.isfinite(loss):
        raise FloatingPointError('Nonfinite validation temporal MSE')
    return loss


def pretrain(cfg, data, device):
    model = DDAFPretraining(cfg).to(device)
    pre_cfg = dict(cfg, batch_size=cfg['pre_batch_size'])
    train_batches = loader(data[0], pre_cfg, shuffle=True)
    valid_batches = loader(data[1], pre_cfg)
    optimizer_class = getattr(torch.optim, cfg['pre_optimizer'])
    optimizer = optimizer_class(model.parameters(), lr=cfg['pre_lr'], weight_decay=cfg['pre_weight_decay'])
    best, wait, best_state = float('inf'), 0, None
    for epoch in range(1, cfg['epoch'] + 1):
        progress = epoch / cfg['epoch']
        model.train()
        for inputs, _ in train_batches:
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(inputs.to(device), progress)
            loss = pretraining_loss(reconstruction, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite pretraining objective')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg['pre_grad_clip'], error_if_nonfinite=True)
            optimizer.step()
        if epoch % cfg['pretrain_eval_interval'] == 0 or epoch == cfg['epoch']:
            validation_loss = validate_pretraining(model, valid_batches, device, progress)
            if validation_loss < best:
                best, wait = validation_loss, 0
                best_state = {
                    name: {key: value.detach().cpu().clone() for key, value in encoder.state_dict().items()}
                    for name, encoder in (('spatial_encoder', model.spatial_encoder),
                                          ('temporal_encoder', model.temporal_encoder))
                }
            else:
                wait += 1
        if wait >= cfg['pretrain_patience']:
            break
    return best_state
