from typing import NamedTuple

import torch
from torch import nn

from masking import mask_devices, mask_time, spatial_mask_limit

from .initialization import initialize_layers
from .reconstruction_decoder import ReconstructionDecoder
from .spatial_encoder import DeviceSetSpatialEncoder
from .temporal_encoder import TemporalEncoder


class ReconstructionBatch(NamedTuple):
    reconstructed: torch.Tensor
    target: torch.Tensor
    device_mask: torch.Tensor
    time_mask: torch.Tensor
    incomplete_features: torch.Tensor
    complete_features: torch.Tensor


class DDAFPretraining(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.nodes = cfg['dataset_cfg']['node_num']
        self.spatial_encoder = DeviceSetSpatialEncoder(cfg)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg['embed_dim']))
        self.temporal_encoder = TemporalEncoder(cfg)
        self.decoder = ReconstructionDecoder(cfg)
        nn.init.normal_(self.mask_token, std=0.02)
        self.apply(initialize_layers)

    def forward(self, inputs, progress):
        target = inputs.unflatten(-1, (self.nodes, -1))
        max_masked = spatial_mask_limit(self.cfg, progress)
        incomplete, device_mask = mask_devices(target, max_masked)
        complete_features = self.spatial_encoder(target)
        incomplete_features = self.spatial_encoder(incomplete)
        masked_features, time_mask = mask_time(incomplete_features, self.mask_token, self.cfg['mask_ratio'],
                                               self.cfg['temporal_span_ratio'])
        reconstructed = self.decoder(self.temporal_encoder(masked_features)).reshape_as(target)
        return ReconstructionBatch(reconstructed, target, device_mask, time_mask,
                                   incomplete_features, complete_features)
