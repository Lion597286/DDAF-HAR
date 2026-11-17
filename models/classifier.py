import torch
from torch import nn

from .initialization import initialize_layers
from .spatial_encoder import DeviceSetSpatialEncoder
from .temporal_encoder import TemporalEncoder


def temporal_statistics(sequence):
    return torch.cat([sequence.mean(dim=1), sequence.amax(dim=1), sequence.std(dim=1, unbiased=False)], dim=-1)


class DDAFClassifier(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        data = cfg['dataset_cfg']
        self.nodes = data['node_num']
        self.spatial_encoder = DeviceSetSpatialEncoder(cfg)
        self.temporal_encoder = TemporalEncoder(cfg)
        self.head = nn.Linear(3 * cfg['embed_dim'], data['activity_label_size'])
        self.apply(initialize_layers)

    def encode(self, inputs):
        spatial = self.spatial_encoder(inputs.unflatten(-1, (self.nodes, -1)))
        return temporal_statistics(self.temporal_encoder(spatial))

    def forward(self, inputs):
        return self.head(self.encode(inputs))
