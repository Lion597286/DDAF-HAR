import torch
from mamba_ssm import Mamba
from torch import nn


class BidirectionalMambaBlock(nn.Module):
    def __init__(self, features, state_size, convolution, expansion, local_scale):
        super().__init__()
        self.norm = nn.LayerNorm(features)
        self.local = nn.Sequential(nn.Conv1d(features, features, kernel_size=3, padding=1, groups=features),
                                   nn.Conv1d(features, features, kernel_size=1), nn.GELU())
        self.mamba_fwd = Mamba(d_model=features, d_state=state_size, d_conv=convolution, expand=expansion)
        self.mamba_bwd = Mamba(d_model=features, d_state=state_size, d_conv=convolution, expand=expansion)
        self.proj = nn.Linear(2 * features, features)
        self.local_scale = nn.Parameter(torch.tensor(local_scale))
        self.gate = nn.Sequential(nn.Linear(features, features), nn.Sigmoid())

    def forward(self, sequence):
        normalized = self.norm(sequence)
        local = self.local(normalized.transpose(1, 2)).transpose(1, 2)
        forward = self.mamba_fwd(normalized)
        backward = self.mamba_bwd(normalized.flip(dims=[1])).flip(dims=[1])
        update = self.proj(torch.cat([forward, backward], dim=-1)) + self.local_scale * local
        return sequence + update * self.gate(update)


class TemporalEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        features = cfg['embed_dim']
        self.input_norm = nn.LayerNorm(features)
        self.blocks = nn.ModuleList([
            BidirectionalMambaBlock(features, cfg['mamba_d_state'], cfg['mamba_d_conv'],
                                    cfg['mamba_expand'], cfg['mamba_local_scale'])
            for _ in range(cfg['depth'])
        ])
        self.output_norm = nn.LayerNorm(features)

    def forward(self, sequence):
        sequence = self.input_norm(sequence)
        for block in self.blocks:
            sequence = block(sequence)
        return self.output_norm(sequence)
