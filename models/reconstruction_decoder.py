import numpy as np
import torch
from timm.models.vision_transformer import Block
from torch import nn


def sinusoidal_positions(steps, width):
    frequencies = np.arange(width // 2, dtype=float) / (width / 2)
    frequencies = 1.0 / 10000**frequencies
    positions = np.arange(steps, dtype=np.float32)
    phases = np.einsum('t,d->td', positions, frequencies)
    return torch.from_numpy(np.concatenate([np.sin(phases), np.cos(phases)], axis=1)).float().unsqueeze(0)


class ReconstructionDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        data = cfg['dataset_cfg']
        width = cfg['decoder_embed_dim']
        self.projection = nn.Linear(cfg['embed_dim'], width)
        self.register_buffer('positions', sinusoidal_positions(data['seq_len'], width))
        self.blocks = nn.ModuleList([
            Block(width, cfg['decoder_num_heads'], cfg['mlp_ratio'], qkv_bias=True, norm_layer=nn.LayerNorm)
            for _ in range(cfg['decoder_depth'])
        ])
        self.norm = nn.LayerNorm(width)
        self.reconstruction = nn.Linear(width, data['dimension'])

    def forward(self, sequence):
        sequence = self.projection(sequence) + self.positions
        for block in self.blocks:
            sequence = block(sequence)
        return self.reconstruction(self.norm(sequence))
