import torch
from torch import nn

from .masked_attention import MissingDeviceAttention


def available_devices(windows):
    return windows.abs().sum(dim=(1, 3)) > 0


def gated_fusion(interactions, scores, available):
    masked_scores = scores.masked_fill(~available, -torch.inf)
    safe_scores = masked_scores.masked_fill(~available.any(dim=-1, keepdim=True), 0.0)
    weights = safe_scores.softmax(dim=-1).masked_fill(~available, 0.0)
    return (weights.unsqueeze(-1) * interactions).sum(dim=2)


class DeviceSetSpatialEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        data = cfg['dataset_cfg']
        self.embed_dim = cfg['embed_dim']
        self.use_layer_norm = cfg['dataset'] == 'realdisp'
        self.device_conv = nn.Conv1d(data['node_dim'], self.embed_dim, kernel_size=5, padding=2)
        self.device_norm = (nn.LayerNorm(self.embed_dim) if self.use_layer_norm
                            else nn.BatchNorm1d(self.embed_dim))
        self.device_embed = nn.Parameter(torch.zeros(1, 1, data['node_num'], self.embed_dim))
        self.availability_embed = nn.Embedding(2, self.embed_dim)
        self.device_attn = MissingDeviceAttention(self.embed_dim, cfg['num_heads'], cfg['attention_epsilon'])
        self.attn_norm = nn.LayerNorm(self.embed_dim)
        self.ffn = nn.Sequential(nn.LayerNorm(self.embed_dim), nn.Linear(self.embed_dim, self.embed_dim * 2),
                                 nn.GELU(), nn.Linear(self.embed_dim * 2, self.embed_dim))
        self.gate = nn.Linear(self.embed_dim, 1)
        self.act = nn.GELU()
        nn.init.xavier_uniform_(self.device_conv.weight)
        nn.init.zeros_(self.device_conv.bias)
        nn.init.normal_(self.device_embed, std=0.02)
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, windows):
        batch, steps, nodes, channels = windows.shape
        available = available_devices(windows)
        streams = windows.permute(0, 2, 3, 1).reshape(batch * nodes, channels, steps)
        encoded = self.device_conv(streams)
        if self.use_layer_norm:
            encoded = encoded.reshape(batch, nodes, self.embed_dim, steps).permute(0, 3, 1, 2)
            encoded = self.act(self.device_norm(encoded))
        else:
            encoded = self.act(self.device_norm(encoded))
            encoded = encoded.reshape(batch, nodes, self.embed_dim, steps).permute(0, 3, 1, 2)
        valid_at_time = available.unsqueeze(1).expand(batch, steps, nodes)
        embedded = encoded + self.device_embed + self.availability_embed(valid_at_time.long())
        embedded = embedded.reshape(batch * steps, nodes, self.embed_dim)
        attended = self.device_attn(embedded, valid_at_time.reshape(batch * steps, nodes))
        devices = self.attn_norm(embedded + attended)
        devices = (devices + self.ffn(devices)).reshape(batch, steps, nodes, self.embed_dim)
        return gated_fusion(devices, self.gate(devices).squeeze(-1), valid_at_time)
