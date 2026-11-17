import math

import torch
from torch import nn
from torch.nn import functional as F


def masked_attention_weights(scores, available_keys, epsilon):
    masked_scores = scores.masked_fill(~available_keys, -torch.inf)
    log_epsilon = math.log(epsilon)
    shift = masked_scores.amax(dim=-1, keepdim=True).clamp_min(log_epsilon).detach()
    numerator = (masked_scores - shift).exp()
    denominator = numerator.sum(dim=-1, keepdim=True) + (log_epsilon - shift).exp()
    return numerator / denominator


class MissingDeviceAttention(nn.MultiheadAttention):
    def __init__(self, features, heads, epsilon):
        super().__init__(features, heads, batch_first=True)
        self.epsilon = epsilon

    def forward(self, devices, available):
        batch, nodes, features = devices.shape
        qkv = F.linear(devices, self.in_proj_weight, self.in_proj_bias)
        qkv = qkv.reshape(batch, nodes, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        scores = (query * self.head_dim**-0.5) @ key.transpose(-1, -2)
        weights = masked_attention_weights(scores, available[:, None, None, :], self.epsilon)
        attended = (weights @ value).transpose(1, 2).reshape(batch, nodes, features)
        return self.out_proj(attended)
