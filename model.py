import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba
from timm.models.vision_transformer import Block


class DeviceSetSpatialEncoder(nn.Module):
    def __init__(self, node_dim, node_num, embed_dim, num_heads=4):
        super().__init__()
        self.node_dim = node_dim
        self.node_num = node_num
        self.embed_dim = embed_dim
        self.device_conv = nn.Conv1d(node_dim, embed_dim, kernel_size=5, stride=1, padding=2)
        self.device_bn = nn.BatchNorm1d(embed_dim)
        self.device_embed = nn.Parameter(torch.zeros(1, 1, node_num, embed_dim))
        self.availability_embed = nn.Embedding(2, embed_dim)
        attn_heads = max(1, min(num_heads, embed_dim))
        while embed_dim % attn_heads != 0 and attn_heads > 1:
            attn_heads -= 1
        self.device_attn = nn.MultiheadAttention(embed_dim, attn_heads, batch_first=True)
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.gate = nn.Linear(embed_dim, 1)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.act = nn.GELU()
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.xavier_uniform_(self.device_conv.weight)
        if self.device_conv.bias is not None:
            nn.init.constant_(self.device_conv.bias, 0)
        nn.init.normal_(self.device_embed, std=0.02)
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0)

    def forward(self, imgs):
        batch_size, seq_len, node_num, node_dim = imgs.shape
        missing = imgs.abs().sum(dim=(1, 3)) == 0
        valid = ~missing
        x = imgs.permute(0, 2, 3, 1).reshape(batch_size * node_num, node_dim, seq_len)
        x = self.act(self.device_bn(self.device_conv(x)))
        x = x.reshape(batch_size, node_num, self.embed_dim, seq_len).permute(0, 3, 1, 2)
        availability_ids = valid.long().unsqueeze(1).expand(batch_size, seq_len, node_num)
        x = x + self.device_embed + self.availability_embed(availability_ids)
        x_set = x.reshape(batch_size * seq_len, node_num, self.embed_dim)
        key_padding = missing.unsqueeze(1).expand(batch_size, seq_len, node_num).reshape(batch_size * seq_len, node_num)
        all_missing = key_padding.all(dim=1, keepdim=True)
        key_padding = torch.where(all_missing, torch.zeros_like(key_padding), key_padding)
        attn_out, _ = self.device_attn(x_set, x_set, x_set, key_padding_mask=key_padding)
        x_set = self.attn_norm(x_set + attn_out)
        x_set = x_set + self.ffn(x_set)
        x = x_set.reshape(batch_size, seq_len, node_num, self.embed_dim)
        gate_logits = self.gate(x).squeeze(-1)
        valid_time = valid.unsqueeze(1).expand(batch_size, seq_len, node_num)
        all_missing = valid_time.sum(dim=-1, keepdim=True) == 0
        valid_time = torch.where(all_missing, torch.ones_like(valid_time), valid_time)
        gate_logits = gate_logits.masked_fill(~valid_time, -1e4)
        weights = torch.softmax(gate_logits, dim=-1)
        return self.out_norm((x * weights.unsqueeze(-1)).sum(dim=2))


class MultiScaleBiMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm = norm_layer(d_model)
        self.local = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.GELU(),
        )
        self.mamba_fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.proj = nn.Linear(2 * d_model, d_model)
        self.local_scale = nn.Parameter(torch.tensor(0.5))
        self.gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())

    def forward(self, x):
        residual = x
        z = self.norm(x)
        local = self.local(z.transpose(1, 2)).transpose(1, 2)
        y_fwd = self.mamba_fwd(z)
        y_bwd = torch.flip(self.mamba_bwd(torch.flip(z, dims=[1])), dims=[1])
        y = self.proj(torch.cat([y_fwd, y_bwd], dim=-1)) + self.local_scale * local
        return residual + y * self.gate(y)


class PretrainModel(nn.Module):
    def __init__(
        self,
        embed_dim,
        depth,
        num_heads,
        decoder_embed_dim,
        decoder_depth,
        decoder_num_heads,
        mlp_ratio,
        node_dim,
        window_size,
        node_num,
        mask_ratio,
        spatial_mask_max,
        temporal_span_ratio,
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.window_size = window_size
        self.node_num = node_num
        self.node_dim = node_dim
        self.spatial_mask_max = spatial_mask_max
        self.temporal_span_ratio = temporal_span_ratio
        self.current_epoch = 1
        self.total_epoch = 1
        self.spatial_encoder = DeviceSetSpatialEncoder(node_dim, node_num, embed_dim, num_heads=num_heads)
        self.encoder_mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList(
            [MultiScaleBiMambaBlock(embed_dim, d_state=16, d_conv=4, expand=2) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, window_size, decoder_embed_dim), requires_grad=False)
        self.decoder_blocks = nn.ModuleList(
            [
                Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=nn.LayerNorm)
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, node_dim * node_num, bias=True)
        self.initialize_weights()

    def initialize_weights(self):
        position = get_sincos_position_embedding(self.decoder_pos_embed.shape[-1], self.window_size)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(position).float().unsqueeze(0))
        nn.init.normal_(self.encoder_mask_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def set_pretrain_progress(self, epoch, total_epoch):
        self.current_epoch = max(1, epoch)
        self.total_epoch = max(1, total_epoch)

    def current_spatial_mask_max(self):
        final_max = min(max(1, self.spatial_mask_max), self.node_num - 1)
        progress = self.current_epoch / self.total_epoch
        if progress < 0.34:
            return 1
        if progress < 0.67:
            return min(2, final_max)
        return final_max

    def spatial_masking(self, imgs):
        batch_size = imgs.shape[0]
        max_mask = self.current_spatial_mask_max()
        imgs_masked = imgs.clone()
        mask = torch.zeros_like(imgs_masked, dtype=torch.bool)
        levels = torch.arange(1, max_mask + 1, device=imgs.device)
        repeats = int(np.ceil(batch_size / len(levels)))
        mask_counts = levels.repeat(repeats)[:batch_size]
        mask_counts = mask_counts[torch.randperm(batch_size, device=imgs.device)]
        for index in range(batch_size):
            num_mask = int(mask_counts[index].item())
            drop_ids = torch.randperm(self.node_num, device=imgs.device)[:num_mask]
            imgs_masked[index, :, drop_ids, :] = 0.0
            mask[index, :, drop_ids, :] = True
        return imgs_masked, mask

    def temporal_masking(self, x):
        batch_size, seq_len, dim = x.shape
        mask_length = max(1, int(seq_len * self.mask_ratio))
        mask_length = min(mask_length, seq_len)
        span_length = int(mask_length * self.temporal_span_ratio)
        span_length = min(max(1, span_length), mask_length)
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=x.device)
        for index in range(batch_size):
            start = torch.randint(0, seq_len - span_length + 1, (1,), device=x.device).item()
            mask[index, start : start + span_length] = True
            remaining = mask_length - mask[index].sum().item()
            if remaining > 0:
                candidates = torch.nonzero(~mask[index], as_tuple=False).flatten()
                sampled = candidates[torch.randperm(candidates.numel(), device=x.device)[:remaining]]
                mask[index, sampled] = True
        mask_token = self.encoder_mask_token.expand(batch_size, seq_len, dim)
        return torch.where(mask.unsqueeze(-1), mask_token, x), mask.float()

    def forward_encoder(self, x):
        x, mask = self.temporal_masking(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x), mask

    def forward_decoder(self, x):
        x = self.decoder_embed(x) + self.decoder_pos_embed
        for block in self.decoder_blocks:
            x = block(x)
        return self.decoder_pred(self.decoder_norm(x))

    def forward(self, imgs):
        batch_size = imgs.shape[0]
        target = imgs.reshape(batch_size, imgs.shape[1], self.node_num, self.node_dim)
        masked_imgs, spatial_mask = self.spatial_masking(target)
        spatial_clean = self.spatial_encoder(target)
        spatial_masked = self.spatial_encoder(masked_imgs)
        consistency_loss = F.mse_loss(
            F.normalize(spatial_masked.mean(dim=1), dim=-1),
            F.normalize(spatial_clean.detach().mean(dim=1), dim=-1),
        )
        latent, temporal_mask = self.forward_encoder(spatial_masked)
        pred_all = self.forward_decoder(latent)
        target_flat = target.reshape(batch_size, target.shape[1], -1)
        indices = temporal_mask.nonzero()
        pred_temporal = pred_all[indices[:, 0], indices[:, 1], :].reshape(batch_size, -1, pred_all.shape[-1])
        target_temporal = target_flat[indices[:, 0], indices[:, 1], :].reshape(
            batch_size, -1, target_flat.shape[-1]
        )
        pred_raw = pred_all.reshape(batch_size, target.shape[1], self.node_num, self.node_dim)
        difference = (pred_raw - target).pow(2)
        masked_device = spatial_mask.any(dim=1).any(dim=2)
        device_loss = difference.mean(dim=(1, 3))
        spatial_reconstruction_loss = (device_loss * masked_device.float()).sum(dim=1)
        spatial_reconstruction_loss = spatial_reconstruction_loss / masked_device.float().sum(dim=1).clamp_min(1.0)
        spatial_reconstruction_loss = spatial_reconstruction_loss.mean()
        return {
            "target_temporal": target_temporal,
            "pred_temporal": pred_temporal,
            "spatial_reconstruction_loss": spatial_reconstruction_loss,
            "consistency_loss": consistency_loss,
        }


class ClassificationModel(nn.Module):
    def __init__(self, embed_dim, depth, num_heads, node_dim, window_size, node_num, num_classes):
        super().__init__()
        self.window_size = window_size
        self.node_num = node_num
        self.node_dim = node_dim
        self.spatial_encoder = DeviceSetSpatialEncoder(node_dim, node_num, embed_dim, num_heads=num_heads)
        self.blocks = nn.ModuleList(
            [MultiScaleBiMambaBlock(embed_dim, d_state=16, d_conv=4, expand=2) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim * 3, num_classes)
        self.apply(PretrainModel._init_weights)

    def forward(self, imgs):
        batch_size = imgs.shape[0]
        imgs = imgs.reshape(batch_size, imgs.shape[1], self.node_num, self.node_dim)
        x = self.spatial_encoder(imgs)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        pooled = torch.cat(
            [x.mean(dim=1), x.amax(dim=1), x.std(dim=1, unbiased=False)],
            dim=-1,
        )
        return self.head(pooled)


def get_sincos_position_embedding(embed_dim, window_size):
    if embed_dim % 2 != 0:
        raise ValueError("The decoder embedding dimension must be even.")
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    position = np.arange(window_size, dtype=np.float32)
    output = np.einsum("m,d->md", position, omega)
    return np.concatenate([np.sin(output), np.cos(output)], axis=1)


def build_pretrain_model(config):
    return PretrainModel(
        embed_dim=config.embed_dim,
        depth=config.depth,
        num_heads=config.num_heads,
        decoder_embed_dim=config.decoder_embed_dim,
        decoder_depth=config.decoder_depth,
        decoder_num_heads=config.decoder_num_heads,
        mlp_ratio=config.mlp_ratio,
        node_dim=config.node_dim,
        window_size=config.seq_len,
        node_num=config.node_num,
        mask_ratio=config.mask_ratio,
        spatial_mask_max=config.node_num - 1,
        temporal_span_ratio=config.temporal_span_ratio,
    )


def build_classification_model(config):
    return ClassificationModel(
        embed_dim=config.embed_dim,
        depth=config.depth,
        num_heads=config.num_heads,
        node_dim=config.node_dim,
        window_size=config.seq_len,
        node_num=config.node_num,
        num_classes=config.num_classes,
    )

