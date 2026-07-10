from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    seed: int = 1
    test_users: tuple = (0,)
    user_count: int = 4
    node_num: int = 5
    node_dim: int = 9
    seq_len: int = 60
    num_classes: int = 17
    batch_size: int = 128
    num_workers: int = 0
    pretrain_epochs: int = 100
    finetune_epochs: int = 500
    pretrain_lr: float = 0.005
    finetune_lr: float = 0.001
    min_lr: float = 0.000001
    weight_decay: float = 0.0
    embed_dim: int = 64
    depth: int = 5
    num_heads: int = 1
    mlp_ratio: float = 1.0
    decoder_embed_dim: int = 16
    decoder_depth: int = 2
    decoder_num_heads: int = 4
    mask_ratio: float = 0.5
    temporal_span_ratio: float = 0.35
    spatial_reconstruction_weight: float = 0.5
    consistency_weight: float = 0.1
    mild_loss_weight: float = 0.5
    severe_loss_weight: float = 1.0
    pretrain_eval_interval: int = 5
    pretrain_patience: int = 8
    finetune_patience: int = 30
    grad_clip: float = 1.0
    use_amp: bool = False
    allow_tf32: bool = False
    cudnn_benchmark: bool = False

