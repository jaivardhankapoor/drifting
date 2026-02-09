"""All hyperparameters in one place. Override from CLI via tyro."""

from dataclasses import dataclass, field


@dataclass
class Config:
    # --- architecture (shared by drifting + flow) ---
    image_size: int = 32
    image_channels: int = 3
    patch_size: int = 4
    dim: int = 384
    depth: int = 12
    heads: int = 6
    num_classes: int = 10
    mlp_ratio: float = 4.0

    # --- drifting model ---
    n_pos: int = 32  # positive samples per class
    n_neg: int = 32  # negative samples per class (= generated batch per class)
    n_classes_per_batch: int = 10  # classes sampled per training step
    taus: list[float] = field(default_factory=lambda: [0.02, 0.05, 0.2])
    queue_size: int = 128  # per-class sample queue size

    # --- MAE feature encoder ---
    mae_base_width: int = 64
    mae_epochs: int = 200
    mae_lr: float = 4e-3
    mae_batch_size: int = 256
    mae_mask_ratio: float = 0.5
    mae_mask_patch: int = 2  # mask in 2x2 patches
    mae_ckpt: str = "checkpoints/mae/best.pt"

    # --- training (shared defaults) ---
    lr: float = 1e-4
    weight_decay: float = 0.05
    epochs: int = 800
    ema_decay: float = 0.9995
    warmup_epochs: int = 20
    grad_clip: float = 1.0

    # --- flow matching ---
    flow_batch_size: int = 256

    # --- sampling / eval ---
    nfe: int = 50  # number of function evaluations for flow sampling
    n_samples: int = 50000  # for FID
    sample_batch_size: int = 256

    # --- paths ---
    data_dir: str = "data"
    ckpt_dir: str = "checkpoints"
    sample_dir: str = "samples"
    log_dir: str = "runs"

    # --- misc ---
    seed: int = 42
    num_workers: int = 4
    log_every: int = 50  # steps
    sample_every: int = 10  # epochs
    save_every: int = 50  # epochs
    device: str = "cuda"


if __name__ == "__main__":
    import tyro

    cfg = tyro.cli(Config)
    for k, v in vars(cfg).items():
        print(f"  {k}: {v}")
