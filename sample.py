"""Generate sample grids from either drifting or flow matching model.

Usage:
    python sample.py --model drifting --ckpt checkpoints/drifting/latest.pt
    python sample.py --model flow --ckpt checkpoints/flow/latest.pt --nfe 50
"""

import os
from dataclasses import dataclass

import torch
from torchvision.utils import make_grid, save_image
import tyro

from config import Config
from model import DiT
from flow_matching import euler_sample


@dataclass
class SampleConfig(Config):
    model: str = "drifting"  # "drifting" or "flow"
    ckpt: str = ""  # path to checkpoint
    use_ema: bool = True
    n_grid: int = 64  # images in visualization grid
    out_dir: str = ""  # override output dir (default: auto from model/nfe)


def load_model(cfg: SampleConfig, device):
    """Load DiT from checkpoint."""
    model = DiT(
        image_size=cfg.image_size,
        patch_size=cfg.patch_size,
        in_channels=cfg.image_channels,
        dim=cfg.dim,
        depth=cfg.depth,
        heads=cfg.heads,
        num_classes=cfg.num_classes,
        mlp_ratio=cfg.mlp_ratio,
    ).to(device)

    ckpt = torch.load(cfg.ckpt, map_location=device, weights_only=True)
    key = "ema" if cfg.use_ema else "model"
    model.load_state_dict(ckpt[key])
    model.eval()
    epoch = ckpt.get("epoch", "?")
    print(f"loaded {key} from {cfg.ckpt} (epoch {epoch})")
    return model


@torch.no_grad()
def generate_drifting(model, n, batch_size, num_classes, device):
    """1-step generation for drifting model."""
    all_imgs = []
    remaining = n
    while remaining > 0:
        bs = min(batch_size, remaining)
        noise = torch.randn(bs, 3, 32, 32, device=device)
        labels = torch.randint(0, num_classes, (bs,), device=device)
        imgs = model(noise, labels)
        all_imgs.append(imgs.cpu())
        remaining -= bs
    return torch.cat(all_imgs, dim=0)


@torch.no_grad()
def generate_flow(model, n, batch_size, nfe, num_classes, device):
    """Multi-step Euler ODE sampling for flow matching."""
    all_imgs = []
    remaining = n
    while remaining > 0:
        bs = min(batch_size, remaining)
        labels = torch.randint(0, num_classes, (bs,), device=device)
        imgs = euler_sample(model, labels, n_steps=nfe)
        all_imgs.append(imgs.cpu())
        remaining -= bs
    return torch.cat(all_imgs, dim=0)


def main(cfg: SampleConfig):
    assert cfg.ckpt, "must specify --ckpt"
    assert cfg.model in ("drifting", "flow"), f"unknown model: {cfg.model}"
    device = cfg.device
    torch.manual_seed(cfg.seed)

    model = load_model(cfg, device)

    # determine output dir
    if cfg.out_dir:
        out_dir = cfg.out_dir
    elif cfg.model == "drifting":
        out_dir = os.path.join(cfg.sample_dir, "drifting")
    else:
        out_dir = os.path.join(cfg.sample_dir, f"flow_nfe{cfg.nfe}")
    os.makedirs(out_dir, exist_ok=True)

    # generate all samples for FID
    print(f"generating {cfg.n_samples} samples...")
    if cfg.model == "drifting":
        imgs = generate_drifting(
            model, cfg.n_samples, cfg.sample_batch_size, cfg.num_classes, device
        )
    else:
        imgs = generate_flow(
            model,
            cfg.n_samples,
            cfg.sample_batch_size,
            cfg.nfe,
            cfg.num_classes,
            device,
        )

    # denormalize: [-1, 1] -> [0, 1]
    imgs = (imgs * 0.5 + 0.5).clamp(0, 1)

    # save individual PNGs for FID evaluation
    print(f"saving {cfg.n_samples} images to {out_dir}/")
    for i in range(imgs.shape[0]):
        save_image(imgs[i], os.path.join(out_dir, f"{i:06d}.png"))

    # save visualization grid
    grid_imgs = imgs[: cfg.n_grid]
    grid = make_grid(grid_imgs, nrow=8, padding=1)
    grid_path = os.path.join(out_dir, "grid.png")
    save_image(grid, grid_path)
    print(f"grid saved to {grid_path}")

    print(f"done. {imgs.shape[0]} images in {out_dir}/")
    print(f"pixel range: [{imgs.min():.3f}, {imgs.max():.3f}]")


if __name__ == "__main__":
    cfg = tyro.cli(SampleConfig)
    main(cfg)
