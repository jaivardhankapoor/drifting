"""Compute FID between generated images and CIFAR-10 test set.

Uses Inception v3 (torchvision pretrained) features at pool3 (2048-dim).
No external dependencies beyond torch/torchvision/scipy.

Usage:
    python eval_fid.py --gen-dir samples/drifting --split test
    python eval_fid.py --gen-dir samples/flow_nfe50 --split test
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from PIL import Image
from scipy import linalg
import tyro


@dataclass
class FIDConfig:
    gen_dir: str = ""  # directory of generated PNGs
    split: str = "test"  # "train" or "test" for reference
    data_dir: str = "data"
    batch_size: int = 128
    num_workers: int = 4
    device: str = "cuda"
    max_real: int = 0  # 0 = use all; set smaller for debugging
    max_gen: int = 0  # 0 = use all


class ImageFolderFlat(Dataset):
    """Load all .png images from a flat directory."""

    def __init__(self, root, transform, max_images=0):
        self.paths = sorted(Path(root).glob("*.png"))
        # exclude grid.png if present
        self.paths = [p for p in self.paths if p.name != "grid.png"]
        if max_images > 0:
            self.paths = self.paths[:max_images]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


def get_inception(device):
    """Load Inception v3 and return a feature extractor (pool3, 2048-dim)."""
    inception = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
    inception.fc = torch.nn.Identity()  # remove classifier head
    inception.eval()
    inception.to(device)
    # disable aux logits
    inception.AuxLogits = None
    inception.aux_logits = False
    return inception


@torch.no_grad()
def compute_features(loader, model, device):
    """Extract 2048-dim Inception features from all images in loader."""
    all_feats = []
    for batch in loader:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        # Inception expects 299x299, normalized to ImageNet stats
        batch = F.interpolate(
            batch, size=(299, 299), mode="bilinear", align_corners=False
        )
        batch = batch.to(device)
        feats = model(batch)  # (B, 2048)
        all_feats.append(feats.cpu())
    return torch.cat(all_feats, dim=0).numpy()


def compute_fid(mu1, sigma1, mu2, sigma2):
    """Frechet distance between two multivariate Gaussians."""
    diff = mu1 - mu2
    # product of covariances
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    # numerical stability: remove imaginary components from roundoff
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            print(
                f"warning: large imaginary component in sqrtm: {np.max(np.abs(covmean.imag)):.4f}"
            )
        covmean = covmean.real

    fid = diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
    return float(fid)


def compute_stats(features):
    """Compute mean and covariance of features."""
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


def main(cfg: FIDConfig):
    assert cfg.gen_dir, "must specify --gen-dir"
    assert os.path.isdir(cfg.gen_dir), f"not a directory: {cfg.gen_dir}"
    device = cfg.device

    # transforms: [0, 1] range, no augmentation
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
        ]
    )

    # generated images
    gen_ds = ImageFolderFlat(cfg.gen_dir, transform, max_images=cfg.max_gen)
    gen_loader = DataLoader(
        gen_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    print(f"generated: {len(gen_ds)} images from {cfg.gen_dir}")

    # real images
    is_train = cfg.split == "train"
    real_ds = datasets.CIFAR10(
        root=cfg.data_dir, train=is_train, download=True, transform=transform
    )
    if cfg.max_real > 0:
        real_ds = torch.utils.data.Subset(real_ds, range(cfg.max_real))
    real_loader = DataLoader(
        real_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    print(f"real ({cfg.split}): {len(real_ds)} images")

    # load inception
    print("loading Inception v3...")
    inception = get_inception(device)

    # compute features
    print("extracting generated features...")
    gen_feats = compute_features(gen_loader, inception, device)
    print(f"  shape: {gen_feats.shape}")

    print("extracting real features...")
    real_feats = compute_features(real_loader, inception, device)
    print(f"  shape: {real_feats.shape}")

    # compute FID
    mu_gen, sigma_gen = compute_stats(gen_feats)
    mu_real, sigma_real = compute_stats(real_feats)
    fid = compute_fid(mu_real, sigma_real, mu_gen, sigma_gen)

    print(f"\nFID ({cfg.gen_dir} vs CIFAR-10 {cfg.split}): {fid:.2f}")

    # save result
    result_path = os.path.join(cfg.gen_dir, "fid.txt")
    with open(result_path, "w") as f:
        f.write(f"FID: {fid:.2f}\n")
        f.write(f"gen: {cfg.gen_dir} ({len(gen_ds)} images)\n")
        f.write(f"ref: CIFAR-10 {cfg.split} ({len(real_ds)} images)\n")
    print(f"saved to {result_path}")


if __name__ == "__main__":
    cfg = tyro.cli(FIDConfig)
    main(cfg)
