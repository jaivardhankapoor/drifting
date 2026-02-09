"""ResNet-MAE: encoder for drifting loss features, decoder for MAE pretraining.

Encoder: ResNet-34 style (basic blocks, GroupNorm, 4 stages) producing multi-scale features.
Decoder: U-Net style deconv with skip connections for masked autoencoder pretraining.
Only the encoder is used at drifting training time.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(min(32, out_ch), out_ch),
            )

    def forward(self, x):
        h = F.relu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.relu(h + self.shortcut(x))


class ResNetEncoder(nn.Module):
    """ResNet-34 style encoder. Input: (B, C_in, 32, 32) -> 4 feature maps at decreasing resolutions."""

    def __init__(self, in_channels=3, base_width=64):
        super().__init__()
        w = base_width
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, w, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, w), w),
            nn.ReLU(),
        )
        # 4 stages: [3, 4, 6, 3] blocks, like ResNet-34
        self.stage1 = self._make_stage(w, w, 3, stride=1)  # 32x32
        self.stage2 = self._make_stage(w, 2 * w, 4, stride=2)  # 16x16
        self.stage3 = self._make_stage(2 * w, 4 * w, 6, stride=2)  # 8x8
        self.stage4 = self._make_stage(4 * w, 8 * w, 3, stride=2)  # 4x4
        self.widths = [w, 2 * w, 4 * w, 8 * w]

    def _make_stage(self, in_ch, out_ch, n_blocks, stride):
        layers = [BasicBlock(in_ch, out_ch, stride)]
        for _ in range(n_blocks - 1):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        """Returns list of 4 feature maps, one per stage."""
        x = self.stem(x)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return [f1, f2, f3, f4]


class MAEDecoder(nn.Module):
    """U-Net style decoder with skip connections for reconstruction."""

    def __init__(self, out_channels=3, base_width=64):
        super().__init__()
        w = base_width

        # start from 4x4 (stage4 output)
        self.up4 = self._up_block(8 * w, 4 * w, skip_ch=4 * w)  # 4->8
        self.up3 = self._up_block(4 * w, 2 * w, skip_ch=2 * w)  # 8->16
        self.up2 = self._up_block(2 * w, w, skip_ch=w)  # 16->32
        self.head = nn.Conv2d(w, out_channels, 1)

    def _up_block(self, in_ch, out_ch, skip_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.ReLU(),
        )

    def forward(self, features):
        """features: [f1, f2, f3, f4] from encoder."""
        f1, f2, f3, f4 = features
        x = F.interpolate(f4, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up4(torch.cat([x, f3], dim=1))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up3(torch.cat([x, f2], dim=1))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up2(torch.cat([x, f1], dim=1))
        return self.head(x)


class ResNetMAE(nn.Module):
    """Masked autoencoder: encoder + decoder. Masking is done by zeroing 2x2 patches."""

    def __init__(self, in_channels=3, base_width=64, mask_ratio=0.5, mask_patch=2):
        super().__init__()
        self.encoder = ResNetEncoder(in_channels, base_width)
        self.decoder = MAEDecoder(in_channels, base_width)
        self.mask_ratio = mask_ratio
        self.mask_patch = mask_patch

    def make_mask(self, x):
        """Returns binary mask (B, 1, H, W) where 1 = masked (zeroed)."""
        B, _, H, W = x.shape
        p = self.mask_patch
        mh, mw = H // p, W // p
        mask = (torch.rand(B, 1, mh, mw, device=x.device) < self.mask_ratio).float()
        mask = mask.repeat_interleave(p, dim=2).repeat_interleave(p, dim=3)
        return mask

    def forward(self, x):
        """Returns (reconstruction, mask). Loss should be on masked regions."""
        mask = self.make_mask(x)
        x_masked = x * (1 - mask)
        features = self.encoder(x_masked)
        recon = self.decoder(features)
        return recon, mask

    def encode(self, x):
        """Just run encoder (no masking). For feature extraction at drifting time."""
        return self.encoder(x)


def extract_features(encoder, x):
    """Extract multi-scale features for drifting loss.

    For each stage output, produces:
      - per-location features (H_i * W_i vectors of dim C_i)
      - global mean (1 vector of dim C_i)
      - global std (1 vector of dim C_i)

    Returns list of (features_tensor, C_i) where features_tensor is (B, n_vectors, C_i).
    """
    feat_maps = encoder(x)
    results = []
    for fm in feat_maps:
        B, C, H, W = fm.shape
        # per-location: (B, H*W, C)
        per_loc = fm.reshape(B, C, H * W).permute(0, 2, 1)
        # global mean: (B, 1, C)
        g_mean = fm.mean(dim=[2, 3], keepdim=False).unsqueeze(1)
        # global std: (B, 1, C)
        g_std = fm.std(dim=[2, 3], keepdim=False).unsqueeze(1)
        # concat all feature vectors for this scale
        feats = torch.cat([per_loc, g_mean, g_std], dim=1)  # (B, H*W+2, C)
        results.append(feats)
    return results


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mae = ResNetMAE(base_width=64).to(device)

    n_enc = sum(p.numel() for p in mae.encoder.parameters())
    n_dec = sum(p.numel() for p in mae.decoder.parameters())
    print(f"encoder params: {n_enc:,} ({n_enc / 1e6:.1f}M)")
    print(f"decoder params: {n_dec:,} ({n_dec / 1e6:.1f}M)")
    print(f"total MAE:      {(n_enc + n_dec):,} ({(n_enc + n_dec) / 1e6:.1f}M)")

    # test MAE forward
    x = torch.randn(4, 3, 32, 32, device=device)
    recon, mask = mae(x)
    print(f"\nMAE forward: input {x.shape} -> recon {recon.shape}, mask {mask.shape}")
    print(f"mask ratio: {mask.mean():.2f} (target: {mae.mask_ratio})")

    # test encoder feature shapes
    features = mae.encoder(x)
    for i, f in enumerate(features):
        print(f"stage {i + 1}: {f.shape}  (C={f.shape[1]}, H={f.shape[2]})")

    # test multi-scale feature extraction
    multi = extract_features(mae.encoder, x)
    for i, feats in enumerate(multi):
        print(
            f"extracted stage {i + 1}: {feats.shape}  ({feats.shape[1]} vectors of dim {feats.shape[2]})"
        )
