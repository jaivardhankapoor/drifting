"""Pre-train the ResNet-MAE feature encoder on CIFAR-10."""

import os
import time
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from config import Config
from data import get_loader
from feature_encoder import ResNetMAE


def train_mae(cfg: Config):
    os.makedirs(os.path.dirname(cfg.mae_ckpt), exist_ok=True)
    device = cfg.device
    writer = SummaryWriter(os.path.join(cfg.log_dir, "mae"))

    loader, _ = get_loader(
        cfg.data_dir,
        train=True,
        batch_size=cfg.mae_batch_size,
        num_workers=cfg.num_workers,
    )

    mae = ResNetMAE(
        base_width=cfg.mae_base_width,
        mask_ratio=cfg.mae_mask_ratio,
        mask_patch=cfg.mae_mask_patch,
    ).to(device)

    opt = torch.optim.AdamW(
        mae.parameters(), lr=cfg.mae_lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.mae_epochs)

    # EMA
    mae_ema = ResNetMAE(base_width=cfg.mae_base_width).to(device)
    mae_ema.load_state_dict(mae.state_dict())

    n_params = sum(p.numel() for p in mae.parameters())
    print(f"MAE params: {n_params:,} ({n_params / 1e6:.1f}M)")
    print(f"training for {cfg.mae_epochs} epochs, {len(loader)} steps/epoch")

    step = 0
    best_loss = float("inf")
    for epoch in range(cfg.mae_epochs):
        mae.train()
        epoch_loss = 0.0
        t0 = time.time()

        for imgs, _ in loader:
            imgs = imgs.to(device)
            recon, mask = mae(imgs)

            # L2 loss on masked regions only
            loss = ((recon - imgs) ** 2 * mask).sum() / mask.sum() / imgs.shape[1]

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mae.parameters(), cfg.grad_clip)
            opt.step()

            # EMA
            with torch.no_grad():
                for p_ema, p in zip(mae_ema.parameters(), mae.parameters()):
                    p_ema.lerp_(p, 1 - cfg.ema_decay)

            epoch_loss += loss.item()
            if step % cfg.log_every == 0:
                writer.add_scalar("mae/loss", loss.item(), step)
                writer.add_scalar("mae/lr", scheduler.get_last_lr()[0], step)
            step += 1

        scheduler.step()
        avg_loss = epoch_loss / len(loader)
        dt = time.time() - t0
        print(
            f"epoch {epoch + 1}/{cfg.mae_epochs}  loss={avg_loss:.4f}  time={dt:.1f}s"
        )

        # save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "encoder": mae_ema.encoder.state_dict(),
                    "decoder": mae_ema.decoder.state_dict(),
                    "epoch": epoch,
                },
                cfg.mae_ckpt,
            )

        # visualize reconstructions
        if (epoch + 1) % cfg.sample_every == 0:
            mae_ema.eval()
            with torch.no_grad():
                sample_imgs = imgs[:8]
                recon_ema, mask_ema = mae_ema(sample_imgs)
                masked_input = sample_imgs * (1 - mask_ema[:8])
                vis = torch.cat([sample_imgs, masked_input, recon_ema], dim=0)
                grid = make_grid(vis * 0.5 + 0.5, nrow=8, padding=1)
                writer.add_image("mae/recon", grid, epoch)

    # save final
    final_path = cfg.mae_ckpt.replace("best", "final")
    torch.save(
        {
            "encoder": mae_ema.encoder.state_dict(),
            "decoder": mae_ema.decoder.state_dict(),
            "epoch": cfg.mae_epochs,
        },
        final_path,
    )
    print(f"saved best to {cfg.mae_ckpt}, final to {final_path}")
    writer.close()


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    torch.manual_seed(cfg.seed)
    train_mae(cfg)
