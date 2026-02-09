"""Train flow matching baseline on CIFAR-10."""

import os
import time
import copy
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from config import Config
from data import get_loader
from model import DiT, ema_update
from flow_matching import flow_matching_loss, euler_sample


def train_flow(cfg: Config):
    device = cfg.device
    ckpt_dir = os.path.join(cfg.ckpt_dir, "flow")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(os.path.join(cfg.log_dir, "flow"))

    loader, _ = get_loader(
        cfg.data_dir,
        train=True,
        batch_size=cfg.flow_batch_size,
        num_workers=cfg.num_workers,
    )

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
    model_ema = copy.deepcopy(model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"DiT params: {n_params:,} ({n_params / 1e6:.1f}M)")

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    total_steps = cfg.epochs * len(loader)
    warmup_steps = cfg.warmup_epochs * len(loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + __import__("math").cos(__import__("math").pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    print(
        f"batch_size={cfg.flow_batch_size}, steps/epoch={len(loader)}, total={total_steps}"
    )

    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            loss = flow_matching_loss(model, imgs, labels)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            scheduler.step()
            ema_update(model_ema, model, cfg.ema_decay)

            epoch_loss += loss.item()
            if step % cfg.log_every == 0:
                writer.add_scalar("flow/loss", loss.item(), step)
                writer.add_scalar("flow/lr", scheduler.get_last_lr()[0], step)
            step += 1

        avg_loss = epoch_loss / len(loader)
        dt = time.time() - t0
        print(f"epoch {epoch + 1}/{cfg.epochs}  loss={avg_loss:.4f}  time={dt:.1f}s")

        # save samples at different NFE
        if (epoch + 1) % cfg.sample_every == 0:
            model_ema.eval()
            with torch.no_grad():
                labels = torch.arange(10, device=device).repeat(64 // 10 + 1)[:64]
                for nfe in [1, 10, 50]:
                    samples = euler_sample(model_ema, labels, n_steps=nfe)
                    grid = make_grid(samples * 0.5 + 0.5, nrow=8, padding=1).clamp(0, 1)
                    writer.add_image(f"flow/samples_nfe{nfe}", grid, epoch)

        # save checkpoint
        if (epoch + 1) % cfg.save_every == 0:
            path = os.path.join(ckpt_dir, f"epoch_{epoch + 1}.pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": model_ema.state_dict(),
                    "opt": opt.state_dict(),
                    "epoch": epoch + 1,
                    "step": step,
                },
                path,
            )
            latest = os.path.join(ckpt_dir, "latest.pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": model_ema.state_dict(),
                    "opt": opt.state_dict(),
                    "epoch": epoch + 1,
                    "step": step,
                },
                latest,
            )

    writer.close()
    print("done")


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    torch.manual_seed(cfg.seed)
    train_flow(cfg)
