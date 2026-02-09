"""Train the drifting model on CIFAR-10."""

import os
import time
import copy
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from config import Config
from data import CIFAR10WithIndex
from model import DiT, ema_update
from feature_encoder import ResNetEncoder, extract_features
from drifting import drifting_loss


def train_drifting(cfg: Config):
    device = cfg.device
    ckpt_dir = os.path.join(cfg.ckpt_dir, "drifting")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(os.path.join(cfg.log_dir, "drifting"))

    # data
    ds = CIFAR10WithIndex(root=cfg.data_dir, train=True)

    # model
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

    # feature encoder (frozen)
    encoder = ResNetEncoder(
        in_channels=cfg.image_channels, base_width=cfg.mae_base_width
    ).to(device)
    ckpt = torch.load(cfg.mae_ckpt, map_location=device, weights_only=True)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    print(f"loaded feature encoder from {cfg.mae_ckpt} (epoch {ckpt['epoch']})")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"DiT params: {n_params:,} ({n_params / 1e6:.1f}M)")

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    # warmup + cosine
    def lr_lambda(step):
        warmup_steps = cfg.warmup_epochs * steps_per_epoch
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + __import__("math").cos(__import__("math").pi * progress))

    Nc = cfg.n_classes_per_batch
    N_neg = cfg.n_neg
    batch_size = Nc * N_neg  # effective batch size
    steps_per_epoch = len(ds) // batch_size
    total_steps = cfg.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    print(f"Nc={Nc}, N_pos={cfg.n_pos}, N_neg={N_neg}, batch={batch_size}")
    print(f"steps/epoch={steps_per_epoch}, total_steps={total_steps}")

    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for _ in range(steps_per_epoch):
            # sample Nc class labels
            classes = torch.randperm(cfg.num_classes, device=device)[:Nc]

            all_x_feats = []
            all_pos_feats = []
            all_neg_feats = []

            for c in classes:
                c_int = c.item()

                # generate N_neg samples for this class
                noise = torch.randn(
                    N_neg,
                    cfg.image_channels,
                    cfg.image_size,
                    cfg.image_size,
                    device=device,
                )
                labels = torch.full((N_neg,), c_int, dtype=torch.long, device=device)
                x = model(noise, labels)  # (N_neg, 3, 32, 32)

                # positive samples from data
                y_pos = ds.sample_from_class(c_int, cfg.n_pos).to(device)

                # extract features (no grad through encoder)
                with torch.no_grad():
                    pos_feats = extract_features(encoder, y_pos)
                # grad flows through x -> encoder -> loss
                x_feats = extract_features(encoder, x)
                with torch.no_grad():
                    neg_feats = extract_features(encoder, x.detach())

                all_x_feats.append(x_feats)
                all_pos_feats.append(pos_feats)
                all_neg_feats.append(neg_feats)

            # compute loss across all classes, all scales
            loss = 0.0
            for x_f, p_f, n_f in zip(all_x_feats, all_pos_feats, all_neg_feats):
                loss = loss + drifting_loss(x_f, p_f, n_f, cfg.taus)
            loss = loss / Nc

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            scheduler.step()
            ema_update(model_ema, model, cfg.ema_decay)

            epoch_loss += loss.item()
            if step % cfg.log_every == 0:
                writer.add_scalar("drifting/loss", loss.item(), step)
                writer.add_scalar("drifting/lr", scheduler.get_last_lr()[0], step)
            step += 1

        avg_loss = epoch_loss / steps_per_epoch
        dt = time.time() - t0
        print(f"epoch {epoch + 1}/{cfg.epochs}  loss={avg_loss:.4f}  time={dt:.1f}s")

        # save samples
        if (epoch + 1) % cfg.sample_every == 0:
            model_ema.eval()
            with torch.no_grad():
                noise = torch.randn(
                    64,
                    cfg.image_channels,
                    cfg.image_size,
                    cfg.image_size,
                    device=device,
                )
                labels = torch.arange(10, device=device).repeat(64 // 10 + 1)[:64]
                samples = model_ema(noise, labels)
                grid = make_grid(samples * 0.5 + 0.5, nrow=8, padding=1)
                grid = grid.clamp(0, 1)
                writer.add_image("drifting/samples", grid, epoch)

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
            # also save as latest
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
    train_drifting(cfg)
