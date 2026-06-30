"""
train.py — Pix2Pix training for SAR-to-EO translation.

Usage:
    python train.py --config configs/config.yaml

Logs per-epoch train/val loss (generator total, L1, GAN, perceptual,
discriminator) to outputs/loss_log.csv and outputs/loss_curve.png, and
saves checkpoints to outputs/checkpoints/.
"""

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parent))

from data.dataset import SAR2EODataset, list_scene_dirs, scene_split
from models.pix2pix import UNetGenerator, PatchGANDiscriminator, weights_init
from models.losses import VGGPerceptualLoss, gan_loss

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_dataloaders(cfg):
    root = cfg["data"]["root"]
    scenes = list_scene_dirs(Path(root))
    train_scenes, val_scenes, test_scenes = scene_split(
        scenes,
        val_frac=cfg["data"]["val_frac"],
        test_frac=cfg["data"]["test_frac"],
        seed=cfg["data"]["split_seed"],
    )
    print(f"Scene split -> train: {len(train_scenes)}, val: {len(val_scenes)}, test: {len(test_scenes)}")

    train_ds = SAR2EODataset(root, train_scenes, cfg["data"]["image_size"],
                              augment=cfg["augmentation"]["horizontal_flip"] or cfg["augmentation"]["vertical_flip"])
    val_ds = SAR2EODataset(root, val_scenes, cfg["data"]["image_size"], augment=False)
    test_ds = SAR2EODataset(root, test_scenes, cfg["data"]["image_size"], augment=False)

    # Persist split for reproducibility / reuse by eval.py
    os.makedirs(cfg["train"]["log_dir"], exist_ok=True)
    with open(os.path.join(cfg["train"]["log_dir"], "scene_split.yaml"), "w") as f:
        yaml.safe_dump({"train": train_scenes, "val": val_scenes, "test": test_scenes}, f)

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                               num_workers=cfg["data"]["num_workers"], drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                             num_workers=cfg["data"]["num_workers"])
    return train_loader, val_loader, test_ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    log_dir = Path(cfg["train"]["log_dir"])
    ckpt_dir = log_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = build_dataloaders(cfg)

    G = UNetGenerator(in_channels=cfg["model"]["in_channels"],
                       out_channels=cfg["model"]["out_channels"],
                       base_filters=cfg["model"]["generator_base_filters"]).to(device)
    G.apply(weights_init)

    use_adv = cfg["loss"]["use_adversarial"]
    if use_adv:
        D = PatchGANDiscriminator(in_channels=cfg["model"]["in_channels"] + cfg["model"]["out_channels"],
                                   base_filters=cfg["model"]["discriminator_base_filters"]).to(device)
        D.apply(weights_init)
        opt_D = torch.optim.Adam(D.parameters(), lr=cfg["train"]["lr"],
                                  betas=(cfg["train"]["beta1"], cfg["train"]["beta2"]))

    opt_G = torch.optim.Adam(G.parameters(), lr=cfg["train"]["lr"],
                              betas=(cfg["train"]["beta1"], cfg["train"]["beta2"]))

    l1_loss = nn.L1Loss()
    perceptual_loss = VGGPerceptualLoss().to(device) if cfg["loss"]["use_perceptual"] else None

    scaler_G = torch.cuda.amp.GradScaler(enabled=cfg["train"]["amp"])
    scaler_D = torch.cuda.amp.GradScaler(enabled=cfg["train"]["amp"]) if use_adv else None

    history = []
    csv_path = log_dir / "loss_log.csv"
    fieldnames = ["epoch", "train_loss_G", "train_loss_D", "train_l1", "train_gan", "train_perceptual",
                  "val_loss_G", "val_l1", "epoch_time_sec"]
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.time()
        G.train()
        if use_adv:
            D.train()
        running = {"loss_G": 0.0, "loss_D": 0.0, "l1": 0.0, "gan": 0.0, "perceptual": 0.0}

        for batch in train_loader:
            sar = batch["sar"].to(device, non_blocking=True)
            eo = batch["eo"].to(device, non_blocking=True)

            # --- Discriminator step ---
            if use_adv:
                with torch.cuda.amp.autocast(enabled=cfg["train"]["amp"]):
                    fake_eo = G(sar)
                    pred_real = D(sar, eo)
                    pred_fake = D(sar, fake_eo.detach())
                    loss_D = 0.5 * (gan_loss(pred_real, True) + gan_loss(pred_fake, False))
                opt_D.zero_grad(set_to_none=True)
                scaler_D.scale(loss_D).backward()
                scaler_D.step(opt_D)
                scaler_D.update()
            else:
                with torch.cuda.amp.autocast(enabled=cfg["train"]["amp"]):
                    fake_eo = G(sar)
                loss_D = torch.tensor(0.0)

            # --- Generator step ---
            with torch.cuda.amp.autocast(enabled=cfg["train"]["amp"]):
                l1 = l1_loss(fake_eo, eo)
                loss_G = cfg["loss"]["lambda_l1"] * l1
                gan_term = torch.tensor(0.0, device=device)
                if use_adv:
                    pred_fake_for_g = D(sar, fake_eo)
                    gan_term = gan_loss(pred_fake_for_g, True)
                    loss_G = loss_G + cfg["loss"]["lambda_gan"] * gan_term
                perc_term = torch.tensor(0.0, device=device)
                if perceptual_loss is not None:
                    perc_term = perceptual_loss(fake_eo, eo)
                    loss_G = loss_G + cfg["loss"]["lambda_perceptual"] * perc_term

            opt_G.zero_grad(set_to_none=True)
            scaler_G.scale(loss_G).backward()
            scaler_G.step(opt_G)
            scaler_G.update()

            running["loss_G"] += loss_G.item()
            running["loss_D"] += float(loss_D.item()) if use_adv else 0.0
            running["l1"] += l1.item()
            running["gan"] += float(gan_term.item())
            running["perceptual"] += float(perc_term.item())

        n_batches = len(train_loader)
        for k in running:
            running[k] /= max(1, n_batches)

        # --- Validation ---
        G.eval()
        val_loss_G, val_l1 = 0.0, 0.0
        with torch.no_grad():
            for batch in val_loader:
                sar = batch["sar"].to(device)
                eo = batch["eo"].to(device)
                fake_eo = G(sar)
                l1 = l1_loss(fake_eo, eo)
                vloss = cfg["loss"]["lambda_l1"] * l1
                val_l1 += l1.item()
                val_loss_G += vloss.item()
        val_loss_G /= max(1, len(val_loader))
        val_l1 /= max(1, len(val_loader))

        epoch_time = time.time() - t0
        row = {
            "epoch": epoch,
            "train_loss_G": running["loss_G"], "train_loss_D": running["loss_D"],
            "train_l1": running["l1"], "train_gan": running["gan"], "train_perceptual": running["perceptual"],
            "val_loss_G": val_loss_G, "val_l1": val_l1, "epoch_time_sec": epoch_time,
        }
        history.append(row)
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        print(f"[Epoch {epoch}/{cfg['train']['epochs']}] "
              f"train_G={running['loss_G']:.4f} train_D={running['loss_D']:.4f} "
              f"val_G={val_loss_G:.4f} val_L1={val_l1:.4f} ({epoch_time:.1f}s)")

        if epoch % cfg["train"]["checkpoint_every"] == 0 or epoch == cfg["train"]["epochs"]:
            torch.save({"G": G.state_dict(),
                        "config": cfg,
                        "epoch": epoch},
                       ckpt_dir / f"generator_epoch{epoch}.pt")
            torch.save({"G": G.state_dict(), "config": cfg, "epoch": epoch},
                       ckpt_dir / "generator_latest.pt")

        plot_loss_curve(history, log_dir / "loss_curve.png", use_adv)

    print("Training complete. Final checkpoint:", ckpt_dir / "generator_latest.pt")


def plot_loss_curve(history, out_path, use_adv):
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [h["train_loss_G"] for h in history], label="Train G loss")
    ax.plot(epochs, [h["val_loss_G"] for h in history], label="Val G loss")
    if use_adv:
        ax.plot(epochs, [h["train_loss_D"] for h in history], label="Train D loss", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training / Validation Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
