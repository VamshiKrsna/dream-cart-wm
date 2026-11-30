"""Train a convolutional VAE on Dream Cart frames."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from dataset.data import DreamCartFrameDataset
    from models.decoder import ConvDecoder
    from models.encoder import ConvVAEEncoder
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dataset.data import DreamCartFrameDataset
    from models.decoder import ConvDecoder
    from models.encoder import ConvVAEEncoder


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/scratch/kalidas_7/wm_data/dream_cart"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/vae"))
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument(
        "--free-bits",
        type=float,
        default=0.25,
        help="minimum KL nats per latent dimension before KL is penalized",
    )
    parser.add_argument(
        "--kl-warmup-epochs",
        type=int,
        default=2,
        help="linearly warm the KL weight over this many epochs",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str):
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def vae_loss(reconstruction, target, mu, logvar, beta, free_bits):
    reconstruction_mse = F.mse_loss(reconstruction, target)
    kl_per_dim = -0.5 * (1.0 + logvar - mu.square() - logvar.exp())
    raw_kl = kl_per_dim.sum(dim=1).mean()
    # Free bits make small KL values cost-free. This prevents the optimizer
    # from immediately shutting off the posterior and ignoring the latent.
    free_kl = torch.clamp(kl_per_dim, min=free_bits).sum(dim=1).mean()
    return reconstruction_mse + beta * free_kl, reconstruction_mse, raw_kl, free_kl


def run_epoch(encoder, decoder, loader, optimizer, device, beta, free_bits, training):
    encoder.train(training)
    decoder.train(training)
    totals = {"loss": 0.0, "recon_mse": 0.0, "kl": 0.0, "free_kl": 0.0, "count": 0}
    for frames in loader:
        frames = frames.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            z, mu, logvar = encoder(frames, sample=training)
            reconstruction = decoder(z)
            loss, recon_mse, kl, free_kl = vae_loss(
                reconstruction, frames, mu, logvar, beta, free_bits
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + list(decoder.parameters()), 1.0
                )
                optimizer.step()
        size = frames.shape[0]
        totals["loss"] += loss.item() * size
        totals["recon_mse"] += recon_mse.item() * size
        totals["kl"] += kl.item() * size
        totals["free_kl"] += free_kl.item() * size
        totals["count"] += size
    count = max(totals.pop("count"), 1)
    return {key: value / count for key, value in totals.items()}


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    train_set = DreamCartFrameDataset(args.data_root, "train")
    val_set = DreamCartFrameDataset(args.data_root, "val")
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=False, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    encoder = ConvVAEEncoder(args.latent_dim).to(device)
    decoder = ConvDecoder(args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_val_recon = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        kl_scale = min(1.0, epoch / max(args.kl_warmup_epochs, 1))
        effective_beta = args.beta * kl_scale
        train_metrics = run_epoch(
            encoder, decoder, train_loader, optimizer, device, effective_beta, args.free_bits, True
        )
        val_metrics = run_epoch(
            encoder, decoder, val_loader, optimizer, device, effective_beta, args.free_bits, False
        )
        train_metrics["beta"] = effective_beta
        val_metrics["beta"] = effective_beta
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.6f} "
            f"train_recon={train_metrics['recon_mse']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} val_recon={val_metrics['recon_mse']:.6f} "
            f"val_kl={val_metrics['kl']:.4f} val_free_kl={val_metrics['free_kl']:.4f} "
            f"beta={effective_beta:.3f}"
        )
        if val_metrics["recon_mse"] < best_val_recon:
            best_val_recon = val_metrics["recon_mse"]
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "decoder": decoder.state_dict(),
                    "latent_dim": args.latent_dim,
                    "epoch": epoch,
                    "beta": args.beta,
                    "free_bits": args.free_bits,
                    "kl_warmup_epochs": args.kl_warmup_epochs,
                    "val_loss": val_metrics["loss"],
                    "val_recon_mse": val_metrics["recon_mse"],
                    "val_kl": val_metrics["kl"],
                },
                args.checkpoint_dir / "best.pt",
            )
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "decoder": decoder.state_dict(),
            "latent_dim": args.latent_dim,
            "epoch": args.epochs,
            "beta": args.beta,
            "free_bits": args.free_bits,
            "kl_warmup_epochs": args.kl_warmup_epochs,
            "val_loss": val_metrics["loss"],
            "val_recon_mse": val_metrics["recon_mse"],
            "val_kl": val_metrics["kl"],
        },
        args.checkpoint_dir / "last.pt",
    )
    (args.checkpoint_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.checkpoint_dir / "run_config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    print(f"best_val_recon_mse={best_val_recon:.6f} checkpoint={args.checkpoint_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
