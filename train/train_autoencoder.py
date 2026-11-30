"""Train the Dream Cart convolutional autoencoder.

Run from the dream_cart directory:
    python -m train.train_autoencoder \
        --data-root /scratch/kalidas_7/wm_data/dream_cart \
        --checkpoint-dir checkpoints/autoencoder
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
except ImportError as exc:
    raise SystemExit("Missing dependency. Install with: pip install torch") from exc

try:
    from dataset.data import DreamCartFrameDataset
    from models.decoder import ConvDecoder
    from models.encoder import ConvEncoder
except ModuleNotFoundError:
    # Also support execution as: python train/train_autoencoder.py
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dataset.data import DreamCartFrameDataset
    from models.decoder import ConvDecoder
    from models.encoder import ConvEncoder


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/scratch/kalidas_7/wm_data/dream_cart"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/autoencoder"))
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str):
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is unavailable")
    return torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else requested if requested != "auto" else "cpu")


def run_epoch(encoder, decoder, loader, optimizer, device, training: bool):
    encoder.train(training)
    decoder.train(training)
    total_loss = 0.0
    count = 0
    for frames in loader:
        frames = frames.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            reconstruction = decoder(encoder(frames))
            loss = F.mse_loss(reconstruction, frames)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + list(decoder.parameters()), 1.0
                )
                optimizer.step()
        batch_size = frames.shape[0]
        total_loss += loss.item() * batch_size
        count += batch_size
    return total_loss / max(count, 1)


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_set = DreamCartFrameDataset(args.data_root, "train")
    val_set = DreamCartFrameDataset(args.data_root, "val")
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    # Shards are compressed NPZ files. Sequential access lets each worker keep
    # one shard open instead of repeatedly decompressing random shards.
    train_loader = DataLoader(train_set, shuffle=False, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    encoder = ConvEncoder(args.latent_dim).to(device)
    decoder = ConvDecoder(args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_val = float("inf")
    stale_epochs = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(encoder, decoder, train_loader, optimizer, device, True)
        val_loss = run_epoch(encoder, decoder, val_loader, optimizer, device, False)
        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        print(f"epoch={epoch:03d} train_mse={train_loss:.6f} val_mse={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            stale_epochs = 0
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "decoder": decoder.state_dict(),
                    "latent_dim": args.latent_dim,
                    "epoch": epoch,
                    "val_mse": val_loss,
                },
                args.checkpoint_dir / "best.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early stopping after {epoch} epochs")
                break

    (args.checkpoint_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.checkpoint_dir / "run_config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    print(f"best_val_mse={best_val:.6f} checkpoint={args.checkpoint_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
