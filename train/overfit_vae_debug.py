"""Sanity test: overfit a VAE reconstruction model on 32 frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Subset

try:
    from dataset.data import DreamCartFrameDataset
    from models.decoder import ConvDecoder
    from models.encoder import ConvVAEEncoder
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dataset.data import DreamCartFrameDataset
    from models.decoder import ConvDecoder
    from models.encoder import ConvVAEEncoder


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/scratch/kalidas_7/wm_data/dream_cart_cropped"))
    parser.add_argument("--output-dir", type=Path, default=Path("debug/vae_overfit_32"))
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def to_image(tensor, size=128):
    array = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).mul(255).byte().numpy()
    return Image.fromarray(array, mode="RGB").resize((size, size), Image.Resampling.NEAREST)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset = DreamCartFrameDataset(args.data_root, "train")
    indices = np.linspace(0, len(dataset) - 1, args.count, dtype=int).tolist()
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=args.count, shuffle=True, num_workers=0)

    encoder = ConvVAEEncoder(args.latent_dim)
    decoder = ConvDecoder(args.latent_dim)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=args.learning_rate
    )

    history = []
    for epoch in range(1, args.epochs + 1):
        for frames in loader:
            # Deterministic mean path and beta=0 intentionally isolate the
            # reconstruction implementation from KL/posterior-collapse effects.
            z, _, _ = encoder(frames, sample=False)
            reconstruction = decoder(z)
            loss = F.mse_loss(reconstruction, frames)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        history.append({"epoch": epoch, "mse": float(loss.item())})
        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:03d} mse={loss.item():.8f}")

    with torch.no_grad():
        frames = torch.stack([subset[i] for i in range(len(subset))])
        reconstructions = decoder(encoder(frames, sample=False)[0])
        final_mse = F.mse_loss(reconstructions, frames).item()

    checkpoint = {
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "latent_dim": args.latent_dim,
        "indices": indices,
        "final_mse": final_mse,
    }
    torch.save(checkpoint, args.output_dir / "overfit_32.pt")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    tile = 128
    label = 18
    columns = 4
    rows = args.count // columns
    sheet = Image.new("RGB", (columns * tile * 2, rows * (tile + label)), "white")
    draw = ImageDraw.Draw(sheet)
    for i in range(args.count):
        row, col = divmod(i, columns)
        x = col * tile * 2
        y = row * (tile + label)
        original = to_image(frames[i])
        reconstruction = to_image(reconstructions[i])
        sheet.paste(original, (x, y + label))
        sheet.paste(reconstruction, (x + tile, y + label))
        draw.text((x + 2, y + 2), f"orig {i}", fill="black", font=font)
        draw.text((x + tile + 2, y + 2), f"recon {i}", fill="black", font=font)
    sheet.save(args.output_dir / "overfit_32_reconstructions.png")
    print(f"final_mse={final_mse:.10f}")
    print(f"saved={args.output_dir / 'overfit_32_reconstructions.png'}")


if __name__ == "__main__":
    main()
