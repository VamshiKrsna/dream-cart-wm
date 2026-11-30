"""Create a five-example test reconstruction contact sheet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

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
    parser.add_argument("--data-root", type=Path, default=Path("/scratch/kalidas_7/wm_data/dream_cart"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/autoencoder/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("visualizations/autoencoder_test"))
    parser.add_argument("--count", type=int, default=5)
    return parser.parse_args()


def tensor_to_image(tensor):
    array = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).mul(255).byte().numpy()
    return Image.fromarray(array, mode="RGB")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    encoder = ConvVAEEncoder(checkpoint["latent_dim"])
    decoder = ConvDecoder(checkpoint["latent_dim"])
    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])
    encoder.eval()
    decoder.eval()

    dataset = DreamCartFrameDataset(args.data_root, "test")
    indices = np.linspace(0, len(dataset) - 1, args.count, dtype=int)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    tile_size = 256
    label_height = 30
    sheet = Image.new("RGB", (tile_size * 2, (label_height + tile_size) * args.count), "white")
    draw = ImageDraw.Draw(sheet)

    with torch.no_grad():
        for row, index in enumerate(indices):
            original = dataset[int(index)]
            z, _, _ = encoder(original.unsqueeze(0), sample=False)
            reconstruction = decoder(z)[0]
            mse = torch.mean((original - reconstruction) ** 2).item()
            y = row * (label_height + tile_size)
            original_image = tensor_to_image(original).resize((tile_size, tile_size), Image.Resampling.NEAREST)
            reconstruction_image = tensor_to_image(reconstruction).resize((tile_size, tile_size), Image.Resampling.NEAREST)
            sheet.paste(original_image, (0, y + label_height))
            sheet.paste(reconstruction_image, (tile_size, y + label_height))
            draw.text((2, y + 4), f"original | test index {index}", fill="black", font=font)
            draw.text((tile_size + 2, y + 4), f"reconstruction | MSE {mse:.5f}", fill="black", font=font)
            original_image.save(args.output_dir / f"test_{row:02d}_original.png")
            reconstruction_image.save(args.output_dir / f"test_{row:02d}_reconstruction.png")

    output_path = args.output_dir / "test_reconstructions_5.png"
    sheet.save(output_path)
    print(f"saved={output_path}")
    print(f"test_indices={indices.tolist()}")


if __name__ == "__main__":
    main()
