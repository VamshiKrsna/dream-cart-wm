"""Collect rendered CartPole transitions and split them by episode.

Example:
    python dataset/collect.py --output-root /scratch/kalidas_7/wm_data \
        --target-transitions 100000 --seed 7

Each split is written as compressed shards. A shard stores each frame once and
stores integer observation/next-observation indices for the transitions.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Episode:
    frames: Any
    actions: Any
    rewards: Any
    terminated: Any
    truncated: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("/scratch/kalidas_7/wm_data"))
    parser.add_argument("--dataset-name", default="dream_cart")
    parser.add_argument("--target-transitions", type=int, default=100_000)
    parser.add_argument("--minimum-episodes", type=int, default=500)
    parser.add_argument("--episodes-per-shard", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument(
        "--crop-box",
        type=int,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=(80, 50, 520, 350),
        help="native render crop before resizing; default keeps the CartPole playfield",
    )
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def require_dependencies():
    try:
        import gymnasium as gym
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Install with: pip install gymnasium[classic-control] numpy"
        ) from exc
    return gym, np


def resize_frame(frame, image_size: int, np, crop_box):
    # Gymnasium's CartPole renderer is RGB. Use Pillow when available; the
    # nearest-neighbor fallback keeps collection usable in minimal installs.
    x0, y0, x1, y1 = crop_box
    height, width = frame.shape[:2]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"crop box {crop_box} is outside frame shape {frame.shape}")
    frame = frame[y0:y1, x0:x1]
    try:
        from PIL import Image

        return np.asarray(Image.fromarray(frame).resize((image_size, image_size), Image.Resampling.BILINEAR), dtype=np.uint8)
    except ImportError:
        height, width = frame.shape[:2]
        rows = np.linspace(0, height - 1, image_size).astype(np.int64)
        cols = np.linspace(0, width - 1, image_size).astype(np.int64)
        return frame[rows][:, cols]


def write_shard(split_dir: Path, shard_id: int, episodes: list[Episode], np) -> int:
    frames = []
    obs_indices = []
    next_indices = []
    actions = []
    rewards = []
    terminated = []
    truncated = []
    episode_ids = []
    frame_offset = 0
    transition_count = 0

    for local_episode_id, episode in enumerate(episodes):
        frames.append(episode.frames)
        steps = len(episode.actions)
        obs_indices.append(np.arange(steps, dtype=np.int32) + frame_offset)
        next_indices.append(np.arange(1, steps + 1, dtype=np.int32) + frame_offset)
        actions.append(episode.actions)
        rewards.append(episode.rewards)
        terminated.append(episode.terminated)
        truncated.append(episode.truncated)
        episode_ids.append(np.full(steps, local_episode_id, dtype=np.int32))
        frame_offset += len(episode.frames)
        transition_count += steps

    split_dir.mkdir(parents=True, exist_ok=True)
    output_path = split_dir / f"shard_{shard_id:05d}.npz"
    np.savez_compressed(
        output_path,
        frames=np.concatenate(frames, axis=0),
        obs_index=np.concatenate(obs_indices),
        next_obs_index=np.concatenate(next_indices),
        actions=np.concatenate(actions).astype(np.int64),
        rewards=np.concatenate(rewards).astype(np.float32),
        terminated=np.concatenate(terminated).astype(bool),
        truncated=np.concatenate(truncated).astype(bool),
        episode_id=np.concatenate(episode_ids),
    )
    return transition_count


def main() -> None:
    gym, np = require_dependencies()
    args = parse_args()
    if args.target_transitions <= 0 or args.minimum_episodes <= 0:
        raise SystemExit("target-transitions and minimum-episodes must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env.action_space.seed(args.seed)

    dataset_dir = args.output_root / args.dataset_name
    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty dataset directory: {dataset_dir}")
    for split in ("train", "val", "test"):
        (dataset_dir / split).mkdir(parents=True, exist_ok=True)

    buffers: dict[str, list[Episode]] = {"train": [], "val": [], "test": []}
    split_counts = {"train": 0, "val": 0, "test": 0}
    split_transitions = {"train": 0, "val": 0, "test": 0}
    shard_ids = {"train": 0, "val": 0, "test": 0}
    total_transitions = 0
    total_episodes = 0

    while total_transitions < args.target_transitions or total_episodes < args.minimum_episodes:
        episode_seed = args.seed + total_episodes
        observation, _ = env.reset(seed=episode_seed)
        frames = [resize_frame(env.render(), args.image_size, np, args.crop_box)]
        actions, rewards, terminateds, truncateds = [], [], [], []
        done = False
        while not done:
            action = int(env.action_space.sample())
            observation, reward, terminated, truncated, _ = env.step(action)
            frames.append(resize_frame(env.render(), args.image_size, np, args.crop_box))
            actions.append(action)
            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)
            done = terminated or truncated

        episode = Episode(
            frames=np.stack(frames).astype(np.uint8),
            actions=np.asarray(actions, dtype=np.int64),
            rewards=np.asarray(rewards, dtype=np.float32),
            terminated=np.asarray(terminateds, dtype=bool),
            truncated=np.asarray(truncateds, dtype=bool),
        )
        # Episode-level split prevents near-duplicate temporal transitions from
        # leaking between train, validation, and test.
        roll = random.random()
        split = "train" if roll < 0.80 else "val" if roll < 0.90 else "test"
        buffers[split].append(episode)
        split_counts[split] += 1
        split_transitions[split] += len(actions)
        total_transitions += len(actions)
        total_episodes += 1

        if len(buffers[split]) >= args.episodes_per_shard:
            write_shard(dataset_dir / split, shard_ids[split], buffers[split], np)
            shard_ids[split] += 1
            buffers[split] = []

        if total_episodes % 100 == 0:
            print(f"episodes={total_episodes} transitions={total_transitions}")

    env.close()
    for split, pending in buffers.items():
        if pending:
            write_shard(dataset_dir / split, shard_ids[split], pending, np)

    metadata = {
        "dataset_name": args.dataset_name,
        "environment": "CartPole-v1",
        "render_mode": "rgb_array",
        "image_shape": [args.image_size, args.image_size, 3],
        "native_crop_box_xyxy": list(args.crop_box),
        "target_transitions": args.target_transitions,
        "transitions": total_transitions,
        "episodes": total_episodes,
        "split_episodes": split_counts,
        "split_transitions": split_transitions,
        "seed": args.seed,
        "action_meaning": {"0": "left", "1": "right"},
        "storage": "compressed_npz_shards",
    }
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
