"""PyTorch datasets for Dream Cart NPZ shards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class _ShardDataset:
    def __init__(self, root: str | Path, split: str):
        self.root = Path(root)
        self.split = split
        self.paths = sorted((self.root / split).glob("shard_*.npz"))
        if not self.paths:
            raise FileNotFoundError(f"No dataset shards found in {self.root / split}")
        import numpy as np

        self.lengths = []
        for path in self.paths:
            with np.load(path, allow_pickle=False) as shard:
                self.lengths.append(int(len(shard["actions"])))
        self.offsets = []
        total = 0
        for length in self.lengths:
            self.offsets.append(total)
            total += length
        self.total = total
        self._cache_path: Path | None = None
        self._cache: Any = None

    def __len__(self) -> int:
        return self.total

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += self.total
        if index < 0 or index >= self.total:
            raise IndexError(index)
        import bisect

        shard_id = bisect.bisect_right(self.offsets, index) - 1
        return shard_id, index - self.offsets[shard_id]

    def _load(self, shard_id: int):
        import numpy as np

        path = self.paths[shard_id]
        if self._cache_path != path:
            # NpzFile lazily decompresses arrays. Materialize one shard once so
            # __getitem__ does not decompress the same shard for every frame.
            with np.load(path, allow_pickle=False) as archive:
                self._cache = {name: archive[name] for name in archive.files}
            self._cache_path = path
        return self._cache


class DreamCartTransitionDataset(_ShardDataset):
    """Returns (current_frame, action, next_frame, reward, done)."""

    def __getitem__(self, index: int):
        import torch

        shard_id, local = self._locate(index)
        shard = self._load(shard_id)
        frame = shard["frames"][shard["obs_index"][local]]
        next_frame = shard["frames"][shard["next_obs_index"][local]]
        action = int(shard["actions"][local])
        reward = float(shard["rewards"][local])
        done = bool(shard["terminated"][local] or shard["truncated"][local])
        return (
            torch.from_numpy(frame).permute(2, 0, 1).float().div(255.0),
            torch.tensor(action, dtype=torch.long),
            torch.from_numpy(next_frame).permute(2, 0, 1).float().div(255.0),
            torch.tensor(reward, dtype=torch.float32),
            torch.tensor(done, dtype=torch.bool),
        )


class DreamCartFrameDataset(_ShardDataset):
    """Returns unique frames from a split for autoencoder training."""

    def __init__(self, root: str | Path, split: str):
        super().__init__(root, split)
        self.frame_lengths = []
        self.frame_offsets = []
        total = 0
        import numpy as np

        for path in self.paths:
            with np.load(path, allow_pickle=False) as shard:
                length = int(len(shard["frames"]))
            self.frame_offsets.append(total)
            self.frame_lengths.append(length)
            total += length
        self.total_frames = total

    def __len__(self) -> int:
        return self.total_frames

    def __getitem__(self, index: int):
        import torch
        import bisect

        if index < 0:
            index += self.total_frames
        shard_id = bisect.bisect_right(self.frame_offsets, index) - 1
        local = index - self.frame_offsets[shard_id]
        shard = self._load(shard_id)
        return torch.from_numpy(shard["frames"][local]).permute(2, 0, 1).float().div(255.0)


def load_metadata(root: str | Path) -> dict[str, Any]:
    return json.loads((Path(root) / "metadata.json").read_text())
