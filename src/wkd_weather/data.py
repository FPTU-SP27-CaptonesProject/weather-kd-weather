"""WeatherNet dataset built from data-v4 manifests (hard multi-hot [benign, rain, fog, snow]; -1 = unknown)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from wkd_data.reader import DataRelease

from .model import IMAGENET_MEAN, IMAGENET_STD


def targets_and_mask(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    k = len(rows[0]["weather_multihot"]) if rows else 4
    mh = np.asarray([r["weather_multihot"] for r in rows], dtype=np.float32).reshape(-1, k)
    mask = (mh >= 0).astype(np.float32)
    return np.clip(mh, 0, 1), mask


class WeatherDataset(Dataset):
    def __init__(self, release: DataRelease, rows: list[dict], image_hw: tuple[int, int], train: bool, seed: int = 0):
        self.release = release
        self.rows = rows
        self.h, self.w = int(image_hw[0]), int(image_hw[1])
        self.train = train
        self.seed = seed
        self.targets, self.masks = targets_and_mask(rows)
        self.mean = np.asarray(IMAGENET_MEAN, np.float32)
        self.std = np.asarray(IMAGENET_STD, np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def _augment(self, im: Image.Image, rng: np.random.Generator) -> Image.Image:
        # geometry only + very mild photometric jitter: strong contrast/brightness changes look like fog/rain
        w, h = im.size
        s = rng.uniform(0.8, 1.0)
        cw, ch = int(w * s), int(h * s)
        x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
        im = im.crop((x0, y0, x0 + cw, y0 + ch))
        if rng.uniform() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        arr = np.asarray(im).astype(np.float32) * rng.uniform(0.92, 1.08)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    def __getitem__(self, i: int):
        row = self.rows[i]
        im = self.release.load_pil(row)
        if self.train:
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng((self.seed, i, torch.initial_seed() % 2**31, info.id if info else 0))
            im = self._augment(im, rng)
        im = im.resize((self.w, self.h), Image.BILINEAR)
        x = (np.asarray(im, np.float32) / 255.0 - self.mean) / self.std
        return (torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(self.targets[i]),
                torch.from_numpy(self.masks[i]), i)
