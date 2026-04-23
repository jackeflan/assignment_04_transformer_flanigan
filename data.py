from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from minicamels import MiniCamels
from torch.utils.data import DataLoader, Dataset


FORCING_VARS = ["prcp", "tmax", "tmin", "srad", "vp"]
TARGET_VAR = "qobs"

SPLITS = {
    "train": ("1980-10-01", "2000-09-30"),
    "val": ("2000-10-01", "2005-09-30"),
    "test": ("2005-10-01", "2010-09-30"),
}


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        mean = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return (x * self.std + self.mean).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "Standardizer":
        return cls(np.array(data["mean"], dtype=np.float32), np.array(data["std"], dtype=np.float32))


class StreamflowWindowDataset(Dataset):
    def __init__(self, samples: list[dict[str, object]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        sample = self.samples[idx]
        return {
            "x": torch.tensor(sample["x"], dtype=torch.float32),
            "y": torch.tensor(sample["y"], dtype=torch.float32),
            "date": sample["date"],
            "basin_id": sample["basin_id"],
        }


def collate_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "x": torch.stack([item["x"] for item in batch]),
        "y": torch.stack([item["y"] for item in batch]),
        "date": [item["date"] for item in batch],
        "basin_id": [item["basin_id"] for item in batch],
    }


def load_metadata(max_basins: int | None = None) -> tuple[MiniCamels, list[str], pd.DataFrame, pd.DataFrame]:
    ds = MiniCamels()
    basins = ds.basins()
    basin_ids = basins["basin_id"].astype(str).tolist()
    if max_basins is not None:
        basin_ids = basin_ids[:max_basins]
    attrs = ds.attributes().loc[basin_ids]
    return ds, basin_ids, basins, attrs


def choose_static_columns(attrs: pd.DataFrame, n_static: int) -> list[str]:
    numeric = attrs.select_dtypes(include=[np.number])
    good = numeric.columns[numeric.notna().mean() > 0.95].tolist()
    return good[:n_static]


def _basin_frame(ds: MiniCamels, basin_id: str) -> pd.DataFrame:
    xr_ds = ds.load_basin(basin_id)
    try:
        frame = xr_ds[FORCING_VARS + [TARGET_VAR]].to_dataframe().reset_index()
    finally:
        xr_ds.close()
    frame["basin_id"] = basin_id
    return frame.sort_values("time")


def load_basin_frames(basin_ids: list[str], ds: MiniCamels | None = None) -> dict[str, pd.DataFrame]:
    ds = ds or MiniCamels()
    return {basin_id: _basin_frame(ds, basin_id) for basin_id in basin_ids}


def fit_scalers(
    frames: dict[str, pd.DataFrame],
    attrs: pd.DataFrame,
    static_cols: list[str],
) -> tuple[Standardizer, Standardizer, Standardizer]:
    dyn_train = []
    y_train = []
    for frame in frames.values():
        start, end = SPLITS["train"]
        part = frame[(frame["time"] >= start) & (frame["time"] <= end)]
        dyn_train.append(part[FORCING_VARS].to_numpy(dtype=np.float32))
        y_train.append(part[[TARGET_VAR]].to_numpy(dtype=np.float32))

    dynamic_scaler = Standardizer.fit(np.vstack(dyn_train))
    target_scaler = Standardizer.fit(np.vstack(y_train))
    static_scaler = Standardizer.fit(attrs[static_cols].to_numpy(dtype=np.float32))
    return dynamic_scaler, static_scaler, target_scaler


def make_samples(
    frames: dict[str, pd.DataFrame],
    attrs: pd.DataFrame,
    static_cols: list[str],
    split: str,
    seq_len: int,
    dynamic_scaler: Standardizer,
    static_scaler: Standardizer,
    target_scaler: Standardizer,
    stride: int = 1,
) -> list[dict[str, object]]:
    start, end = SPLITS[split]
    samples: list[dict[str, object]] = []

    for basin_id, frame in frames.items():
        part = frame[(frame["time"] >= start) & (frame["time"] <= end)].copy()
        part = part.dropna(subset=FORCING_VARS + [TARGET_VAR])
        if len(part) <= seq_len:
            continue

        dynamic = dynamic_scaler.transform(part[FORCING_VARS].to_numpy(dtype=np.float32))
        target = target_scaler.transform(part[[TARGET_VAR]].to_numpy(dtype=np.float32)).reshape(-1)
        static = attrs.loc[basin_id, static_cols].to_numpy(dtype=np.float32).reshape(1, -1)
        static = static_scaler.transform(static).reshape(-1)
        static_seq = np.repeat(static.reshape(1, -1), seq_len, axis=0)
        dates = pd.to_datetime(part["time"]).dt.strftime("%Y-%m-%d").tolist()

        for i in range(0, len(part) - seq_len, stride):
            x_dyn = dynamic[i : i + seq_len]
            if not np.isfinite(x_dyn).all() or not np.isfinite(target[i + seq_len]):
                continue
            x = np.concatenate([x_dyn, static_seq], axis=1)
            samples.append(
                {
                    "x": x.astype(np.float32),
                    "y": np.float32(target[i + seq_len]),
                    "date": dates[i + seq_len],
                    "basin_id": basin_id,
                }
            )
    return samples


def build_dataloaders(
    seq_len: int = 30,
    batch_size: int = 128,
    max_basins: int | None = 10,
    n_static: int = 8,
    stride: int = 1,
    num_workers: int = 0,
) -> tuple[dict[str, DataLoader], dict[str, object]]:
    ds, basin_ids, basins, attrs = load_metadata(max_basins=max_basins)
    static_cols = choose_static_columns(attrs, n_static)
    frames = load_basin_frames(basin_ids, ds)
    dynamic_scaler, static_scaler, target_scaler = fit_scalers(frames, attrs, static_cols)

    loaders = {}
    counts = {}
    for split in SPLITS:
        samples = make_samples(
            frames,
            attrs,
            static_cols,
            split,
            seq_len,
            dynamic_scaler,
            static_scaler,
            target_scaler,
            stride=stride,
        )
        counts[split] = len(samples)
        loaders[split] = DataLoader(
            StreamflowWindowDataset(samples),
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate_batch,
        )

    meta = {
        "basin_ids": basin_ids,
        "num_basins_total": int(len(basins)),
        "dynamic_cols": FORCING_VARS,
        "static_cols": static_cols,
        "target_col": TARGET_VAR,
        "seq_len": seq_len,
        "num_features": len(FORCING_VARS) + len(static_cols),
        "sample_counts": counts,
        "dynamic_scaler": dynamic_scaler.to_dict(),
        "static_scaler": static_scaler.to_dict(),
        "target_scaler": target_scaler.to_dict(),
        "splits": SPLITS,
    }
    return loaders, meta


def summarize_dataset(max_basins: int | None = 5) -> dict[str, object]:
    ds, basin_ids, basins, attrs = load_metadata(max_basins=max_basins)
    first = ds.load_basin(basin_ids[0])
    try:
        time_values = pd.to_datetime(first["time"].values)
    finally:
        first.close()
    static_cols = choose_static_columns(attrs, 8)
    return {
        "total_basins": int(len(basins)),
        "basins_loaded_for_examples": basin_ids,
        "time_start": str(time_values.min().date()),
        "time_end": str(time_values.max().date()),
        "dynamic_inputs": FORCING_VARS,
        "target": TARGET_VAR,
        "static_attributes_used_by_default": static_cols,
        "split_strategy": SPLITS,
    }


def checkpoint_scalers(meta: dict[str, object]) -> tuple[Standardizer, Standardizer, Standardizer]:
    return (
        Standardizer.from_dict(meta["dynamic_scaler"]),
        Standardizer.from_dict(meta["static_scaler"]),
        Standardizer.from_dict(meta["target_scaler"]),
    )


def rebuild_loader_from_checkpoint(
    checkpoint: dict[str, object],
    split: str,
    batch_size: int = 256,
    stride: int = 1,
) -> DataLoader:
    meta = checkpoint["meta"]
    ds = MiniCamels()
    frames = load_basin_frames(meta["basin_ids"], ds)
    attrs = ds.attributes().loc[meta["basin_ids"]]
    dynamic_scaler, static_scaler, target_scaler = checkpoint_scalers(meta)
    samples = make_samples(
        frames,
        attrs,
        meta["static_cols"],
        split,
        int(meta["seq_len"]),
        dynamic_scaler,
        static_scaler,
        target_scaler,
        stride=stride,
    )
    return DataLoader(StreamflowWindowDataset(samples), batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
