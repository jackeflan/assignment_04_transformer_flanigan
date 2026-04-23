from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from minicamels import MiniCamels

from data import FORCING_VARS, TARGET_VAR, load_metadata


def _prep(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_training_history(history: pd.DataFrame, path: str | Path) -> None:
    path = _prep(path)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["val_nse"], color="tab:green")
    axes[1].set_title("Validation NSE")
    axes[1].set_xlabel("Epoch")

    axes[2].plot(history["epoch"], history["val_kge"], color="tab:purple")
    axes[2].set_title("Validation KGE")
    axes[2].set_xlabel("Epoch")

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_exploratory(output_dir: str | Path, max_basins: int = 5) -> list[Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds, basin_ids, _, attrs = load_metadata(max_basins=max_basins)
    paths = []

    fig, ax = plt.subplots(figsize=(10, 4))
    for basin_id in basin_ids[:4]:
        basin_ds = ds.load_basin(basin_id)
        try:
            q = basin_ds[TARGET_VAR].to_pandas()
            ax.plot(q.index, q.values, linewidth=0.8, label=basin_id)
        finally:
            basin_ds.close()
    ax.set_title("Observed streamflow across example basins")
    ax.set_ylabel("qobs")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "eda_streamflow_timeseries.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    basin_id = basin_ids[0]
    basin_ds = ds.load_basin(basin_id)
    try:
        frame = basin_ds[FORCING_VARS + [TARGET_VAR]].to_dataframe()
    finally:
        basin_ds.close()
    year = frame.loc["2000-01-01":"2000-12-31"]
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.bar(year.index, year["prcp"], color="tab:blue", alpha=0.35, label="precipitation")
    ax1.set_ylabel("prcp")
    ax2 = ax1.twinx()
    ax2.plot(year.index, year[TARGET_VAR], color="tab:red", linewidth=1.0, label="streamflow")
    ax2.set_ylabel("qobs")
    ax1.set_title(f"Precipitation and streamflow for basin {basin_id}")
    fig.tight_layout()
    path = out_dir / "eda_prcp_qobs_one_basin.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(7, 4))
    for basin_id in basin_ids:
        basin_ds = ds.load_basin(basin_id)
        try:
            q = basin_ds[TARGET_VAR].to_pandas()
            ax.hist(q.dropna(), bins=40, alpha=0.35, label=basin_id)
        finally:
            basin_ds.close()
    ax.set_title("Distribution of observed streamflow")
    ax.set_xlabel("qobs")
    ax.set_ylabel("count")
    fig.tight_layout()
    path = out_dir / "eda_qobs_histogram.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    numeric = attrs.select_dtypes("number")
    if numeric.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(numeric.iloc[:, 0], numeric.iloc[:, 1], s=45)
        ax.set_xlabel(numeric.columns[0])
        ax.set_ylabel(numeric.columns[1])
        ax.set_title("Static attributes for selected basins")
        fig.tight_layout()
        path = out_dir / "eda_static_attribute_scatter.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)

    return paths


def plot_predictions(preds: pd.DataFrame, by_basin: pd.DataFrame, output_dir: str | Path, split: str = "test") -> list[Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    if not by_basin.empty:
        best = by_basin.iloc[0]["basin_id"]
        worst = by_basin.iloc[-1]["basin_id"]
    else:
        best = worst = preds.iloc[0]["basin_id"]

    for label, basin_id in [("best", best), ("worst", worst)]:
        subset = preds[preds["basin_id"] == basin_id].copy()
        subset["date"] = pd.to_datetime(subset["date"])
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(subset["date"], subset["observed"], label="observed", linewidth=1.0)
        ax.plot(subset["date"], subset["predicted"], label="predicted", linewidth=1.0)
        ax.set_title(f"{split.title()} hydrograph: {label} basin {basin_id}")
        ax.set_ylabel("streamflow")
        ax.legend()
        fig.tight_layout()
        path = out_dir / f"{split}_{label}_basin_timeseries.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(preds["observed"], preds["predicted"], s=8, alpha=0.35)
    lo = min(preds["observed"].min(), preds["predicted"].min())
    hi = max(preds["observed"].max(), preds["predicted"].max())
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    ax.set_xlabel("Observed")
    ax.set_ylabel("Predicted")
    ax.set_title(f"{split.title()} parity plot")
    fig.tight_layout()
    path = out_dir / f"{split}_parity.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    return paths
