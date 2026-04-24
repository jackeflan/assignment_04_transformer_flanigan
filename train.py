from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from data import Standardizer, inverse_transform_target
from model import StreamflowLSTM
from utils import choose_device, ensure_dir, regression_metrics, save_json
from visualization import plot_training_history


def _target_scaler_from_meta(meta: dict[str, object]) -> Standardizer:
    return Standardizer.from_dict(meta["target_scaler"])


def make_model(meta: dict[str, object], args) -> StreamflowLSTM:
    return StreamflowLSTM(
        num_features=int(meta["num_features"]),
        hidden_size=args.hidden_size,
        num_layers=args.layers,
        dropout=args.dropout,
    )


def run_epoch(model, loader, optimizer, loss_fn, device: torch.device, train: bool) -> float:
    model.train(train)
    losses = []
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = loss_fn(pred, y)
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model, loader, device: torch.device, target_scaler: Standardizer) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        pred_scaled = model(batch["x"].to(device)).detach().cpu().numpy().reshape(-1, 1)
        y_scaled = batch["y"].detach().cpu().numpy().reshape(-1, 1)
        transform = model.meta.get("target_transform", "none")
        pred = inverse_transform_target(target_scaler.inverse(pred_scaled), transform).reshape(-1)
        obs = inverse_transform_target(target_scaler.inverse(y_scaled), transform).reshape(-1)
        for basin_id, date, yhat, y in zip(batch["basin_id"], batch["date"], pred, obs):
            rows.append({"basin_id": basin_id, "date": date, "observed": float(y), "predicted": float(yhat)})
    return pd.DataFrame(rows)


def train_model(args, loaders: dict[str, object], meta: dict[str, object]) -> dict[str, object]:
    out_dir = ensure_dir(args.output_dir)
    device = choose_device()
    model = make_model(meta, args).to(device)
    model.meta = meta
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    target_scaler = _target_scaler_from_meta(meta)

    history = []
    best_nse = -np.inf
    stale_epochs = 0
    checkpoint_path = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, loaders["train"], optimizer, loss_fn, device, train=True)
        val_loss = run_epoch(model, loaders["val"], optimizer, loss_fn, device, train=False)
        val_pred = predict(model, loaders["val"], device, target_scaler)
        val_metrics = regression_metrics(val_pred["observed"].to_numpy(), val_pred["predicted"].to_numpy())

        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(
            f"epoch {epoch:03d} | train {train_loss:.4f} | val {val_loss:.4f} "
            f"| NSE {val_metrics['nse']:.3f} | KGE {val_metrics['kge']:.3f}"
        )

        if val_metrics["nse"] > best_nse:
            best_nse = val_metrics["nse"]
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "meta": meta,
                    "model_args": {
                        "hidden_size": args.hidden_size,
                        "layers": args.layers,
                        "dropout": args.dropout,
                    },
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1

        if args.early_stopping and stale_epochs >= args.patience:
            print(f"early stopping after {epoch} epochs; best validation NSE stayed at {best_nse:.3f}")
            break

    history_df = pd.DataFrame(history)
    history_path = out_dir / "training_history.csv"
    history_df.to_csv(history_path, index=False)
    plot_training_history(history_df, out_dir / "training_history.png")
    if getattr(args, "plots_dir", None):
        plots_dir = ensure_dir(args.plots_dir)
        plot_training_history(history_df, plots_dir / "training_history.png")
    save_json({"best_val_nse": float(best_nse), "checkpoint": str(checkpoint_path)}, out_dir / "training_summary.json")
    return {"checkpoint": checkpoint_path, "history": history_path, "best_val_nse": best_nse}


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[StreamflowLSTM, dict[str, object]]:
    device = device or choose_device()
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    meta = checkpoint["meta"]
    args = type("Args", (), checkpoint["model_args"])
    model = make_model(meta, args).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.meta = meta
    return model, checkpoint


def evaluate_model(checkpoint_path: str | Path, loader, output_dir: str | Path, split: str = "test") -> dict[str, object]:
    out_dir = ensure_dir(output_dir)
    device = choose_device()
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    target_scaler = _target_scaler_from_meta(checkpoint["meta"])
    preds = predict(model, loader, device, target_scaler)
    metrics = regression_metrics(preds["observed"].to_numpy(), preds["predicted"].to_numpy())

    by_basin = []
    for basin_id, group in preds.groupby("basin_id"):
        basin_metrics = regression_metrics(group["observed"].to_numpy(), group["predicted"].to_numpy())
        by_basin.append({"basin_id": basin_id, **basin_metrics})
    by_basin_df = pd.DataFrame(by_basin).sort_values("nse", ascending=False)

    preds.to_csv(out_dir / f"{split}_predictions.csv", index=False)
    by_basin_df.to_csv(out_dir / f"{split}_metrics_by_basin.csv", index=False)
    save_json(metrics, out_dir / f"{split}_metrics.json")
    return {"metrics": metrics, "predictions": preds, "by_basin": by_basin_df}
