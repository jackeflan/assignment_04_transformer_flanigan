from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from data import build_dataloaders, rebuild_loader_from_checkpoint, summarize_dataset
from train import evaluate_model, train_model
from utils import ensure_dir, save_json, set_seed
from visualization import plot_exploratory, plot_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HWRS640 MiniCAMELS LSTM CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("summarize-data", help="Print dataset structure and save exploratory plots.")
    s.add_argument("--output-dir", default="outputs")
    s.add_argument("--max-basins", type=int, default=5)

    t = sub.add_parser("train", help="Train the LSTM model.")
    t.add_argument("--seq-len", type=int, default=60)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--max-basins", type=int, default=50)
    t.add_argument("--n-static", type=int, default=12)
    t.add_argument("--stride", type=int, default=3)
    t.add_argument("--hidden-size", type=int, default=128)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--dropout", type=float, default=0.2)
    t.add_argument("--target-transform", choices=["log1p", "none"], default="log1p")
    t.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--patience", type=int, default=12)
    t.add_argument("--output-dir", default="checkpoints")
    t.add_argument("--plots-dir", default="outputs")
    t.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("evaluate", help="Evaluate a saved checkpoint on the held-out test set.")
    e.add_argument("--checkpoint", default="outputs/best_model.pt")
    e.add_argument("--output-dir", default="outputs")
    e.add_argument("--batch-size", type=int, default=256)
    e.add_argument("--split", choices=["val", "test"], default="test")

    p = sub.add_parser("plot", help="Generate prediction plots from a saved checkpoint.")
    p.add_argument("--checkpoint", default="outputs/best_model.pt")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--split", choices=["val", "test"], default="test")

    return parser.parse_args()


def cmd_summarize(args: argparse.Namespace) -> None:
    out_dir = ensure_dir(args.output_dir)
    summary = summarize_dataset(max_basins=args.max_basins)
    save_json(summary, out_dir / "dataset_summary.json")
    paths = plot_exploratory(out_dir, max_basins=args.max_basins)
    print("Dataset summary")
    for key, value in summary.items():
        print(f"- {key}: {value}")
    print("Saved plots:")
    for path in paths:
        print(f"- {path}")


def cmd_train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    loaders, meta = build_dataloaders(
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_basins=args.max_basins,
        n_static=args.n_static,
        stride=args.stride,
        target_transform=args.target_transform,
    )
    print(f"Loaded samples: {meta['sample_counts']}")
    result = train_model(args, loaders, meta)
    print(f"Best checkpoint: {result['checkpoint']}")
    print(f"Best validation NSE: {result['best_val_nse']:.3f}")


def _load_checkpoint_dict(path: str | Path) -> dict[str, object]:
    return torch.load(path, map_location="cpu", weights_only=False)


def cmd_evaluate(args: argparse.Namespace, make_plots: bool = False) -> None:
    checkpoint = _load_checkpoint_dict(args.checkpoint)
    loader = rebuild_loader_from_checkpoint(checkpoint, split=args.split, batch_size=args.batch_size)
    result = evaluate_model(args.checkpoint, loader, args.output_dir, split=args.split)
    print(f"{args.split.title()} metrics:")
    for key, value in result["metrics"].items():
        print(f"- {key}: {value:.4f}")

    by_basin = result["by_basin"]
    if not by_basin.empty:
        print(f"Best basin by NSE: {by_basin.iloc[0]['basin_id']} ({by_basin.iloc[0]['nse']:.3f})")
        print(f"Worst basin by NSE: {by_basin.iloc[-1]['basin_id']} ({by_basin.iloc[-1]['nse']:.3f})")

    if make_plots:
        paths = plot_predictions(result["predictions"], by_basin, args.output_dir, split=args.split)
        print("Saved plots:")
        for path in paths:
            print(f"- {path}")


def cmd_plot(args: argparse.Namespace) -> None:
    preds_path = Path(args.output_dir) / f"{args.split}_predictions.csv"
    by_basin_path = Path(args.output_dir) / f"{args.split}_metrics_by_basin.csv"
    if preds_path.exists() and by_basin_path.exists():
        preds = pd.read_csv(preds_path)
        by_basin = pd.read_csv(by_basin_path)
        paths = plot_predictions(preds, by_basin, args.output_dir, split=args.split)
        print("Saved plots:")
        for path in paths:
            print(f"- {path}")
    else:
        cmd_evaluate(args, make_plots=True)


def main() -> None:
    args = parse_args()
    if args.command == "summarize-data":
        cmd_summarize(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "plot":
        cmd_plot(args)


if __name__ == "__main__":
    main()
