# Pretrained LSTM Checkpoint

This folder contains a quick pretrained LSTM checkpoint for Assignment 4.

Training command:

```bash
uv run python main.py train --seq-len 30 --epochs 10 --batch-size 128 --max-basins 10 --stride 7 --hidden-size 64 --layers 1 --output-dir checkpoints
```

Evaluation command:

```bash
uv run python main.py evaluate --checkpoint checkpoints/best_model.pt --output-dir checkpoints --batch-size 256
```

Held-out test metrics:

- MAE: 0.6660
- RMSE: 1.4028
- NSE: 0.4655
- KGE: 0.5671

