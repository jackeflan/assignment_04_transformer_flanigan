# Pretrained LSTM

This folder contains the saved LSTM model for Assignment 4.

Training command:

```bash
uv run python main.py train
```

Evaluation command:

```bash
uv run python main.py evaluate --checkpoint checkpoints/best_model.pt --output-dir checkpoints --batch-size 256
```

Held-out test metrics:

- MAE: 0.7860
- RMSE: 2.4350
- NSE: 0.6574
- KGE: 0.7283
