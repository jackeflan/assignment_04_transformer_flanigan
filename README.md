# HWRS640 Assignment 4: MiniCAMELS Transformer

This is a small Transformer project for one-day-ahead streamflow prediction with `minicamels`.

The model uses daily meteorological forcings (`prcp`, `tmax`, `tmin`, `srad`, `vp`) plus static basin attributes. Static attributes are standardized and repeated across each timestep, then concatenated with the dynamic inputs. A compact Transformer encoder reads the sequence and predicts the next day's `qobs`.

## Setup

```bash
uv sync
```

If you are already in the class environment, this also works:

```bash
uv run python main.py --help
```

## CLI

Summarize the dataset and make three exploratory plots:

```bash
uv run python main.py summarize-data --output-dir outputs
```

Train a simple Transformer:

```bash
uv run python main.py train --seq-len 30 --epochs 20 --batch-size 128 --max-basins 10
```

Evaluate the saved model:

```bash
uv run python main.py evaluate --checkpoint outputs/best_model.pt
```

Generate prediction plots from the saved model:

```bash
uv run python main.py plot --checkpoint outputs/best_model.pt
```

Use `--max-basins 50` if you want the full dataset. I left the default smaller so experiments finish while you still have a life.

## Split Strategy

This project uses a time-based split across all selected basins:

- Train: 1980-10-01 through 2000-09-30
- Validation: 2000-10-01 through 2005-09-30
- Test: 2005-10-01 through 2010-09-30

This avoids leakage because the model is validated and tested on future time periods that are not used to compute normalization statistics or update weights. The same basin can appear in each split, but no training window reaches forward into validation or test dates. That makes the task a clean one-day-ahead forecasting exercise rather than a random-window memorization problem.

## Files

- `main.py`: CLI entry point
- `data.py`: MiniCAMELS loading, preprocessing, windows, dataloaders
- `model.py`: Transformer regression model
- `train.py`: training, checkpointing, evaluation
- `utils.py`: reproducibility, metrics, JSON helpers
- `visualization.py`: exploratory and model result plots

