# Model variants for WiFi CSI fall detection

Run every command from the `ml_model` folder. Every model takes input `(B, 150, 56)` and returns one logit per window `(B,)` for `BCEWithLogitsLoss`.

| name (`--model`) | file | description | params |
|---|---|---|---|
| `1dcnn_gru` (default) | `models/model_1dcnn_gru.py` | Original 1D-CNN + GRU, unchanged | 82,433 |
| `1dcnn_bigru` | `models/model_1dcnn_bigru.py` | 1D-CNN + bidirectional GRU (final states of both directions) | 76,289 |
| `1dcnn_lstm` | `models/model_1dcnn_lstm.py` | 1D-CNN + LSTM | 94,849 |
| `1dcnn_bilstm` | `models/model_1dcnn_bilstm.py` | 1D-CNN + bidirectional LSTM | 86,657 |
| `bilstm_attention` | `models/model_bilstm_attention.py` | BiLSTM on raw 150 steps + attention pooling | 27,266 |
| `1dcnn_bigru_attention` | `models/model_1dcnn_bigru_attention.py` | 1D-CNN + BiGRU + attention pooling | 78,402 |
| `tcn` | `models/model_tcn.py` | Temporal Convolutional Network (dilated causal convs) | 76,049 |
| `resnet1d` | `models/model_resnet1d.py` | 1D ResNet with residual blocks | 59,297 |
| `transformer` | `models/model_transformer.py` | Transformer encoder (2 layers, 4 heads) | 72,833 |
| `cnn_only` | `models/model_cnn_only.py` | 1D-CNN only, no RNN (shows what the GRU adds) | 47,233 |

Hyperparameters for each model live in `MODEL_CONFIGS` in `config.py`.

## Train and evaluate one model

```powershell
python run_experiment.py --model 1dcnn_bigru            # split + train + evaluate
python run_experiment.py --model tcn --epochs 10 --augment
```

Retrain or evaluate an existing run (the dir must already contain `v1_split.npz`):

```powershell
python train_v1.py --model 1dcnn_lstm --experiment-dir experiments\<dir>
python evaluate_v1.py --experiment-dir experiments\<dir>
python evaluate_v1.py --model transformer               # latest transformer run
```

`evaluate_v1.py` always rebuilds the architecture recorded in that run's `config.json` (`model_name`).

## Stability over many runs

```powershell
python run_multiple.py --model 1dcnn_bigru --runs 10
python evaluate_stability.py --model 1dcnn_bigru
```

## Compare models

```powershell
python compare_models.py                                   # all models, full epochs
python compare_models.py --models 1dcnn_gru,1dcnn_bigru,tcn
python compare_models.py --quick                           # 2-epoch smoke test
python compare_models.py --seeds 42,12345,2026             # repeat each model per seed
python compare_models.py --epochs 20 --augment
```

All models in one comparison share one train/val/test split. Output goes to `experiments\model_comparison\<timestamp>\`:

- `summary.csv`: one row per model × seed
- `summary_by_model.csv`: mean/std per model, ranked by `fall_f1` then `macro_f1`
- `comparison_config.json` and one run dir per model × seed

For fall detection, look at `fall_recall` / `fnr` first (missed falls), then `fall_f1` / `macro_f1`. One seed on ~109 trials is noisy, so use `--seeds` with 3 or more seeds before picking a winner.

## Experiment folder naming

New runs: `experiments\v1_baseline_<model_name>_<timestamp>\`, and `config.json` records `model_name`. Older `v1_baseline_<timestamp>` folders have no `model_name` and are treated as `1dcnn_gru`. Their checkpoints still load.

## Add a new model

1. Create `models/model_<name>.py` with an `nn.Module` whose `__init__(self, model_config=None)` defaults to `MODEL_CONFIGS["<name>"]` and whose `forward` returns `logits.squeeze(-1)`.
2. Add `"<name>": {...}` to `MODEL_CONFIGS` in `config.py`.
3. Add `"<name>": YourClass` to `MODEL_REGISTRY` in `models/__init__.py`.
4. Run `python check_models.py`. It checks output shapes, gradients, parameter counts, equivalence of the original model, and legacy checkpoint loading.
