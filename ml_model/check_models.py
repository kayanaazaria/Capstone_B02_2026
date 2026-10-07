"""Sanity checks for every registered model (run from the ml_model folder).

    python check_models.py

Exits non-zero on the first failed assertion and prints ALL CHECKS PASSED
when everything is fine. Read-only: never writes into experiments/.
"""
import json
from pathlib import Path
import subprocess

import torch
import torch.nn as nn

from config import EXPERIMENTS_DIR, EXPERIMENT_PREFIX
from model import CNN1D_GRU_FallDetector as ShimClass
from models import MODEL_NAMES, MODEL_REGISTRY, count_parameters, get_model
from models.common import bidirectional_last_hidden

ML_MODEL_DIR = Path(__file__).resolve().parent
MAX_PARAMS = 150_000


def check_shapes_and_grads():
    """(a) Output shape vs original, backward pass, param cap."""
    torch.manual_seed(0)
    x4 = torch.randn(4, 150, 56)
    x1 = torch.randn(1, 150, 56)

    reference = get_model("1dcnn_gru").eval()
    with torch.no_grad():
        ref_shape4 = tuple(reference(x4).shape)
        ref_shape1 = tuple(reference(x1).shape)
    assert ref_shape4 == (4,) and ref_shape1 == (1,), (ref_shape4, ref_shape1)

    print(f"{'MODEL':<24} | {'CLASS':<36} | {'PARAMS':>8} | OUT(B=4) | OUT(B=1)")
    print("-" * 96)

    for name in MODEL_NAMES:
        model = get_model(name)

        model.eval()
        with torch.no_grad():
            s4 = tuple(model(x4).shape)
            s1 = tuple(model(x1).shape)
        assert s4 == ref_shape4, f"{name}: B=4 output {s4} != {ref_shape4}"
        assert s1 == ref_shape1, f"{name}: B=1 output {s1} != {ref_shape1}"

        model.train()
        model.zero_grad()
        logits = model(x4)
        loss = nn.BCEWithLogitsLoss()(logits, torch.tensor([0.0, 1.0, 0.0, 1.0]))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads, f"{name}: no gradients"
        assert all(torch.isfinite(g).all() for g in grads), f"{name}: non-finite grad"

        n_params = count_parameters(model)
        assert n_params < MAX_PARAMS, f"{name}: {n_params} params >= {MAX_PARAMS}"

        print(
            f"{name:<24} | {type(model).__name__:<36} | {n_params:>8,} | "
            f"{str(s4):<8} | {s1}"
        )

    print(f"[OK] (a) {len(MODEL_NAMES)} models: shapes match original {ref_shape4}/{ref_shape1}, grads finite")


def check_shim():
    """(b) model.py re-exports the registry class."""
    assert ShimClass is MODEL_REGISTRY["1dcnn_gru"]
    print("[OK] (b) model.CNN1D_GRU_FallDetector is MODEL_REGISTRY['1dcnn_gru']")


def check_equivalence_with_head():
    """(c) Bitwise equivalence with the pre-change model.py from git HEAD."""
    try:
        result = subprocess.run(
            ["git", "-C", str(ML_MODEL_DIR), "show", "HEAD:ml_model/model.py"],
            capture_output=True,
            text=True,
        )
    except OSError as e:
        print(f"[SKIP] (c) git unavailable: {e}")
        return

    if result.returncode != 0 or not result.stdout.strip():
        print("[SKIP] (c) HEAD:ml_model/model.py unavailable")
        return

    if "class CNN1D_GRU_FallDetector" not in result.stdout:
        print("[SKIP] (c) HEAD model.py is already the shim")
        return

    namespace = {}
    exec(compile(result.stdout, "HEAD:ml_model/model.py", "exec"), namespace)
    OldClass = namespace["CNN1D_GRU_FallDetector"]

    torch.manual_seed(0)
    old = OldClass()
    torch.manual_seed(0)
    new = get_model("1dcnn_gru")

    old_sd, new_sd = old.state_dict(), new.state_dict()
    assert list(old_sd) == list(new_sd), "state_dict keys differ"
    for k in old_sd:
        assert torch.equal(old_sd[k], new_sd[k]), f"tensor differs: {k}"

    old.eval()
    new.eval()
    x = torch.randn(8, 150, 56)
    with torch.no_grad():
        assert torch.equal(old(x), new(x)), "outputs differ"

    print(f"[OK] (c) identical to HEAD model.py ({len(old_sd)} state_dict tensors, outputs torch.equal)")


def check_legacy_checkpoints(limit=3):
    """(d) Legacy best_model.pt loads strictly into 1dcnn_gru."""
    loaded = []
    for d in sorted(EXPERIMENTS_DIR.glob(f"{EXPERIMENT_PREFIX}_*")):
        cfg_path, ckpt = d / "config.json", d / "best_model.pt"
        if not (cfg_path.exists() and ckpt.exists()):
            continue
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if "model_name" in cfg:
            continue

        model = get_model("1dcnn_gru", model_config=cfg["model"])
        model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
        loaded.append(d.name)
        if len(loaded) >= limit:
            break

    if not loaded:
        print("[SKIP] (d) no legacy checkpoints found")
    else:
        print(f"[OK] (d) legacy checkpoints loaded strict=True: {', '.join(loaded)}")


def check_bidirectional_readout():
    """(e) bidirectional_last_hidden == cat(out[:, -1, :H], out[:, 0, H:])."""
    torch.manual_seed(0)
    H = 5
    x = torch.randn(3, 11, 8)

    gru = nn.GRU(8, H, batch_first=True, bidirectional=True)
    out, h_n = gru(x)
    expected = torch.cat([out[:, -1, :H], out[:, 0, H:]], dim=-1)
    assert torch.allclose(bidirectional_last_hidden(h_n), expected, atol=1e-6)

    lstm = nn.LSTM(8, H, num_layers=2, batch_first=True, bidirectional=True)
    out, (h_n, _) = lstm(x)
    expected = torch.cat([out[:, -1, :H], out[:, 0, H:]], dim=-1)
    assert torch.allclose(bidirectional_last_hidden(h_n), expected, atol=1e-6)

    print("[OK] (e) bidirectional_last_hidden matches GRU and 2-layer LSTM outputs")


def check_unknown_name():
    """(f) Unknown model name raises ValueError."""
    try:
        get_model("does_not_exist")
    except ValueError:
        print("[OK] (f) get_model('does_not_exist') raises ValueError")
        return
    raise AssertionError("get_model('does_not_exist') did not raise ValueError")


if __name__ == "__main__":
    check_shapes_and_grads()
    check_shim()
    check_equivalence_with_head()
    check_legacy_checkpoints()
    check_bidirectional_readout()
    check_unknown_name()
    print("\nALL CHECKS PASSED")
