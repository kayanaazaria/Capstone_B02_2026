"""Backward-compatible shim.

The original 1D-CNN + GRU model now lives in models/model_1dcnn_gru.py.
This module re-exports it so `from model import CNN1D_GRU_FallDetector`
(train/evaluate/tune scripts and old best_model.pt checkpoints) keeps working.
"""
from models.model_1dcnn_gru import CNN1D_GRU_FallDetector

__all__ = ["CNN1D_GRU_FallDetector"]
