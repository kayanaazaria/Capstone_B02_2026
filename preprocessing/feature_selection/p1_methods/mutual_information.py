"""
mutual_information.py — Mutual Information, selection family, supervised.

Measures dependency between each subcarrier and the target labels,
capturing non-linear relationships.
"""
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from ..base import FeatureSelector
from ..config import K

class MutualInfoSelector(FeatureSelector):
    def __init__(self, k=K):
        self.k = k
        self.selected_indices = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        N, T, C = X.shape
        X_flat = X.reshape(N * T, C)
        y_flat = np.repeat(y, T)

        # Hitung skor mutual information untuk setiap subcarrier
        mi_scores = mutual_info_classif(X_flat, y_flat, random_state=42)
        
        # Urutkan dari skor tertinggi dan ambil k terbaik
        self.selected_indices = np.argsort(mi_scores)[::-1][:self.k]

    def transform(self, window: np.ndarray) -> np.ndarray:
        return window[..., self.selected_indices]