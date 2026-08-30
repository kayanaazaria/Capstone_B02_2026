"""
pca.py — Extraction family, unsupervised. Baseline candidate (P2).
"""
import numpy as np
from sklearn.decomposition import PCA
from ..base import FeatureSelector
from ..config import K


class PCASelector(FeatureSelector):
    def __init__(self, k=K):
        self.k = k
        self.pca = PCA(n_components=k)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        N, T, C = X.shape
        self.pca.fit(X.reshape(N * T, C))  # ignores y -- unsupervised

    def transform(self, window: np.ndarray) -> np.ndarray:
        return self.pca.transform(window)
