"""
ica.py — Independent Component Analysis, extraction family, unsupervised.

Same interface shape as PCASelector, different assumption: ICA looks for
statistically independent underlying sources rather than orthogonal
directions of maximum variance. Worth contrasting against PCA specifically
because CSI amplitude plausibly mixes a few independent physical sources
(body motion, ambient reflections, electronic noise) -- ICA is built to
separate exactly that kind of mixture, PCA is not.
"""
import numpy as np
from sklearn.decomposition import FastICA
from ..base import FeatureSelector
from ..config import K


class ICASelector(FeatureSelector):
    def __init__(self, k=K):
        self.k = k
        self.ica = FastICA(n_components=k, random_state=42, max_iter=1000)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        N, T, C = X.shape
        self.ica.fit(X.reshape(N * T, C))  # unsupervised, ignores y

    def transform(self, window: np.ndarray) -> np.ndarray:
        return self.ica.transform(window)
