"""
mutual_information.py — Supervised subcarrier selection, template for the
selection family (RFE and random-forest-importance follow the same shape:
collapse time axis to fit, then slice raw subcarriers for transform).
"""
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from ..base import FeatureSelector
from ..config import K


class MutualInfoSelector(FeatureSelector):
    """Selection family, supervised. Scores each of the 56 raw subcarriers
    by MI with the label (using per-window energy as the collapsed summary
    to fit against), keeps the top-k RAW subcarriers -- full 150-sample
    time series preserved for the ones kept, unlike PCA's new combinations."""
    def __init__(self, k=K):
        self.k = k
        self.selected_idx = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        # Collapse time axis to ONE scalar per subcarrier per window (energy)
        # purely to rank subcarriers -- the ranking, not this collapsed
        # value, is what gets used at transform time.
        energy_per_sc = np.sum(X ** 2, axis=1)  # [N, 56]
        scores = mutual_info_classif(energy_per_sc, y, random_state=42)
        self.selected_idx = np.argsort(scores)[::-1][:self.k]

    def transform(self, window: np.ndarray) -> np.ndarray:
        return window[:, self.selected_idx]  # [150,56] -> [150,k], full time series kept
