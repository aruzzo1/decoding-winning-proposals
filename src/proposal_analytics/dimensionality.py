"""EXTENSION: standardisation and principal component analysis of the feature matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def standardize(features: pd.DataFrame) -> pd.DataFrame:
    """Z-score each feature; constant features are dropped (they carry no information)."""
    varying = features.loc[:, features.std(ddof=0) > 0]
    scaled = StandardScaler().fit_transform(varying.to_numpy())
    return pd.DataFrame(scaled, index=features.index, columns=varying.columns)


@dataclass(frozen=True)
class PCAResult:
    """Scores, loadings and explained variance of a PCA."""

    scores: pd.DataFrame
    loadings: pd.DataFrame
    explained_variance_ratio: np.ndarray


def run_pca(standardized: pd.DataFrame, n_components: int | None = None, random_state: int = 42) -> PCAResult:
    """PCA on standardised features (deterministic ``svd_solver="full"``)."""
    n = n_components or min(standardized.shape)
    pca = PCA(n_components=n, svd_solver="full", random_state=random_state).fit(standardized.to_numpy())
    cols = [f"PC{i + 1}" for i in range(n)]
    return PCAResult(
        scores=pd.DataFrame(pca.transform(standardized.to_numpy()), index=standardized.index, columns=cols),
        loadings=pd.DataFrame(pca.components_.T, index=standardized.columns, columns=cols),
        explained_variance_ratio=pca.explained_variance_ratio_,
    )
