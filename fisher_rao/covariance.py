"""Sample estimators of Gaussian parameters."""

import numpy as np


def estimate_descriptors(batches: np.ndarray, ddof: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Fit sample means and sample covariances to independent observation batches.

    Parameters
    ----------
    batches : ndarray, shape (k,m,n)
        k independent raw observation batches, each with m>n vectors.
    ddof : int, optional
        Delta degrees of freedom, as in np.cov: the covariance denominator is m-ddof.
        1 (default) gives the unbiased estimator, 0 the maximum-likelihood one (denominator m,
        used e.g. by Collas et al., ICASSP 2022). Only 0 and 1 are accepted.

    Returns
    -------
    means, covariances : ndarray, shapes (k,n), (k,n,n)
        Sample means and symmetric sample covariances using denominator m-ddof.

    Raises
    ------
    ValueError
        If ddof is not 0 or 1, or if shape, batch size, finiteness or numerical positive
        definiteness fails.
    """
    if ddof not in (0, 1) or isinstance(ddof, bool):
        raise ValueError(f'ddof must be 0 or 1, got {ddof!r}.')
    batches = np.asarray(batches, dtype=float)
    if batches.ndim != 3 or batches.shape[2] < 1 or batches.shape[1] <= batches.shape[2] or batches.shape[0] == 0:
        raise ValueError('Expected a nonempty (k,m,n) batch with m>n.')
    if not np.isfinite(batches).all():
        raise ValueError('Raw observations must be finite.')
    means = batches.mean(axis=1)
    centered = batches - means[:, None, :]
    covariances = centered.transpose(0, 2, 1) @ centered / (batches.shape[1] - ddof)
    if np.any(np.linalg.eigvalsh(covariances) <= 0):
        raise ValueError('A sample covariance is not numerically positive definite; no regularization applied.')
    return means, covariances
