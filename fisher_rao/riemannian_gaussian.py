import numpy as np

from fisher_rao.distance import dist2_d0, dist2_dF


def mvn_from_log_coordinates(x: np.ndarray, n_features: int) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Maps log coordinates (m, S) to a Gaussian N(mu, Sigma) and returns the log volume factor.

    The coordinates are x = (m, upper-triangular entries of S), with S symmetric,
    Sigma = exp(S) and mu = Sigma^{1/2} m. The Fisher volume is, up to a constant,
    det(Sigma)^{-1/2} dmu det(Sigma)^{-(p+1)/2} dSigma. With lambda the eigenvalues
    of S and g_ij = |lambda_i - lambda_j| / 2, one has dmu = det(Sigma)^{1/2} dm and
    dSigma = prod_i e^{lambda_i} prod_{i<j} (e^{lambda_i} - e^{lambda_j}) / (lambda_i - lambda_j) dS
           = det(Sigma)^{(p+1)/2} prod_{i<j} sinh(g_ij) / g_ij dS,
    so the Fisher volume is prod_{i<j} sinh(g_ij) / g_ij dm dS (project derivation,
    checked by finite differences in test_riemannian_gaussian).

    Parameters
    ----------
    x : ndarray
        Coordinates of shape (n_features + n_features (n_features + 1) / 2,):
        m first, then the entries of S above and on the diagonal, row by row.
    n_features : int
        Dimension p of the Gaussian.

    Returns
    -------
    mu : ndarray
        Mean of shape (n_features,).
    Sigma : ndarray
        SPD covariance of shape (n_features, n_features).
    log_volume : float
        sum_{i<j} log(sinh(g_ij) / g_ij), the log density of the Fisher volume
        with respect to dm dS, up to an additive constant.
    """
    rows, cols = np.triu_indices(n_features)
    S = np.zeros((n_features, n_features))
    S[rows, cols] = x[n_features:]
    S = S + np.triu(S, 1).T
    lam, V = np.linalg.eigh(S)
    Sigma = (V * np.exp(lam)) @ V.T
    mu = (V * np.exp(lam / 2)) @ (V.T @ x[:n_features])
    gaps = np.abs(lam[:, None] - lam[None, :])[np.triu_indices(n_features, 1)] / 2
    # log(sinh(g)/g) = g + log1p(-exp(-2g)) - log(2g), with limit g^2/6 at g = 0.
    safe = np.maximum(gaps, 1e-8)
    log_sinhc = np.where(gaps > 1e-8, safe + np.log1p(-np.exp(-2 * safe)) - np.log(2 * safe), gaps**2 / 6)
    return mu, 0.5 * (Sigma + Sigma.T), float(np.sum(log_sinhc))


def sample_riemannian_gaussian(n_features: int, tau: float, n_samples: int, thin: int,
                               burn_in: int, seed: int, step_factor: float = 1.0,
                               tol: float = 1e-6) -> dict:
    """
    Samples the Riemannian Gaussian f(P) ~ exp(-d_F(P, N(0, I))^2 / (2 tau^2)) on (mu, Sigma).

    The density is with respect to the Fisher volume. Random-walk Metropolis-Hastings
    in the log coordinates of mvn_from_log_coordinates, with delayed acceptance
    (Christen and Fox, 2005): a proposal is first accepted or rejected with d_0 in
    place of d_F (cheap), and only then with the ratio correcting d_0 to d_F, so
    that the chain targets exactly the d_F density. d_F is the BFGS value of
    dist2_dF (started at K = 0), a local minimum of J(K).

    The proposal is Gaussian with standard deviation 2.38 / sqrt(dim) times the
    Fisher scale of each coordinate at N(0, I): tau for m_i and S_ij (i < j),
    sqrt(2) tau for S_ii.

    Parameters
    ----------
    n_features : int
        Dimension p of the Gaussians.
    tau : float
        Dispersion tau > 0.
    n_samples : int
        Number of stored states.
    thin : int
        Number of Metropolis-Hastings steps between stored states.
    burn_in : int
        Number of initial steps discarded; the chain starts at N(0, I).
    seed : int or sequence of int
        Seed of the NumPy generator.
    step_factor : float, optional
        Multiplier of the proposal standard deviation (default 1).
    tol : float, optional
        Gradient tolerance of BFGS in dist2_dF (default 1e-6).

    Returns
    -------
    dict
        mus (n_samples, p), Sigmas (n_samples, p, p), dist_F (n_samples,) the
        values d_F(P, N(0, I)) at tolerance tol, and the acceptance rates
        stage1_rate (d_0 stage) and accept_rate (overall) over all steps.
    """
    rng = np.random.default_rng(seed)
    rows, cols = np.triu_indices(n_features)
    dim = n_features + rows.size
    fisher_scale = np.concatenate([np.ones(n_features), np.where(rows == cols, np.sqrt(2), 1.0)])
    step = step_factor * 2.38 / np.sqrt(dim) * tau * fisher_scale
    zero, eye = np.zeros(n_features), np.eye(n_features)

    x = np.zeros(dim)
    mu, Sigma, log_volume = mvn_from_log_coordinates(x, n_features)
    d0_sq, dF_sq = 0.0, 0.0
    n_stage1, n_accept = 0, 0
    mus, Sigmas, dist_F = [], [], []
    n_steps = burn_in + n_samples * thin
    for step_index in range(1, n_steps + 1):
        x_new = x + step * rng.standard_normal(dim)
        mu_new, Sigma_new, log_volume_new = mvn_from_log_coordinates(x_new, n_features)
        d0_sq_new = dist2_d0(zero, eye, mu_new, Sigma_new)
        log_ratio_d0 = log_volume_new - log_volume - (d0_sq_new - d0_sq) / (2 * tau**2)
        if np.log(rng.uniform()) < log_ratio_d0:
            n_stage1 += 1
            dF_sq_new = dist2_dF(zero, eye, mu_new, Sigma_new, tol=tol)
            log_ratio_correction = -(dF_sq_new - dF_sq - d0_sq_new + d0_sq) / (2 * tau**2)
            if np.log(rng.uniform()) < log_ratio_correction:
                n_accept += 1
                x, mu, Sigma, log_volume = x_new, mu_new, Sigma_new, log_volume_new
                d0_sq, dF_sq = d0_sq_new, dF_sq_new
        if step_index > burn_in and (step_index - burn_in) % thin == 0:
            mus.append(mu)
            Sigmas.append(Sigma)
            dist_F.append(np.sqrt(dF_sq))
    return dict(mus=np.array(mus), Sigmas=np.array(Sigmas), dist_F=np.array(dist_F),
                stage1_rate=n_stage1 / n_steps, accept_rate=n_accept / n_steps)
