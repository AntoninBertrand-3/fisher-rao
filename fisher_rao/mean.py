from typing import Callable

import numpy as np
from scipy.optimize import minimize

from fisher_rao.mvn import exp_map_mvn, fisher_norm2, log_map_mvn


def arithmetic_mean(means: np.ndarray, covariances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the arithmetic mean of a set of MVNs, parameter by parameter.

    Parameters
    ----------
    means : ndarray
        Means of shape (n_mvn, n_features).
    covariances : ndarray
        SPD covariances of shape (n_mvn, n_features, n_features).

    Returns
    -------
    mean : ndarray
        Arithmetic mean of the means, of shape (n_features,).
    covariance : ndarray
        Arithmetic mean of the covariances, of shape (n_features, n_features).
    """
    return means.mean(axis=0), covariances.mean(axis=0)


def geometric_mean(
    matrices: np.ndarray,
    init: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Computes the geometric mean of a set of SPD matrices under the
    affine-invariant Riemannian metric (fixed-point algorithm).

    Parameters
    ----------
    matrices : ndarray
        Set of SPD matrices of shape (n_matrices, n_features, n_features).
    init : ndarray, optional
        Initial SPD matrix of shape (n_features, n_features),
        by default the arithmetic mean.
    max_iter : int, optional
        Maximum number of iterations (default 50).
    tol : float, optional
        Relative tolerance on the Frobenius norm for the stopping criterion
        (default 1e-6).

    Returns
    -------
    ndarray
        Estimated geometric mean of shape (n_features, n_features).
    """
    M = matrices.mean(axis=0) if init is None else init
    for _ in range(max_iter):
        L = np.linalg.cholesky(M)
        iL = np.linalg.inv(L)
        # Mean of the logarithms of the whitened matrices L^{-1} C_k L^{-T}
        vals, vecs = np.linalg.eigh(iL @ matrices @ iL.T)
        S = np.mean((vecs * np.log(vals)[:, None, :]) @ vecs.swapaxes(-1, -2), axis=0)
        lam, U = np.linalg.eigh(0.5 * (S + S.T))
        M_new = L @ ((U * np.exp(lam)) @ U.T) @ L.T
        if np.linalg.norm(M_new - M, 'fro') < tol * np.linalg.norm(M, 'fro'):
            return M_new
        M = M_new
    return M


def geometric_mean_mvn(
    means: np.ndarray,
    covariances: np.ndarray,
    init: tuple[np.ndarray, np.ndarray] | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
    step_size: float = 1.0,
    backtracking: bool = False,
    armijo: float = 1e-4,
    objective_rtol: float = 1e-10,
    return_iterates: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the Fisher-Rao (Karcher) mean of a set of MVNs by Riemannian
    gradient descent, the MVN analogue of geometric_mean.

    Each iteration moves the current Gaussian P along the geodesic
    P <- Exp_P(step * (1/K) sum_k Log_P(P_k)), the mean logarithm being
    minus the Riemannian gradient of F(P) = (1/2K) sum_k d_F^2(P, P_k). It stops
    when the Fisher norm of the mean logarithm is below tol, i.e. when the
    Karcher equation sum_k Log_P(P_k) = 0 holds numerically. The logarithms
    come from log_map_mvn, warm-started at the minimizers K* of the previous
    iterate. With backtracking, F is evaluated at each candidate from its
    logarithms (d_F^2 = ||Log||_F^2, at no extra cost). A candidate is accepted under
    the Armijo condition with a noise margin,
    F(candidate) <= F(P) - armijo * step * ||grad F(P)||^2 + objective_rtol * F(P);
    otherwise it is rejected and the step is halved for the rest of the run. A plain
    decrease test is not enough: a step can jump across the minimum to a point of
    almost equal F and cycle. The margin prevents spurious rejections near
    convergence, where the required decrease falls below the accuracy of F, itself
    limited by the BFGS solves of d_F (fluctuations ~1e-14 F observed). This certifies
    stationarity, not a global minimum.

    Parameters
    ----------
    means : ndarray
        Means of shape (n_mvn, n_features).
    covariances : ndarray
        SPD covariances of shape (n_mvn, n_features, n_features).
    init : tuple of ndarray, optional
        Initial (mean, covariance), by default the arithmetic mean.
    max_iter : int, optional
        Maximum number of evaluations of all logarithms (default 100).
    tol : float, optional
        Tolerance on the Fisher norm of the mean logarithm (default 1e-8).
    step_size : float, optional
        Initial step along the geodesic (default 1).
    backtracking : bool, optional
        If True, halves the step whenever the Armijo condition fails (default
        False, fixed step).
    armijo : float, optional
        Sufficient-decrease constant of the Armijo condition (default 1e-4).
    objective_rtol : float, optional
        Relative noise margin on F in the Armijo condition (default 1e-10).
    return_iterates : bool, optional
        If True, also returns the accepted iterates (default False).

    Returns
    -------
    mean : ndarray
        Mean of the Karcher mean, of shape (n_features,).
    covariance : ndarray
        Covariance of the Karcher mean, of shape (n_features, n_features).
    iterate_means : ndarray
        Means of the iterates, of shape (n_iterates, n_features),
        only if return_iterates is True.
    iterate_covariances : ndarray
        Covariances of the iterates, of shape (n_iterates, n_features, n_features),
        only if return_iterates is True.
    """
    mean, covariance = arithmetic_mean(means, covariances) if init is None else init
    candidate = (mean, covariance)
    logs, objective, step = None, np.inf, step_size
    required_decrease = 0.0
    iterates = []
    for _ in range(max_iter):
        K_starts = [None] * len(means) if logs is None else [log[2] for log in logs]
        candidate_logs = [log_map_mvn(*candidate, mu, C, K_init=K, return_K=True)
                          for mu, C, K in zip(means, covariances, K_starts)]
        candidate_objective = np.mean([fisher_norm2(candidate[1], v, T) for v, T, _ in candidate_logs]) / 2
        if backtracking and candidate_objective > objective - required_decrease + objective_rtol * objective:
            step /= 2
        else:
            (mean, covariance), logs, objective = candidate, candidate_logs, candidate_objective
            iterates.append(candidate)
        v = np.mean([log[0] for log in logs], axis=0)
        T = np.mean([log[1] for log in logs], axis=0)
        grad_norm2 = fisher_norm2(covariance, v, T)
        if np.sqrt(grad_norm2) < tol:
            break
        required_decrease = armijo * step * grad_norm2
        candidate = exp_map_mvn(mean, covariance, v, T, t=step)
    if return_iterates:
        return (mean, covariance, np.array([m for m, _ in iterates]),
                np.array([C for _, C in iterates]))
    return mean, covariance


def _unpack(params: np.ndarray, n_features: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Builds an MVN from unconstrained parameters.

    Parameters
    ----------
    params : ndarray
        Mean, then lower-triangular entries of the Cholesky factor of the
        covariance with a logarithmic diagonal, of shape
        (n_features + n_features * (n_features + 1) / 2,).
    n_features : int
        Dimension of the MVN.

    Returns
    -------
    mean : ndarray
        Mean of shape (n_features,).
    covariance : ndarray
        SPD covariance of shape (n_features, n_features).
    """
    rows, cols = np.tril_indices(n_features)
    L = np.zeros((n_features, n_features))
    L[rows, cols] = params[n_features:]
    L[np.diag_indices(n_features)] = np.exp(np.diag(L))
    return params[:n_features], L @ L.T


def _pack(mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """
    Inverse of _unpack.

    Parameters
    ----------
    mean : ndarray
        Mean of shape (n_features,).
    covariance : ndarray
        SPD covariance of shape (n_features, n_features).

    Returns
    -------
    ndarray
        Unconstrained parameters, see _unpack.
    """
    L = np.linalg.cholesky(covariance)
    L[np.diag_indices(mean.size)] = np.log(np.diag(L))
    return np.concatenate([mean, L[np.tril_indices(mean.size)]])


def frechet_mean(
    means: np.ndarray,
    covariances: np.ndarray,
    dist2: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float],
    init: tuple[np.ndarray, np.ndarray] | None = None,
    tol: float = 1e-12,
    max_iter: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the Frechet mean of a set of MVNs for a given squared distance,
    i.e. the minimizer of sum_k dist2(mean, covariance, mu_k, C_k).

    The covariance is parametrized by its Cholesky factor with a logarithmic
    diagonal so that it stays SPD; the minimization uses L-BFGS-B with
    finite-difference gradients. Use dist2_d0 or dist2_dF from
    fisher_rao.distance for the geometric means.

    Parameters
    ----------
    means : ndarray
        Means of shape (n_mvn, n_features).
    covariances : ndarray
        SPD covariances of shape (n_mvn, n_features, n_features).
    dist2 : callable
        Squared distance dist2(mu0, C0, mu1, C1) between two MVNs.
    init : tuple of ndarray, optional
        Initial (mean, covariance), by default the arithmetic mean.
    tol : float, optional
        Tolerance of L-BFGS-B on the objective (default 1e-12). Because
        the gradient is computed by finite differences, the attainable
        accuracy on the parameters is about 1e-7.
    max_iter : int, optional
        Maximum number of L-BFGS-B iterations (default 500).

    Returns
    -------
    mean : ndarray
        Frechet mean of the means, of shape (n_features,).
    covariance : ndarray
        Frechet mean of the covariances, of shape (n_features, n_features).
    """
    n_features = means.shape[1]
    if init is None:
        init = arithmetic_mean(means, covariances)

    def objective(params: np.ndarray) -> float:
        mean, covariance = _unpack(params, n_features)
        return sum(dist2(mean, covariance, mu, C) for mu, C in zip(means, covariances))

    result = minimize(objective, _pack(*init), method='L-BFGS-B',
                      options=dict(ftol=tol, gtol=tol, maxiter=max_iter))
    return _unpack(result.x, n_features)


def _triangle_terms(m: np.ndarray, Sigma: np.ndarray, means: np.ndarray, whiteners: np.ndarray,
                    logdets: np.ndarray, kind: str) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Objective (1/2N) sum_i delta^2(C, P_i) of a triangle-divergence Frechet mean and its
    Euclidean gradient in (m, Sigma).

    The center C = N(m, Sigma) comes first, as in Collas et al. (ICASSP 2022), eq. (18).
    Formulas and gradients are those of docs/triangle_divergences.md, with h_i = mu_i - m,
    x_i = Sigma^{-1} h_i, q_i = h_i^T x_i and, for a center-side SPD argument T_i,
    H_i = S_i^{-1/2} log(Z_i) Z_i^{-1} S_i^{-1/2}, Z_i = S_i^{-1/2} T_i S_i^{-1/2},
    the gradient of d_SPD(T_i, S_i)^2 / 2 in T_i.

    Parameters
    ----------
    m : ndarray
        Center mean of shape (n_features,).
    Sigma : ndarray
        Center SPD covariance of shape (n_features, n_features).
    means : ndarray
        Observation means mu_i of shape (N, n_features).
    whiteners : ndarray
        Symmetric inverse square roots S_i^{-1/2} of the observation covariances,
        of shape (N, n_features, n_features).
    logdets : ndarray
        Log-determinants of the observation covariances, of shape (N,).
    kind : {'c', 'perp'}
        Divergence delta_c (Corollary 1) or delta_perp (Corollary 2).

    Returns
    -------
    float
        Objective value.
    ndarray
        Gradient with respect to m, of shape (n_features,).
    ndarray
        Symmetric gradient with respect to Sigma, of shape (n_features, n_features).
    """
    n = means.shape[1]
    h = means - m
    x = np.linalg.solve(Sigma, h.T).T
    q = np.einsum('ij,ij->i', h, x)
    xxT = x[:, :, None] * x[:, None, :]

    T = Sigma if kind == 'c' else Sigma + 0.5 * h[:, :, None] * h[:, None, :]
    lam, U = np.linalg.eigh(whiteners @ T @ whiteners)
    log_lam = np.log(lam)
    H = whiteners @ (U * (log_lam / lam)[:, None, :]) @ U.transpose(0, 2, 1) @ whiteners
    half_dspd2 = 0.5 * np.sum(log_lam**2, axis=1)

    if kind == 'c':
        ell = (logdets - np.linalg.slogdet(Sigma)[1]) / n
        t = 2 * np.sinh(ell / 4)**2 + q * np.exp(-ell / 2) / 4
        # arccosh(1 + t) = 2 arcsinh(sqrt(t / 2)), accurate for small t.
        acosh = 2 * np.arcsinh(np.sqrt(t / 2))
        values = 2 * acosh**2 + half_dspd2 - ell**2 / 2
        # r = arccosh(x) / sqrt(x^2 - 1) with x = 1 + t, equal to 1 at x = 1.
        r = np.ones_like(t)
        np.divide(acosh, np.sqrt(t * (t + 2)), out=r, where=t > 0)
        a = r * np.exp(-ell / 2)
        b = 4 * r * (np.sinh(ell / 2) / 2 - q * np.exp(-ell / 2) / 8) - ell
        grad_m = -2 * a[:, None] * x
        grad_Sigma = H - a[:, None, None] * xxT - (b / n)[:, None, None] * np.linalg.inv(Sigma)
    elif kind == 'perp':
        acosh = 2 * np.arcsinh(np.sqrt(q / 2))
        values = acosh**2 / 2 + half_dspd2
        # a = arccosh(1 + q) / sqrt(q (q + 2)), equal to 1 at q = 0.
        a = np.ones_like(q)
        np.divide(acosh, np.sqrt(q * (q + 2)), out=a, where=q > 0)
        grad_m = -2 * a[:, None] * x - np.einsum('nij,nj->ni', H, h)
        grad_Sigma = H - a[:, None, None] * xxT
    else:
        raise ValueError(f"kind must be 'c' or 'perp', got {kind!r}")

    grad_Sigma = grad_Sigma.mean(axis=0) / 2
    return values.mean() / 2, grad_m.mean(axis=0) / 2, 0.5 * (grad_Sigma + grad_Sigma.T)


def _triangle_objective(params: np.ndarray, means: np.ndarray, whiteners: np.ndarray,
                        logdets: np.ndarray, kind: str) -> tuple[float, np.ndarray]:
    """
    Objective of _triangle_terms and its gradient in the unconstrained parameters of _unpack.

    Parameters
    ----------
    params : ndarray
        Center parameters, see _unpack.
    means, whiteners, logdets, kind
        Observations and divergence, see _triangle_terms.

    Returns
    -------
    float
        Objective value.
    ndarray
        Gradient with respect to params.
    """
    n = means.shape[1]
    m, Sigma = _unpack(params, n)
    value, grad_m, grad_Sigma = _triangle_terms(m, Sigma, means, whiteners, logdets, kind)
    # Sigma = L L^T: dF/dL = 2 G L; the diagonal of L is exp of its parameter.
    L = np.linalg.cholesky(Sigma)
    grad_L = 2 * grad_Sigma @ L
    grad_L[np.diag_indices(n)] *= np.diag(L)
    return value, np.concatenate([grad_m, grad_L[np.tril_indices(n)]])


def triangle_frechet_mean(
    means: np.ndarray,
    covariances: np.ndarray,
    kind: str,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Computes the Frechet mean of a set of MVNs for a directed triangle divergence of
    Collas et al. (ICASSP 2022): a minimizer of sum_i delta^2(C, P_i), center first.

    The data are first affinely normalized by their arithmetic mean and the Cholesky factor
    of their arithmetic covariance; both divergences are affine-invariant, so the center is
    mapped back exactly. BFGS with the analytic gradient of _triangle_objective is run from
    two starts, the arithmetic mean and (arithmetic mean of the means, SPD geometric mean
    of the covariances), and the lowest objective is kept. The result is a stationary point,
    not a certified global minimum.

    Parameters
    ----------
    means : ndarray
        Means of shape (n_mvn, n_features).
    covariances : ndarray
        SPD covariances of shape (n_mvn, n_features, n_features).
    kind : {'c', 'perp'}
        Divergence delta_c (fisher_rao.distance.dist2_delta_c) or delta_perp (dist2_delta_perp).
    tol : float, optional
        Gradient tolerance of BFGS on the normalized parameters (default 1e-8).
    max_iter : int, optional
        Maximum number of BFGS iterations per start (default 500).

    Returns
    -------
    mean : ndarray
        Center mean of shape (n_features,).
    covariance : ndarray
        Center SPD covariance of shape (n_features, n_features).
    diagnostics : dict
        objective ((1/2N) sum_i delta^2 at the center), grad_norm (Fisher norm of the
        Riemannian gradient at the center), and per start: objectives, grad_norms,
        n_iters, success flags and messages of BFGS.
    """
    n = means.shape[1]
    center_mean, center_cov = arithmetic_mean(means, covariances)
    A = np.linalg.inv(np.linalg.cholesky(center_cov))
    norm_means = (means - center_mean) @ A.T
    norm_covs = A @ covariances @ A.T
    lam, U = np.linalg.eigh(norm_covs)
    whiteners = (U * lam[:, None, :]**-0.5) @ U.transpose(0, 2, 1)
    logdets = np.sum(np.log(lam), axis=1)

    starts = [(np.zeros(n), np.eye(n)), (np.zeros(n), geometric_mean(norm_covs, max_iter=500, tol=1e-12))]
    results = [minimize(_triangle_objective, _pack(*start), args=(norm_means, whiteners, logdets, kind),
                        jac=True, method='BFGS', options=dict(gtol=tol, maxiter=max_iter))
               for start in starts]

    grad_norms = []
    for result in results:
        m, Sigma = _unpack(result.x, n)
        # Riemannian gradient (Sigma g_m, 2 Sigma G Sigma): squared Fisher norm
        # g_m^T Sigma g_m + 2 ||L^T G L||_F^2, with (g_m, G) the Euclidean gradient in (m, Sigma).
        _, g_m, G = _triangle_terms(m, Sigma, norm_means, whiteners, logdets, kind)
        L = np.linalg.cholesky(Sigma)
        grad_norms.append(float(np.sqrt(g_m @ Sigma @ g_m + 2 * np.sum((L.T @ G @ L)**2))))

    best = int(np.argmin([result.fun for result in results]))
    m, Sigma = _unpack(results[best].x, n)
    iA = np.linalg.inv(A)
    diagnostics = dict(objective=float(results[best].fun), grad_norm=grad_norms[best], best_start=best,
                       objectives=[float(r.fun) for r in results], grad_norms=grad_norms,
                       n_iters=[int(r.nit) for r in results], success=[bool(r.success) for r in results],
                       messages=[str(r.message) for r in results])
    covariance = iA @ Sigma @ iA.T
    return center_mean + iA @ m, 0.5 * (covariance + covariance.T), diagnostics
