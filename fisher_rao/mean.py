import time
from typing import Callable

import numpy as np
from scipy.linalg import solve_triangular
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


def _relative(m: np.ndarray, L: np.ndarray, means: np.ndarray,
              covariances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Expresses MVNs relative to a center N(m, L L^T), which becomes N(0, I).

    u_i = L^{-1} (mu_i - m) and C_i = L^{-1} Sigma_i L^{-T}, by triangular solves on all
    covariances at once.

    Parameters
    ----------
    m : ndarray
        Center mean of shape (n_features,).
    L : ndarray
        Lower Cholesky factor of the center covariance, of shape (n_features, n_features).
    means : ndarray
        Means of shape (N, n_features).
    covariances : ndarray
        Covariances of shape (N, n_features, n_features).

    Returns
    -------
    u : ndarray
        Relative means of shape (N, n_features).
    C : ndarray
        Symmetric relative covariances of shape (N, n_features, n_features).
    """
    N, n = means.shape
    u = solve_triangular(L, (means - m).T, lower=True).T
    # Stack the matrices side by side, (n, N n), so that one solve applies L^{-1} to all of them.
    Y = solve_triangular(L, covariances.transpose(1, 0, 2).reshape(n, N * n), lower=True)
    Y = Y.reshape(n, N, n).transpose(1, 2, 0)                       # Y_i = (L^{-1} Sigma_i)^T
    C = solve_triangular(L, Y.transpose(1, 0, 2).reshape(n, N * n), lower=True)
    C = C.reshape(n, N, n).transpose(1, 0, 2)                       # C_i = L^{-1} Sigma_i L^{-T}
    return u, 0.5 * (C + C.transpose(0, 2, 1))


def _d0_terms(u: np.ndarray, C: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Objective (1/2N) sum_i d_0^2(P, P_i) of a d_0 Frechet mean and its Riemannian gradient
    with respect to the center P, the center being N(0, I) after normalization (_relative).

    With D = I + u u^T / 2, E = C - D, R = C^{-1} E and T = E R / 4 + u u^T / 2 = Z Z^T - I
    (Z of fisher_rao.distance.dist2_d0, T symmetric PSD), d_0^2 / 2 = sum_j asinh^2(sqrt(lambda_j(T))).
    With f(s) = asinh^2(sqrt(s)), K = f'(T) (f'(0) = 1) and B = (R K + K R^T) / 4, the
    Euclidean gradients in (u, C) are g_u = (K - B) u and G_C = B - R K R^T / 4. A center
    variation (x, X) at N(0, I) moves (u, C) by (-x - X u / 2, -(X C + C X) / 2), so the
    Riemannian gradient (Fisher metric x^T y + Tr(X Y) / 2 at N(0, I)) is
    g = -g_u, H = -sym(g_u u^T) - C G_C - G_C C, averaged over i.

    Parameters
    ----------
    u : ndarray
        Relative means of shape (N, n_features).
    C : ndarray
        SPD relative covariances of shape (N, n_features, n_features).

    Returns
    -------
    float
        Objective (1/2N) sum_i d_0^2.
    ndarray
        Riemannian gradient g in the mean, of shape (n_features,).
    ndarray
        Symmetric Riemannian gradient H in the covariance, of shape (n_features, n_features).
    """
    n = u.shape[1]
    uu = u[:, :, None] * u[:, None, :]
    E = C - np.eye(n) - 0.5 * uu
    R = np.linalg.solve(C, E)
    T = 0.25 * E @ R + 0.5 * uu
    lam, U = np.linalg.eigh(0.5 * (T + T.transpose(0, 2, 1)))
    lam = np.maximum(lam, 0.0)          # T is PSD: only rounding errors are clipped
    s = np.sqrt(lam)
    a = np.arcsinh(s)
    # f'(s) = asinh(sqrt(s)) / (sqrt(s) sqrt(1 + s)) = 1 - 2 s / 3 + O(s^2).
    w = 1.0 - 2.0 * lam / 3.0
    np.divide(a, s * np.sqrt(1.0 + lam), out=w, where=lam > 1e-8)
    K = (U * w[:, None, :]) @ U.transpose(0, 2, 1)
    RT = R.transpose(0, 2, 1)
    B = 0.25 * (R @ K + K @ RT)
    g_u = np.einsum('nij,nj->ni', K - B, u)
    G_C = B - 0.25 * R @ K @ RT
    sym_gu = 0.5 * (g_u[:, :, None] * u[:, None, :] + u[:, :, None] * g_u[:, None, :])
    H = -(sym_gu + C @ G_C + G_C @ C).mean(axis=0)
    return float(np.sum(a**2, axis=1).mean()), -g_u.mean(axis=0), 0.5 * (H + H.T)


def _center_terms(kind: str, m: np.ndarray, Sigma: np.ndarray, data: dict
                  ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Objective (1/2N) sum_i dist2(P, P_i) of a Frechet mean and its Riemannian gradient at the
    center P = N(m, Sigma), in the coordinates where P is N(0, I).

    A variation (x, X) of N(0, I) is the variation (L x, L X L^T) of P, Sigma = L L^T.
    For the triangle divergences, the Euclidean gradient (g_m, G) of _triangle_terms gives
    g = L^T g_m and H = 2 L^T G L.

    Parameters
    ----------
    kind : {'d0', 'c', 'perp'}
        d_0 (fisher_rao.distance.dist2_d0), delta_c or delta_perp (center first).
    m : ndarray
        Center mean of shape (n_features,).
    Sigma : ndarray
        SPD center covariance of shape (n_features, n_features).
    data : dict
        means (N, n_features) and covariances (N, n_features, n_features); for the triangles
        also whiteners and logdets, see _triangle_terms.

    Returns
    -------
    float
        Objective value.
    ndarray
        Riemannian gradient g in the mean, of shape (n_features,).
    ndarray
        Riemannian gradient H in the covariance, of shape (n_features, n_features).
    ndarray
        Lower Cholesky factor L of Sigma.

    Raises
    ------
    ValueError
        If kind is unknown.
    """
    L = np.linalg.cholesky(Sigma)
    if kind == 'd0':
        value, g, H = _d0_terms(*_relative(m, L, data['means'], data['covariances']))
        return value, g, H, L
    if kind in ('c', 'perp'):
        value, g_m, G = _triangle_terms(m, Sigma, data['means'], data['whiteners'], data['logdets'], kind)
        return value, L.T @ g_m, 2 * L.T @ G @ L, L
    raise ValueError(f"kind must be 'd0', 'c' or 'perp', got {kind!r}")


def riemannian_frechet_mean(
    means: np.ndarray,
    covariances: np.ndarray,
    kind: str,
    max_iter: int = 50,
    tol: float = 1e-6,
    armijo: float = 1e-4,
    max_backtracks: int = 30,
    callback: Callable[[int, float, float, float], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Computes a Frechet mean argmin_P (1/2N) sum_i dist2(P, P_i) of MVNs, center first, by
    Riemannian gradient descent in the Fisher metric, with analytic gradients.

    The data are first normalized by the affine map of their arithmetic mean (all three
    divergences are affine-invariant) and the center is mapped back. Start: arithmetic
    mean. At the current center P = N(m, L L^T), the Riemannian gradient (g, H) is computed
    in the coordinates where P is N(0, I) (_center_terms); the step (x, X) = -alpha (g, H)
    goes through the second-order retraction of the Fisher geodesic at N(0, I),
    r = x + X x / 2, Q = I + X + (X X - x x^T) / 2, m <- m + L r, Sigma <- L Q L^T.
    Armijo backtracking (alpha halved) from min(1, 2 alpha_previous); a step is rejected if
    Q is not SPD. Stops when the Fisher norm sqrt(|g|^2 + |H|_F^2 / 2) < tol or after
    max_iter iterations. Because the Armijo test compares objective values, gradient norms
    below about sqrt(machine epsilon * objective) cannot be resolved: a smaller tol ends
    with a line-search failure. The result is a stationary point at best, not a certified global
    minimum; with a small max_iter it may not be stationary: read diagnostics['converged'].

    Parameters
    ----------
    means : ndarray
        Means of shape (N, n_features).
    covariances : ndarray
        SPD covariances of shape (N, n_features, n_features).
    kind : {'d0', 'c', 'perp'}
        d_0 (fisher_rao.distance.dist2_d0), delta_c (dist2_delta_c) or delta_perp
        (dist2_delta_perp).
    max_iter : int, optional
        Maximum number of iterations (default 50).
    tol : float, optional
        Tolerance on the Fisher norm of the Riemannian gradient (default 1e-6).
    armijo : float, optional
        Sufficient-decrease constant of the Armijo condition (default 1e-4).
    max_backtracks : int, optional
        Maximum number of step halvings per iteration (default 30).
    callback : callable, optional
        Called as callback(iteration, objective, grad_norm, step) after every iteration
        (iteration 0 is the start, with step 0), e.g. to log progress.

    Returns
    -------
    mean : ndarray
        Center mean of shape (n_features,).
    covariance : ndarray
        SPD center covariance of shape (n_features, n_features).
    diagnostics : dict
        objective and grad_norm at the returned center, converged, n_iter, n_evals, message,
        runtime (s), and the histories objectives, grad_norms, steps.

    Raises
    ------
    ValueError
        If kind is unknown or a covariance is not SPD.
    """
    start_time = time.perf_counter()
    n = means.shape[1]
    center_mean, center_cov = arithmetic_mean(means, covariances)
    A = np.linalg.cholesky(center_cov)
    norm_means, norm_covs = _relative(center_mean, A, means, covariances)
    lam, U = np.linalg.eigh(norm_covs)
    if not (lam > 0).all():
        raise ValueError('every covariance must be SPD')
    data = dict(means=norm_means, covariances=norm_covs,
                whiteners=(U * lam[:, None, :]**-0.5) @ U.transpose(0, 2, 1),
                logdets=np.sum(np.log(lam), axis=1))

    m, Sigma = np.zeros(n), np.eye(n)
    value, g, H, L = _center_terms(kind, m, Sigma, data)
    grad_norm = float(np.sqrt(g @ g + 0.5 * np.sum(H**2)))
    objectives, grad_norms, steps = [value], [grad_norm], []
    if callback is not None:
        callback(0, value, grad_norm, 0.0)
    n_evals, alpha, converged, message = 1, 0.5, grad_norm < tol, 'tolerance reached'

    for iteration in range(1, max_iter + 1):
        if converged:
            break
        alpha = min(1.0, 2 * alpha)
        for _ in range(max_backtracks):
            x, X = -alpha * g, -alpha * H
            Q = np.eye(n) + X + 0.5 * (X @ X - np.outer(x, x))
            if np.linalg.eigvalsh(Q)[0] > 0:
                m_new = m + L @ (x + 0.5 * X @ x)
                Sigma_new = L @ Q @ L.T
                Sigma_new = 0.5 * (Sigma_new + Sigma_new.T)
                trial = _center_terms(kind, m_new, Sigma_new, data)
                n_evals += 1
                if trial[0] <= value - armijo * alpha * grad_norm**2:
                    break
            alpha /= 2
        else:
            message = f'line search failed after {max_backtracks} halvings'
            break
        m, Sigma = m_new, Sigma_new
        value, g, H, L = trial
        grad_norm = float(np.sqrt(g @ g + 0.5 * np.sum(H**2)))
        objectives.append(value)
        grad_norms.append(grad_norm)
        steps.append(alpha)
        if callback is not None:
            callback(iteration, value, grad_norm, alpha)
        converged = grad_norm < tol
    else:
        if not converged:
            message = f'max_iter = {max_iter} reached'

    covariance = A @ Sigma @ A.T
    diagnostics = dict(objective=float(value), grad_norm=grad_norm, converged=bool(converged),
                       n_iter=len(steps), n_evals=n_evals, message=message,
                       runtime=time.perf_counter() - start_time,
                       objectives=[float(v) for v in objectives], grad_norms=grad_norms, steps=steps)
    return center_mean + A @ m, 0.5 * (covariance + covariance.T), diagnostics
