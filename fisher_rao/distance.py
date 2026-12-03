import numpy as np
from scipy.optimize import minimize


def dist2_L2(mu0: np.ndarray, Sigma0: np.ndarray, mu1: np.ndarray, Sigma1: np.ndarray) -> float:
    """
    Squared Euclidean distance between two MVNs.

    Parameters
    ----------
    mu0, mu1 : ndarray
        Means of shape (n_features,).
    Sigma0, Sigma1 : ndarray
        SPD covariance matrices of shape (n_features, n_features).

    Returns
    -------
    float
        ||mu0 - mu1||^2 + ||Sigma0 - Sigma1||_F^2.
    """
    return np.sum((mu0 - mu1)**2) + np.sum((Sigma0 - Sigma1)**2)


def dist2_Fisher(A: np.ndarray, B: np.ndarray) -> float:
    """
    Squared affine-invariant (Fisher) distance between two SPD matrices.

    Parameters
    ----------
    A, B : ndarray
        SPD matrices of shape (n_features, n_features).

    Returns
    -------
    float
        Sum of the squared logarithms of the eigenvalues of B^{-1} A.
    """
    iL = np.linalg.inv(np.linalg.cholesky(B))
    return np.sum(np.log(np.linalg.eigvalsh(iL @ A @ iL.T))**2)


def dist2_d0(mu0: np.ndarray, Sigma0: np.ndarray, mu1: np.ndarray, Sigma1: np.ndarray) -> float:
    """
    Squared zeroth approximation d_0 of the Fisher-Rao distance between two MVNs.

    The pair is first normalized so that the first MVN is N(0, I):
    mu = L^{-1}(mu1 - mu0) and Sigma = L^{-1} Sigma1 L^{-T}, with Sigma0 = L L^T. Then
    d_0^2 = 2 sum_i arccosh^2(c_i), where c_i are the singular values of
    Sigma^{-1/2} Y and Y = (I + Sigma + mu mu^T / 2) / 2.

    Parameters
    ----------
    mu0, mu1 : ndarray
        Means of shape (n_features,).
    Sigma0, Sigma1 : ndarray
        SPD covariance matrices of shape (n_features, n_features).

    Returns
    -------
    float
        Squared d_0 distance between N(mu0, Sigma0) and N(mu1, Sigma1).
    """
    iL = np.linalg.inv(np.linalg.cholesky(Sigma0))
    mu = iL @ (mu1 - mu0)
    Sigma = iL @ Sigma1 @ iL.T
    Y = 0.5 * (np.eye(mu.size) + Sigma + 0.5 * np.outer(mu, mu))
    iL_Sigma = np.linalg.inv(np.linalg.cholesky(Sigma))
    c = np.linalg.svd(iL_Sigma @ Y, compute_uv=False)
    return 2 * np.sum(np.arccosh(np.maximum(c, 1.0))**2)


def dist2_delta_c(mu0: np.ndarray, Sigma0: np.ndarray, mu1: np.ndarray, Sigma1: np.ndarray) -> float:
    """
    Squared directed triangle divergence delta_c from N(mu0, Sigma0) to N(mu1, Sigma1).

    Collas et al., ICASSP 2022, Corollary 1 (docs/triangle_divergences.md), in the metric
    of notation.md. With h = mu1 - mu0, q = h^T Sigma0^{-1} h, ell = (logdet Sigma1 -
    logdet Sigma0) / n and c = exp(ell),
    delta_c^2 = 2 arccosh^2((c + 1 + q/2) / (2 sqrt(c))) + (n-1) ell^2/2 + d_SPD(c Sigma0, Sigma1)^2/2
              = 2 arccosh^2(1 + t) + d_SPD(Sigma0, Sigma1)^2/2 - ell^2/2,
    with t = 2 sinh^2(ell/4) + q exp(-ell/2) / 4. It is generally asymmetric and not
    the Fisher-Rao distance; it equals d_F^2 for n = 1, equal means or equal covariances.

    Parameters
    ----------
    mu0, mu1 : ndarray
        Means of shape (n_features,).
    Sigma0, Sigma1 : ndarray
        SPD covariance matrices of shape (n_features, n_features).

    Returns
    -------
    float
        Squared divergence delta_c^2(N(mu0, Sigma0), N(mu1, Sigma1)).
    """
    h = mu1 - mu0
    q = h @ np.linalg.solve(Sigma0, h)
    ell = (np.linalg.slogdet(Sigma1)[1] - np.linalg.slogdet(Sigma0)[1]) / h.size
    t = 2 * np.sinh(ell / 4)**2 + q * np.exp(-ell / 2) / 4
    # arccosh(1 + t) = 2 arcsinh(sqrt(t / 2)), accurate for small t.
    return 2 * (2 * np.arcsinh(np.sqrt(t / 2)))**2 + dist2_Fisher(Sigma0, Sigma1) / 2 - ell**2 / 2


def dist2_delta_perp(mu0: np.ndarray, Sigma0: np.ndarray, mu1: np.ndarray, Sigma1: np.ndarray) -> float:
    """
    Squared directed triangle divergence delta_perp from N(mu0, Sigma0) to N(mu1, Sigma1).

    Collas et al., ICASSP 2022, Corollary 2 (docs/triangle_divergences.md), in the metric
    of notation.md. With h = mu1 - mu0 and q = h^T Sigma0^{-1} h,
    delta_perp^2 = arccosh^2(1 + q) / 2 + d_SPD(Sigma0 + h h^T / 2, Sigma1)^2 / 2.
    It is generally asymmetric and not the Fisher-Rao distance; it equals d_F^2 for
    equal means.

    Parameters
    ----------
    mu0, mu1 : ndarray
        Means of shape (n_features,).
    Sigma0, Sigma1 : ndarray
        SPD covariance matrices of shape (n_features, n_features).

    Returns
    -------
    float
        Squared divergence delta_perp^2(N(mu0, Sigma0), N(mu1, Sigma1)).
    """
    h = mu1 - mu0
    q = h @ np.linalg.solve(Sigma0, h)
    return (2 * np.arcsinh(np.sqrt(q / 2)))**2 / 2 + dist2_Fisher(Sigma0 + np.outer(h, h) / 2, Sigma1) / 2


def _reduced_problem(mu0: np.ndarray, Sigma0: np.ndarray, mu1: np.ndarray,
                     Sigma1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalizes a pair of MVNs and returns the fixed matrices of J(K).

    The pair is normalized so that the first MVN is N(0, I), as in dist2_d0.

    Parameters
    ----------
    mu0, mu1 : ndarray
        Means of shape (n_features,).
    Sigma0, Sigma1 : ndarray
        SPD covariance matrices of shape (n_features, n_features).

    Returns
    -------
    W : ndarray
        Whitening matrix with W^T W = Sigma^{-1}, of shape (n_features, n_features).
    Y : ndarray
        Matrix Y(0) = (I + Sigma + mu mu^T / 2) / 2 of the normalized pair,
        of shape (n_features, n_features).
    """
    iL = np.linalg.inv(np.linalg.cholesky(Sigma0))
    mu = iL @ (mu1 - mu0)
    Sigma = iL @ Sigma1 @ iL.T
    Y = 0.5 * (np.eye(mu.size) + Sigma + 0.5 * np.outer(mu, mu))
    W = np.linalg.inv(np.linalg.cholesky(Sigma))
    return W, Y


def _skew_objective(params: np.ndarray, W: np.ndarray, Y: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Objective J(K) of the reduced Fisher-Rao problem and its gradient.

    Parameters
    ----------
    params : ndarray
        Upper-triangular entries of the skew-symmetric matrix K,
        of shape (n_features * (n_features - 1) / 2,).
    W : ndarray
        Whitening matrix with W^T W = Sigma^{-1}, of shape (n_features, n_features).
    Y : ndarray
        Matrix Y(0) of the normalized pair, of shape (n_features, n_features).

    Returns
    -------
    float
        J(K) = 2 sum_i arccosh^2(c_i), c_i singular values of W (Y + K).
    ndarray
        Gradient of J with respect to params.
    """
    n = Y.shape[0]
    rows, cols = np.triu_indices(n, 1)
    K_upper = np.zeros((n, n))
    K_upper[rows, cols] = params
    U, c, Vt = np.linalg.svd(W @ (Y + K_upper - K_upper.T))
    c = np.maximum(c, 1.0)
    a = np.arccosh(c)
    # d(2 arccosh^2(c))/dc tends to 4 when c tends to 1.
    weights = np.full_like(c, 4.0)
    np.divide(4 * a, np.sqrt(c**2 - 1), out=weights, where=c > 1)
    G = W.T @ (U * weights) @ Vt
    return 2 * np.sum(a**2), G[rows, cols] - G[cols, rows]


def dist2_dF(mu0: np.ndarray, Sigma0: np.ndarray, mu1: np.ndarray, Sigma1: np.ndarray,
             tol: float = 1e-10, max_iter: int = 1000) -> float:
    """
    Squared Fisher-Rao distance between two MVNs, computed by optimization.

    The pair is normalized as in dist2_d0, then
    d_F^2 = min over skew-symmetric K of 2 sum_i arccosh^2(c_i(K)), where
    c_i(K) are the singular values of Sigma^{-1/2} (Y + K). The minimization
    uses BFGS started at K = 0, so that d_F <= d_0; the result is a local
    minimum.

    Parameters
    ----------
    mu0, mu1 : ndarray
        Means of shape (n_features,).
    Sigma0, Sigma1 : ndarray
        SPD covariance matrices of shape (n_features, n_features).
    tol : float, optional
        Gradient tolerance of BFGS (default 1e-10).
    max_iter : int, optional
        Maximum number of BFGS iterations (default 1000).

    Returns
    -------
    float
        Squared Fisher-Rao distance between N(mu0, Sigma0) and N(mu1, Sigma1).
    """
    W, Y = _reduced_problem(mu0, Sigma0, mu1, Sigma1)
    n = Y.shape[0]
    if n == 1:
        return _skew_objective(np.zeros(0), W, Y)[0]
    result = minimize(_skew_objective, np.zeros(n * (n - 1) // 2), args=(W, Y), jac=True,
                      method='BFGS', options=dict(gtol=tol, maxiter=max_iter))
    return result.fun


def dist2_dF_with_minimizer(mu0: np.ndarray, Sigma0: np.ndarray, mu1: np.ndarray,
                            Sigma1: np.ndarray, K_init: np.ndarray | None = None,
                            tol: float = 1e-10, max_iter: int = 1000,
                            ) -> tuple[float, np.ndarray]:
    """
    Squared Fisher-Rao distance as in dist2_dF, also returning the minimizer K*.

    K* is expressed in the coordinates of the pair normalized by the Cholesky
    factor of Sigma0 (see dist2_d0). Starting from K_init instead of K = 0 is
    useful as a warm start when the pair changes slightly; the bound
    d_F <= d_0 is then no longer guaranteed by construction.

    Parameters
    ----------
    mu0, mu1 : ndarray
        Means of shape (n_features,).
    Sigma0, Sigma1 : ndarray
        SPD covariance matrices of shape (n_features, n_features).
    K_init : ndarray, optional
        Initial skew-symmetric matrix of shape (n_features, n_features),
        by default 0.
    tol : float, optional
        Gradient tolerance of BFGS (default 1e-10).
    max_iter : int, optional
        Maximum number of BFGS iterations (default 1000).

    Returns
    -------
    dist2 : float
        Squared Fisher-Rao distance J(K*).
    K : ndarray
        Skew-symmetric minimizer K* of shape (n_features, n_features).
    """
    W, Y = _reduced_problem(mu0, Sigma0, mu1, Sigma1)
    n = Y.shape[0]
    if n == 1:
        return _skew_objective(np.zeros(0), W, Y)[0], np.zeros((1, 1))
    rows, cols = np.triu_indices(n, 1)
    params_init = np.zeros(rows.size) if K_init is None else K_init[rows, cols]
    result = minimize(_skew_objective, params_init, args=(W, Y), jac=True, method='BFGS',
                      options=dict(gtol=tol, maxiter=max_iter))
    K_upper = np.zeros((n, n))
    K_upper[rows, cols] = result.x
    return result.fun, K_upper - K_upper.T


def dist2_dF_iterates(mu0: np.ndarray, Sigma0: np.ndarray, mu1: np.ndarray, Sigma1: np.ndarray,
                      tol: float = 1e-10, max_iter: int = 1000, K_init: np.ndarray | None = None,
                      ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Squared Fisher-Rao distance as in dist2_dF, also returning the BFGS iterates.

    The iterates K_0, K_1, ..., K_T are those of the BFGS minimization of J(K).
    With the default K_0 = 0 they are those of dist2_dF, so that J(K_0) = d_0^2
    and J(K_T) = d_F^2. K_0 is in the coordinates of the pair normalized by the
    Cholesky factor of Sigma0, as in dist2_dF_with_minimizer.

    Parameters
    ----------
    mu0, mu1 : ndarray
        Means of shape (n_features,).
    Sigma0, Sigma1 : ndarray
        SPD covariance matrices of shape (n_features, n_features).
    tol : float, optional
        Gradient tolerance of BFGS (default 1e-10).
    max_iter : int, optional
        Maximum number of BFGS iterations (default 1000).
    K_init : ndarray, optional
        Initial skew-symmetric matrix K_0 of shape (n_features, n_features),
        by default 0.

    Returns
    -------
    dist2 : float
        Squared Fisher-Rao distance J(K_T).
    K_iterates : ndarray
        Skew-symmetric iterates K_k, of shape (T + 1, n_features, n_features).
    J_values : ndarray
        Objective values J(K_k), of shape (T + 1,).
    grad_norms : ndarray
        Sup norm of the gradient of J with respect to the upper-triangular
        entries of K_k (the quantity tested against tol by BFGS), of shape (T + 1,).
    """
    W, Y = _reduced_problem(mu0, Sigma0, mu1, Sigma1)
    n = Y.shape[0]
    rows, cols = np.triu_indices(n, 1)
    params_iterates = [np.zeros(rows.size) if K_init is None else K_init[rows, cols]]

    def record_iterate(intermediate_result) -> None:
        """
        Stores the current BFGS iterate (SciPy callback).

        Parameters
        ----------
        intermediate_result : OptimizeResult
            Current state of the optimizer, with the iterate in its attribute x.
        """
        params_iterates.append(intermediate_result.x.copy())

    if n > 1:
        minimize(_skew_objective, params_iterates[0], args=(W, Y), jac=True, method='BFGS',
                 callback=record_iterate, options=dict(gtol=tol, maxiter=max_iter))
    objectives = [_skew_objective(params, W, Y) for params in params_iterates]
    J_values = np.array([value for value, _ in objectives])
    grad_norms = np.array([np.max(np.abs(grad), initial=0.0) for _, grad in objectives])
    K_upper = np.zeros((len(params_iterates), n, n))
    K_upper[:, rows, cols] = params_iterates
    K_iterates = K_upper - K_upper.transpose(0, 2, 1)
    return J_values[-1], K_iterates, J_values, grad_norms
