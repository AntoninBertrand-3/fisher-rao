"""
Classification under the Riemannian Gaussian model, where argmin_k d_F(P, C_k) is the Bayes rule.

Model: K equiprobable classes with centers C_k = N(mu_k, Sigma_k); given Y = k, P has density
exp(-d_F(P, C_k)^2 / (2 tau^2)) / Z(tau) with respect to the Fisher volume (Z does not depend
on C_k by affine invariance). The Bayes rule is then h_F(P) = argmin_k d_F(P, C_k), and its
posterior probabilities are q_k(P) = softmax_k(-d_F(P, C_k)^2 / (2 tau^2)).

Sampling: chains of fisher_rao.riemannian_gaussian centered at N(0, I), transported to C_k by the
isometry (mu, Sigma) -> (mu_k + L_k mu, L_k Sigma L_k^T), L_k L_k^T = Sigma_k. The stored state
i of a chain is given the label i mod K (balanced classes).

Evaluation: d_F (BFGS, tol EVAL_TOL), d_0 and the directed triangle divergences delta_c and
delta_perp of Collas et al. (2022), all from the center to the point (center-first order, as
in the project's former MDM benchmark), between each point and every center. Each method gives
the nearest-center rule h_m(P) = argmin_k m(C_k, P). The risk R(h) = 1 - E[q_{h(P)}(P)] is
estimated without label noise, and R(h_m) - R(h_F) = E[max_k q_k - q_{h_m}] >= 0 pointwise.
Accuracies against the simulated labels are reported as a consistency check. Standard errors
are computed across the independent chains.

Centers are drawn once from a fixed seed as C_k = Exp_{N(0,I)}(v_k) with Fisher norm
||v_k|| = CENTER_RADIUS and direction uniform for the Fisher metric at N(0, I); they are not
selected for any property of d_F or d_0.

Run from the repository root: python -m scripts.run_riemannian_gaussian_classification
Outputs: output/riemannian_gaussian_classification.{csv,json,npz}; the npz holds all
distances and the sampled points around N(0, I).
"""
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from fisher_rao.distance import dist2_d0, dist2_delta_c, dist2_delta_perp, dist2_dF
from fisher_rao.mvn import exp_map_mvn
from fisher_rao.riemannian_gaussian import sample_riemannian_gaussian

P = 7
TAUS = (0.3, 0.6, 1.0)
CENTER_CONFIGS = {'K3': dict(n_classes=3, seed=101), 'K5': dict(n_classes=5, seed=102)}
CENTER_RADIUS = 1.5
N_CHAINS = 12
N_SAMPLES_PER_CHAIN = 400
THIN = 25
BURN_IN = 2000
SAMPLING_TOL = 1e-6
EVAL_TOL = 1e-10
N_WORKERS = 12
STEM = 'output/riemannian_gaussian_classification'
METHODS = {'dF': partial(dist2_dF, tol=EVAL_TOL), 'd0': dist2_d0,
           'delta_c': dist2_delta_c, 'delta_perp': dist2_delta_perp}


def make_centers(n_classes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Draws class centers C_k = Exp_{N(0,I)}(v_k) with ||v_k||_F = CENTER_RADIUS.

    In Fisher-orthonormal coordinates z at N(0, I), v = (z_mu, T) with T_ii = sqrt(2) z_ii and
    T_ij = z_ij (i < j), so that ||v||_F^2 = |z|^2; z is uniform on the sphere of radius
    CENTER_RADIUS.

    Parameters
    ----------
    n_classes : int
        Number K of centers.
    seed : int
        Seed of the NumPy generator.

    Returns
    -------
    means : ndarray
        Center means of shape (K, P).
    covariances : ndarray
        Center SPD covariances of shape (K, P, P).
    """
    rng = np.random.default_rng(seed)
    rows, cols = np.triu_indices(P)
    means, covariances = [], []
    for _ in range(n_classes):
        z = rng.standard_normal(P + rows.size)
        z *= CENTER_RADIUS / np.linalg.norm(z)
        T = np.zeros((P, P))
        T[rows, cols] = np.where(rows == cols, np.sqrt(2), 1.0) * z[P:]
        T = T + np.triu(T, 1).T
        mean, covariance = exp_map_mvn(np.zeros(P), np.eye(P), z[:P], T)
        means.append(mean)
        covariances.append(covariance)
    return np.array(means), np.array(covariances)


def run_chain(tau: float, seed: tuple[int, int]) -> dict:
    """
    Runs one sampling chain centered at N(0, I) (worker task).

    Parameters
    ----------
    tau : float
        Dispersion.
    seed : tuple of int
        Seed (tau index, chain index) of the chain.

    Returns
    -------
    dict
        Output of sample_riemannian_gaussian, plus the runtime in seconds.
    """
    start = time.perf_counter()
    chain = sample_riemannian_gaussian(P, tau, N_SAMPLES_PER_CHAIN, THIN, BURN_IN, seed=list(seed),
                                       tol=SAMPLING_TOL)
    chain['runtime'] = time.perf_counter() - start
    return chain


def evaluate_points(mus: np.ndarray, Sigmas: np.ndarray, center_means: np.ndarray,
                    center_covariances: np.ndarray) -> tuple[dict, dict]:
    """
    Computes every method of METHODS from each center to each point (worker task).

    Parameters
    ----------
    mus : ndarray
        Point means of shape (N, P).
    Sigmas : ndarray
        Point SPD covariances of shape (N, P, P).
    center_means : ndarray
        Center means of shape (K, P).
    center_covariances : ndarray
        Center SPD covariances of shape (K, P, P).

    Returns
    -------
    distances : dict
        For each method name, the values m(C_k, P_i) (square roots of the squared
        distances or divergences), of shape (N, K).
    runtimes : dict
        For each method name, the total runtime in seconds.
    """
    distances, runtimes = {}, {}
    for name, dist2 in METHODS.items():
        start = time.perf_counter()
        distances[name] = np.sqrt([[dist2(m_k, S_k, mu, Sigma)
                                    for m_k, S_k in zip(center_means, center_covariances)]
                                   for mu, Sigma in zip(mus, Sigmas)])
        runtimes[name] = time.perf_counter() - start
    return distances, runtimes


def classification_metrics(distances: dict, labels: np.ndarray, tau: float) -> dict:
    """
    Risks, excess risks and accuracies of the nearest-center rules of all methods.

    Parameters
    ----------
    distances : dict
        For each method name, distances to the centers of shape (N, K); 'dF' is the reference.
    labels : ndarray
        Simulated class labels of shape (N,).
    tau : float
        Dispersion entering the posteriors q_k = softmax_k(-d_F^2 / (2 tau^2)).

    Returns
    -------
    dict
        For each method m: risk_m (posterior-based), excess_risk_m = risk_m - risk_dF,
        accuracy_m against labels, disagreement_m with the d_F rule, and the median and
        largest relative deviation |m / d_F - 1| over all point-center pairs; and
        min_d0_minus_dF, the smallest d_0 - d_F.
    """
    dist_F = distances['dF']
    logits = -dist_F**2 / (2 * tau**2)
    q = np.exp(logits - logits.max(axis=1, keepdims=True))
    q /= q.sum(axis=1, keepdims=True)
    index = np.arange(len(labels))
    q_F = q[index, dist_F.argmin(axis=1)]
    metrics = {}
    for name, dist in distances.items():
        pred = dist.argmin(axis=1)
        q_m = q[index, pred]
        relative_deviation = np.abs(dist / dist_F - 1)
        metrics.update({f'risk_{name}': 1 - q_m.mean(), f'excess_risk_{name}': np.mean(q_F - q_m),
                        f'accuracy_{name}': np.mean(pred == labels),
                        f'disagreement_{name}': np.mean(pred != dist_F.argmin(axis=1)),
                        f'median_rel_dev_{name}': np.median(relative_deviation),
                        f'max_rel_dev_{name}': np.max(relative_deviation)})
    metrics['min_d0_minus_dF'] = np.min(distances['d0'] - dist_F)
    return metrics


def gelman_rubin(chains: np.ndarray) -> float:
    """
    Potential scale reduction factor R-hat of a scalar across chains.

    Parameters
    ----------
    chains : ndarray
        Values of shape (n_chains, n_samples).

    Returns
    -------
    float
        R-hat; values close to 1 indicate agreement between chains.
    """
    n = chains.shape[1]
    within = chains.var(axis=1, ddof=1).mean()
    between = n * chains.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * within + between / n) / within))


def main() -> None:
    """
    Samples the chains, evaluates all rules for every center configuration and tau, and saves results.
    """
    centers = {name: make_centers(**config) for name, config in CENTER_CONFIGS.items()}
    rows, summary, arrays = [], [], {}
    with ProcessPoolExecutor(N_WORKERS) as pool:
        for tau_index, tau in enumerate(TAUS):
            start = time.perf_counter()
            chains = list(pool.map(run_chain, [tau] * N_CHAINS,
                                   [(tau_index, c) for c in range(N_CHAINS)]))
            print(f'tau={tau}: sampled {N_CHAINS} chains in {time.perf_counter() - start:.0f}s', flush=True)
            chain_dF = np.array([chain['dist_F'] for chain in chains])
            chain_logdet = np.array([np.linalg.slogdet(chain['Sigmas'])[1] for chain in chains])
            diagnostics = dict(stage1_rate=[c['stage1_rate'] for c in chains],
                               accept_rate=[c['accept_rate'] for c in chains],
                               chain_runtime=[c['runtime'] for c in chains],
                               rhat_dist_F=gelman_rubin(chain_dF), rhat_logdet=gelman_rubin(chain_logdet),
                               mean_dist_F=float(chain_dF.mean()))

            for name, (center_means, center_covariances) in centers.items():
                n_classes = len(center_means)
                labels = np.arange(N_SAMPLES_PER_CHAIN) % n_classes
                L = np.linalg.cholesky(center_covariances)[labels]
                tasks = [(center_means[labels] + np.einsum('nij,nj->ni', L, c['mus']),
                          L @ c['Sigmas'] @ L.transpose(0, 2, 1)) for c in chains]
                start = time.perf_counter()
                results = list(pool.map(evaluate_points, [t[0] for t in tasks], [t[1] for t in tasks],
                                        [center_means] * N_CHAINS, [center_covariances] * N_CHAINS))
                print(f'  {name}: evaluated in {time.perf_counter() - start:.0f}s', flush=True)
                distances = {m: np.array([r[0][m] for r in results]) for m in METHODS}
                for m, value in distances.items():
                    arrays[f'{name}_tau{tau}_{m}'] = value
                # Sampling-tolerance check: chain value of d_F(P, C_label) vs evaluation value.
                own = distances['dF'][:, np.arange(N_SAMPLES_PER_CHAIN), labels]
                tol_gap = float(np.max(np.abs(own - chain_dF)))

                per_chain = []
                for chain_index, (chain_distances, runtimes) in enumerate(results):
                    metrics = classification_metrics(chain_distances, labels, tau)
                    per_chain.append(metrics)
                    rows.append(dict(config=name, n_classes=n_classes, tau=tau, chain=chain_index,
                                     seed=f'{tau_index},{chain_index}', n_points=N_SAMPLES_PER_CHAIN,
                                     **{f'runtime_{m}': t for m, t in runtimes.items()}, **metrics))
                values = {k: np.array([m[k] for m in per_chain]) for k in per_chain[0]}
                pooled = classification_metrics({m: d.reshape(-1, n_classes) for m, d in distances.items()},
                                                np.tile(labels, N_CHAINS), tau)
                summary.append(dict(
                    config=name, n_classes=n_classes, tau=tau, n_points=N_CHAINS * N_SAMPLES_PER_CHAIN,
                    **{k: float(v) for k, v in pooled.items()},
                    **{f'{k}_se': float(v.std(ddof=1) / np.sqrt(N_CHAINS)) for k, v in values.items()
                       if not k.startswith(('median_rel', 'max_rel', 'min_'))},
                    sampling_tol_gap=tol_gap, chain_diagnostics=diagnostics))
            # Sampled points around N(0, I), before transport, kept for later reuse.
            arrays[f'tau{tau}_mus'] = np.array([c['mus'] for c in chains])
            arrays[f'tau{tau}_Sigmas'] = np.array([c['Sigmas'] for c in chains])

    with open(f'{STEM}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    setup = dict(p=P, taus=TAUS, center_radius=CENTER_RADIUS, center_configs=CENTER_CONFIGS,
                 n_chains=N_CHAINS, n_samples_per_chain=N_SAMPLES_PER_CHAIN, thin=THIN, burn_in=BURN_IN,
                 sampling_tol=SAMPLING_TOL, eval_tol=EVAL_TOL,
                 reference='d_F: BFGS on J(K) from K = 0 (fisher_rao.distance.dist2_dF), local minimum',
                 centers={name: dict(means=m.tolist(), covariances=c.tolist(),
                                     pairwise_dist_F=[[float(np.sqrt(dist2_dF(m[i], c[i], m[j], c[j])))
                                                       for j in range(len(m))] for i in range(len(m))])
                          for name, (m, c) in centers.items()})
    with open(f'{STEM}.json', 'w') as f:
        json.dump(dict(setup=setup, summary=summary), f, indent=2)
    np.savez_compressed(f'{STEM}.npz', **arrays)

    for s in summary:
        print(f"\n{s['config']} tau={s['tau']}: Bayes risk {s['risk_dF']:.4f}, "
              f"R-hat {s['chain_diagnostics']['rhat_dist_F']:.3f}")
        for m in METHODS:
            print(f"  {m:10} excess risk {s[f'excess_risk_{m}']:9.2e} (se {s[f'excess_risk_{m}_se']:7.1e})  "
                  f"disagreement {s[f'disagreement_{m}']:.4f}  accuracy {s[f'accuracy_{m}']:.3f}  "
                  f"median rel. dev. {s[f'median_rel_dev_{m}']:.1e}")


if __name__ == '__main__':
    main()
