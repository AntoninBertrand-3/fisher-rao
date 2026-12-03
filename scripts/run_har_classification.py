"""
Nearest-center classification of UCI HAR windows (Anguita et al., 2012/2013) described as MVNs.

Data: data/UCI HAR Dataset, official split (train: 21 subjects, 7352 windows; test: 9 other
subjects, 2947 windows), 6 activities. Each window of 128 samples (2.56 s at 50 Hz) of the raw
channels total_acc_{x,y,z} and body_gyro_{x,y,z} gives a 6-dimensional MVN: sample mean and
unbiased sample covariance (fisher_rao.covariance.estimate_descriptors, no regularization). body_acc is
left out: total_acc - body_acc is the low-pass gravity, nearly constant over a window, which
makes 9-channel covariances nearly singular (median condition number about 3e5).

Methods (center fitted per class on the training windows, test window assigned to the nearest
center):
- dF: Fisher-Rao Karcher mean (fisher_rao.mean.geometric_mean_mvn) from two starts, the one with the
  lowest Frechet objective (1/2N) sum_i d_F^2 kept (initial step 1, halved when the objective would increase); prediction d_F(center, window), BFGS on J(K).
- delta_c, delta_perp: Frechet means of the directed triangle divergences of Collas et al.
  (ICASSP 2022), center first (fisher_rao.mean.triangle_frechet_mean); prediction delta(center, window).
- cov_only: affine-invariant SPD geometric mean (fisher_rao.mean.geometric_mean) and distance
  d_SPD (fisher_rao.distance.dist2_Fisher); the means are ignored.
- mean_only: arithmetic mean of the window means and Euclidean distance; covariances ignored.
All centers are stationary points of their objective, not certified global minima. No test
window is used to fit or tune anything.

Run from the repository root: python -m scripts.run_har_classification
Outputs: output/har_classification.{json,csv,npz}.
"""
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from fisher_rao.covariance import estimate_descriptors
from fisher_rao.distance import dist2_delta_c, dist2_delta_perp, dist2_dF, dist2_Fisher
from fisher_rao.mean import geometric_mean, geometric_mean_mvn, triangle_frechet_mean
from fisher_rao.mvn import fisher_norm2, log_map_mvn

DATA_DIR = 'data/UCI HAR Dataset'
CHANNELS = ('total_acc_x', 'total_acc_y', 'total_acc_z', 'body_gyro_x', 'body_gyro_y', 'body_gyro_z')
KARCHER_TOL = 1e-6          # Fisher norm of the mean logarithm (negligible against class spreads d_F ~ 1-15)
KARCHER_MAX_ITER = 300       # evaluations of all logarithms, rejected candidates included
# A fixed step 1 oscillates on the static activities, whose window covariances spread over
# d_F ~ 8-16; the step is therefore halved whenever the Frechet objective would increase.
KARCHER_STEP = 1.0
EVAL_TOL = 1e-10            # BFGS gradient tolerance of d_F
TRIANGLE_TOL = 1e-8
SPD_MEAN_TOL = 1e-12
N_WORKERS = 6
SUBSAMPLE = None            # e.g. 100 windows per class for a quick check; None for the full run
STEM = 'output/har_classification'
METHODS = ('dF', 'delta_c', 'delta_perp', 'cov_only', 'mean_only')


def load_split(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads the raw inertial windows of one split of UCI HAR.

    Parameters
    ----------
    split : {'train', 'test'}
        Official split.

    Returns
    -------
    windows : ndarray
        Raw signals of shape (n_windows, 128, len(CHANNELS)).
    labels : ndarray
        Activities 0..5 (file labels minus one), of shape (n_windows,).
    subjects : ndarray
        Subject identifiers, of shape (n_windows,).
    """
    folder = os.path.join(DATA_DIR, split)
    windows = np.stack([np.loadtxt(os.path.join(folder, 'Inertial Signals', f'{c}_{split}.txt'))
                        for c in CHANNELS], axis=-1)
    labels = np.loadtxt(os.path.join(folder, f'y_{split}.txt'), dtype=int) - 1
    subjects = np.loadtxt(os.path.join(folder, f'subject_{split}.txt'), dtype=int)
    return windows, labels, subjects


def karcher_diagnostics(center_mean: np.ndarray, center_cov: np.ndarray, means: np.ndarray,
                        covariances: np.ndarray) -> tuple[float, float]:
    """
    Frechet objective and Karcher residual of a candidate Fisher-Rao center.

    Uses d_F^2(C, P_i) = ||Log_C(P_i)||_F^2 and the Riemannian gradient
    -(1/N) sum_i Log_C(P_i) of (1/2N) sum_i d_F^2(C, P_i).

    Parameters
    ----------
    center_mean : ndarray
        Center mean of shape (n_features,).
    center_cov : ndarray
        Center SPD covariance of shape (n_features, n_features).
    means : ndarray
        Means of shape (N, n_features).
    covariances : ndarray
        SPD covariances of shape (N, n_features, n_features).

    Returns
    -------
    objective : float
        (1/2N) sum_i d_F^2(C, P_i).
    residual : float
        Fisher norm of (1/N) sum_i Log_C(P_i).
    """
    logs = [log_map_mvn(center_mean, center_cov, mu, C, tol=EVAL_TOL) for mu, C in zip(means, covariances)]
    objective = np.mean([fisher_norm2(center_cov, v, T) for v, T in logs]) / 2
    v = np.mean([log[0] for log in logs], axis=0)
    T = np.mean([log[1] for log in logs], axis=0)
    return float(objective), float(np.sqrt(fisher_norm2(center_cov, v, T)))


def fit_karcher_center(means: np.ndarray, covariances: np.ndarray, start: str) -> dict:
    """
    Fisher-Rao Karcher mean of one class from one start (worker task).

    Parameters
    ----------
    means : ndarray
        Training means of the class, of shape (N, n_features).
    covariances : ndarray
        Training SPD covariances of the class, of shape (N, n_features, n_features).
    start : {'arithmetic', 'geometric_cov'}
        Arithmetic mean, or (arithmetic mean of the means, SPD geometric mean of the covariances).

    Returns
    -------
    dict
        Center (mean, covariance), number of accepted iterations, Frechet objective,
        Karcher residual and runtime in seconds.
    """
    t0 = time.perf_counter()
    init = None
    if start == 'geometric_cov':
        init = (means.mean(axis=0), geometric_mean(covariances, max_iter=500, tol=SPD_MEAN_TOL))
    mean, cov, iterate_means, _ = geometric_mean_mvn(means, covariances, init=init, tol=KARCHER_TOL,
                                                     max_iter=KARCHER_MAX_ITER, step_size=KARCHER_STEP,
                                                     backtracking=True, return_iterates=True)
    objective, residual = karcher_diagnostics(mean, cov, means, covariances)
    return dict(start=start, mean=mean, covariance=cov, n_iter=len(iterate_means) - 1,
                objective=objective, karcher_residual=residual, runtime=time.perf_counter() - t0)


def dist2_to_centers(dist2, means: np.ndarray, covariances: np.ndarray, center_means: np.ndarray,
                     center_covs: np.ndarray) -> np.ndarray:
    """
    Squared distances or divergences dist2(center_k, P_i) from every center to every window.

    Parameters
    ----------
    dist2 : callable
        dist2(mu0, Sigma0, mu1, Sigma1), evaluated with the center as first argument.
    means : ndarray
        Window means of shape (N, n_features).
    covariances : ndarray
        Window SPD covariances of shape (N, n_features, n_features).
    center_means : ndarray
        Center means of shape (n_classes, n_features).
    center_covs : ndarray
        Center SPD covariances of shape (n_classes, n_features, n_features).

    Returns
    -------
    ndarray
        Values of shape (N, n_classes).
    """
    return np.array([[dist2(m_k, S_k, mu, C) for m_k, S_k in zip(center_means, center_covs)]
                     for mu, C in zip(means, covariances)])


def spd_mean_residual(center: np.ndarray, covariances: np.ndarray) -> float:
    """
    Frobenius norm of the mean whitened logarithm (1/N) sum_i log(G^{-1/2} C_i G^{-1/2}).

    It vanishes exactly at the affine-invariant SPD geometric mean G.

    Parameters
    ----------
    center : ndarray
        SPD matrix G of shape (n_features, n_features).
    covariances : ndarray
        SPD matrices C_i of shape (N, n_features, n_features).

    Returns
    -------
    float
        Norm of the mean whitened logarithm.
    """
    lam, U = np.linalg.eigh(center)
    whitener = (U * lam**-0.5) @ U.T
    lam_i, U_i = np.linalg.eigh(whitener @ covariances @ whitener)
    logs = (U_i * np.log(lam_i)[:, None, :]) @ U_i.transpose(0, 2, 1)
    return float(np.linalg.norm(logs.mean(axis=0)))


def classification_metrics(pred: np.ndarray, labels: np.ndarray, subjects: np.ndarray,
                           n_classes: int) -> dict:
    """
    Accuracy, per-class recall, macro F1, confusion matrix and per-subject accuracy.

    Parameters
    ----------
    pred : ndarray
        Predicted classes of shape (N,).
    labels : ndarray
        True classes of shape (N,).
    subjects : ndarray
        Subject identifiers of shape (N,).
    n_classes : int
        Number of classes.

    Returns
    -------
    dict
        accuracy, macro_f1, recall (per class), confusion (rows: true class, columns:
        predicted class), subject_accuracy (per test subject).
    """
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(confusion, (labels, pred), 1)
    true_positives = np.diag(confusion)
    recall = true_positives / confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = np.divide(true_positives, predicted, out=np.zeros(n_classes), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(n_classes),
                   where=precision + recall > 0)
    return dict(accuracy=float(np.mean(pred == labels)), macro_f1=float(f1.mean()),
                recall=recall.tolist(), confusion=confusion.tolist(),
                subject_accuracy={int(s): float(np.mean(pred[subjects == s] == labels[subjects == s]))
                                  for s in np.unique(subjects)})


def subsample_per_class(labels: np.ndarray, size: int | None, seed: int = 0) -> np.ndarray:
    """
    Indices of at most `size` windows per class, drawn without replacement (all if size is None).

    Parameters
    ----------
    labels : ndarray
        Classes of shape (N,).
    size : int or None
        Number of windows kept per class.
    seed : int, optional
        Seed of the NumPy generator (default 0).

    Returns
    -------
    ndarray
        Sorted indices.
    """
    if size is None:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == k), size, replace=False)
                                   for k in np.unique(labels)]))


def main() -> None:
    """
    Builds the descriptors, fits the centers of every method, classifies the test windows and saves results.
    """
    activities = [line.split()[1] for line in open(os.path.join(DATA_DIR, 'activity_labels.txt'))]
    n_classes = len(activities)
    data = {}
    for split in ('train', 'test'):
        windows, labels, subjects = load_split(split)
        keep = subsample_per_class(labels, SUBSAMPLE)
        means, covs = estimate_descriptors(windows[keep])
        data[split] = dict(means=means, covs=covs, labels=labels[keep], subjects=subjects[keep])
        cond = np.linalg.cond(covs)
        print(f'{split}: {len(keep)} windows, condition number median {np.median(cond):.3g}, '
              f'max {cond.max():.3g}', flush=True)
    train, test = data['train'], data['test']
    by_class = [(train['means'][train['labels'] == k], train['covs'][train['labels'] == k])
                for k in range(n_classes)]

    centers, diagnostics, fit_time, distances, predict_time = {}, {}, {}, {}, {}
    with ProcessPoolExecutor(N_WORKERS) as pool:
        # d_F: Karcher means, 6 classes x 2 starts in parallel.
        t0 = time.perf_counter()
        starts = ('arithmetic', 'geometric_cov')
        tasks = [(k, s) for k in range(n_classes) for s in starts]
        fits = list(pool.map(fit_karcher_center, [by_class[k][0] for k, _ in tasks],
                             [by_class[k][1] for k, _ in tasks], [s for _, s in tasks]))
        fit_time['dF'] = time.perf_counter() - t0
        per_class = [[f for (k, _), f in zip(tasks, fits) if k == c] for c in range(n_classes)]
        best = [min(runs, key=lambda f: f['objective']) for runs in per_class]
        centers['dF'] = (np.array([f['mean'] for f in best]), np.array([f['covariance'] for f in best]))
        diagnostics['dF'] = [[{k: v for k, v in f.items() if k not in ('mean', 'covariance')} for f in runs]
                             for runs in per_class]
        print(f'dF centers: {fit_time["dF"]:.0f}s, iterations '
              f'{[[f["n_iter"] for f in runs] for runs in per_class]}', flush=True)

        t0 = time.perf_counter()
        chunks = np.array_split(np.arange(len(test['labels'])), N_WORKERS)
        parts = pool.map(partial(dist2_to_centers, partial(dist2_dF, tol=EVAL_TOL)),
                         [test['means'][c] for c in chunks], [test['covs'][c] for c in chunks],
                         [centers['dF'][0]] * N_WORKERS, [centers['dF'][1]] * N_WORKERS)
        distances['dF'] = np.concatenate(list(parts))
        predict_time['dF'] = time.perf_counter() - t0

    for name, kind, dist2 in (('delta_c', 'c', dist2_delta_c), ('delta_perp', 'perp', dist2_delta_perp)):
        t0 = time.perf_counter()
        fits = [triangle_frechet_mean(m, C, kind, tol=TRIANGLE_TOL) for m, C in by_class]
        fit_time[name] = time.perf_counter() - t0
        centers[name] = (np.array([f[0] for f in fits]), np.array([f[1] for f in fits]))
        diagnostics[name] = [f[2] for f in fits]
        t0 = time.perf_counter()
        distances[name] = dist2_to_centers(dist2, test['means'], test['covs'], *centers[name])
        predict_time[name] = time.perf_counter() - t0

    t0 = time.perf_counter()
    spd_centers = np.array([geometric_mean(C, max_iter=500, tol=SPD_MEAN_TOL) for _, C in by_class])
    fit_time['cov_only'] = time.perf_counter() - t0
    centers['cov_only'] = (None, spd_centers)
    diagnostics['cov_only'] = [dict(residual=spd_mean_residual(G, C)) for G, (_, C) in zip(spd_centers, by_class)]
    t0 = time.perf_counter()
    distances['cov_only'] = np.array([[dist2_Fisher(G, C) for G in spd_centers] for C in test['covs']])
    predict_time['cov_only'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    mean_centers = np.array([m.mean(axis=0) for m, _ in by_class])
    fit_time['mean_only'] = time.perf_counter() - t0
    centers['mean_only'] = (mean_centers, None)
    t0 = time.perf_counter()
    distances['mean_only'] = np.sum((test['means'][:, None, :] - mean_centers[None])**2, axis=-1)
    predict_time['mean_only'] = time.perf_counter() - t0

    predictions = {m: distances[m].argmin(axis=1) for m in METHODS}
    results, rows = {}, []
    for m in METHODS:
        metrics = classification_metrics(predictions[m], test['labels'], test['subjects'], n_classes)
        metrics['disagreement_with_dF'] = float(np.mean(predictions[m] != predictions['dF']))
        metrics.update(fit_time=fit_time[m], predict_time=predict_time[m])
        results[m] = metrics
        rows.append(dict(method=m, accuracy=metrics['accuracy'], macro_f1=metrics['macro_f1'],
                         **{f'recall_{a}': r for a, r in zip(activities, metrics['recall'])},
                         disagreement_with_dF=metrics['disagreement_with_dF'],
                         fit_time=fit_time[m], predict_time=predict_time[m]))

    os.makedirs('output', exist_ok=True)
    with open(f'{STEM}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    setup = dict(data='UCI HAR Dataset, official train/test split', channels=CHANNELS,
                 descriptor='sample mean and unbiased sample covariance of each 128-sample window',
                 subsample_per_class=SUBSAMPLE, activities=activities,
                 n_train=len(train['labels']), n_test=len(test['labels']),
                 karcher_tol=KARCHER_TOL, karcher_max_iter=KARCHER_MAX_ITER, karcher_step=KARCHER_STEP, karcher_backtracking=True, eval_tol=EVAL_TOL,
                 triangle_tol=TRIANGLE_TOL, spd_mean_tol=SPD_MEAN_TOL,
                 orientation='center first for d_F, delta_c and delta_perp',
                 note='centers are stationary points of their objective, not certified global minima')
    with open(f'{STEM}.json', 'w') as f:
        json.dump(dict(setup=setup, results=results, center_diagnostics=diagnostics), f, indent=2)
    arrays = {f'dist2_{m}': distances[m] for m in METHODS}
    for m, (cm, cc) in centers.items():
        if cm is not None:
            arrays[f'center_means_{m}'] = cm
        if cc is not None:
            arrays[f'center_covs_{m}'] = cc
    np.savez_compressed(f'{STEM}.npz', test_labels=test['labels'], test_subjects=test['subjects'], **arrays)

    print()
    for m in METHODS:
        r = results[m]
        print(f'{m:11} accuracy {r["accuracy"]:.4f}  macro F1 {r["macro_f1"]:.4f}  '
              f'disagreement with dF {r["disagreement_with_dF"]:.4f}  '
              f'fit {r["fit_time"]:.1f}s  predict {r["predict_time"]:.1f}s')


if __name__ == '__main__':
    main()
