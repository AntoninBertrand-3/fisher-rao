import csv
import json

import numpy as np

from scripts.run_dF_random_geodesics import MAX_ITER, TOL, evaluate_case, latex_sci
from scripts.run_dF_random_geodesics_repeat import summarize
from fisher_rao.mvn import exp_map_mvn, fisher_norm2

N = 30
LENGTH = 10.0       # d_True, Fisher length of the initial velocity (a, A)
N_TRIALS = 100
SEEDS = range(N_TRIALS)
STEM = "output/dF_random_tangent_repeat"


def build_random_tangent_case(n: int, length: float, seed: int) -> dict:
    """
    Builds P1 = Exp_{P0}(a, A) from P0 = N(0, I_n) with an initial velocity (a, A) whose
    direction is uniform on the Fisher unit sphere of the tangent space at P0.

    (a, A) is first drawn standard Gaussian for the Fisher inner product at P0,
    ||a||^2 + Tr(A^2) / 2: a ~ N(0, I_n), A = (G + G^T) / sqrt(2) with G standard Gaussian,
    so that A_ii ~ N(0, 2) and A_ij ~ N(0, 1) for i < j. It is then rescaled to Fisher
    norm `length`. Hence d_True = length, while ||a||, the spectrum of A and its
    eigenvectors are all random.

    Parameters
    ----------
    n : int
        Dimension.
    length : float
        Fisher norm of (a, A), i.e. the length d_True of the geodesic on [0, 1].
    seed : int
        Seed of the NumPy generator drawing a and G.

    Returns
    -------
    dict
        Case record with the same keys as build_case of run_dF_random_geodesics; mean_norm
        is the drawn ||a|| and stretch is exp((l_max - l_min) / 2) for the eigenvalues l of A.
    """
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n)
    G = rng.standard_normal((n, n))
    A = (G + G.T) / np.sqrt(2)

    mu0, Sigma0 = np.zeros(n), np.eye(n)
    scale = length / np.sqrt(fisher_norm2(Sigma0, a, A))
    a, A = scale * a, scale * A
    eigenvalues = np.linalg.eigvalsh(A)
    mu1, Sigma1 = exp_map_mvn(mu0, Sigma0, a, A)
    return dict(n=n, mean_norm=np.linalg.norm(a),
                stretch=np.exp((eigenvalues[-1] - eigenvalues[0]) / 2), seed=seed,
                eigenvalues_A=eigenvalues, a=a, A=A, d_True=np.sqrt(fisher_norm2(Sigma0, a, A)),
                mu0=mu0, Sigma0=Sigma0, mu1=mu1, Sigma1=Sigma1)


def latex_table(summary: dict) -> str:
    """
    Builds the one-row booktabs LaTeX table in the format of the run_dF_random_geodesics
    table, with ||a||, lambda, |eps_F|, |eps_0| and the iteration count averaged over the seeds.

    Parameters
    ----------
    summary : dict
        Summary of the run, as saved in the JSON output.

    Returns
    -------
    str
        LaTeX tabular environment.
    """
    return "\n".join([
        r"\begin{tabular}{rrrrrrr}", r"\toprule",
        r"$n$ & $\|a\|$ & $\lambda$ & $d_{\mathrm{True}}$ & $\varepsilon_F$ & $\varepsilon_0$ & it. \\",
        r"\midrule",
        f"{summary['n']} & {summary['mean_norm']['mean']:.2f} & {summary['stretch']['mean']:.1f} & "
        f"{summary['d_True_mean']:.2f} & {latex_sci(summary['eps_F']['mean_abs'])} & "
        f"{latex_sci(summary['eps_0']['mean_abs'])} & {summary['n_iter']['mean']:.0f} \\\\",
        r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    """
    Runs d_F (BFGS) and d_0 on N_TRIALS random geodesics of length LENGTH from N(0, I_N),
    and saves the per-seed CSV, a JSON summary and the LaTeX table.
    """
    print(f"[run_dF_random_tangent_repeat] n={N} d_True={LENGTH:g}, {N_TRIALS} seeds", flush=True)
    results = [evaluate_case(build_random_tangent_case(N, LENGTH, seed)) for seed in SEEDS]
    with open(f"{STEM}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    column = lambda key: np.array([r[key] for r in results])
    n_iter = column("n_iter")
    summary = dict(
        n=N, seeds=f"0..{N_TRIALS - 1}", d_True_mean=column("d_True").mean(),
        mean_norm=summarize(column("mean_norm")), stretch=summarize(column("stretch")),
        cond_Sigma1=summarize(column("cond_Sigma1")),
        eps_F=summarize(column("rel_error_dF_vs_dTrue")), eps_0=summarize(column("rel_error_d0_vs_dTrue")),
        n_iter=dict(mean=n_iter.mean(), min=int(n_iter.min()), max=int(n_iter.max())),
        n_hit_max_iter=int(column("hit_max_iter").sum()),
    )
    for name in ("mean_norm", "stretch", "cond_Sigma1", "eps_F", "eps_0"):
        stats = summary[name]
        print(f"  {name}: mean={stats['mean']:+.2e} std={stats['std']:.2e} "
              f"range=[{stats['min']:+.2e}, {stats['max']:+.2e}]")
    print(f"  iterations {summary['n_iter']}, hit max_iter: {summary['n_hit_max_iter']}")

    settings = dict(
        P0="N(0, I_n)", n=N, d_True=LENGTH, n_trials=N_TRIALS,
        construction="a ~ N(0, I_n), A = (G + G^T)/sqrt(2), G standard Gaussian, "
                     "(a, A) rescaled to Fisher norm d_True; P1 = Exp_P0(a, A)",
        reference="d_True = Fisher length of the generated geodesic",
        optimizer="BFGS (scipy), K_0 = 0, analytic gradient", tol=TOL, max_iter=MAX_ITER,
    )
    with open(f"{STEM}.json", "w", encoding="utf-8") as file:
        json.dump(dict(settings=settings, summary=summary), file, indent=2)
    with open(f"{STEM}.tex", "w", encoding="utf-8") as file:
        file.write(latex_table(summary) + "\n")
    print(f"[run_dF_random_tangent_repeat] saved {STEM}.{{csv,json,tex}}")


if __name__ == "__main__":
    main()
