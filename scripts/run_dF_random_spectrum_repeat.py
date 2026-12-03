import csv
import json
import os

import numpy as np

from scripts.run_dF_random_geodesics import MAX_ITER, TOL, evaluate_case, latex_sci
from scripts.run_dF_random_geodesics_repeat import summarize
from fisher_rao.mvn import exp_map_mvn, fisher_norm2

DIMENSIONS = (2, 5, 10, 30)
N_TRIALS = 100
SEEDS = range(N_TRIALS)
STEM = "output/dF_random_spectrum_repeat"


def build_random_spectrum_case(n: int, seed: int) -> dict:
    """
    Builds P1 = Exp_{P0}(a, A) from P0 = N(0, I_n) with a ~ N(0, I_n) and A = diag(l),
    l ~ N(0, 2 I_n) independent of a.

    The orientation of A is fixed without loss of generality: (a, A) -> (Q a, Q A Q^T) is an
    isometry fixing P0, so only the position of a relative to the eigenbasis of A matters,
    and a is isotropic. The variance 2 makes l_k / sqrt(2) standard for the Fisher norm
    ||a||^2 + Tr(A^2) / 2, so that E||a||^2 = E Tr(A^2) / 2 = n. No rescaling is applied.

    Parameters
    ----------
    n : int
        Dimension.
    seed : int
        Seed of the NumPy generator drawing a and l.

    Returns
    -------
    dict
        Case record with the same keys as build_case of run_dF_random_geodesics; mean_norm
        is the drawn ||a|| and stretch is exp((l_max - l_min) / 2).
    """
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n)
    eigenvalues = np.sqrt(2) * rng.standard_normal(n)
    A = np.diag(eigenvalues)

    mu0, Sigma0 = np.zeros(n), np.eye(n)
    mu1, Sigma1 = exp_map_mvn(mu0, Sigma0, a, A)
    return dict(n=n, mean_norm=np.linalg.norm(a),
                stretch=np.exp((eigenvalues.max() - eigenvalues.min()) / 2), seed=seed,
                eigenvalues_A=eigenvalues, a=a, A=A, d_True=np.sqrt(fisher_norm2(Sigma0, a, A)),
                mu0=mu0, Sigma0=Sigma0, mu1=mu1, Sigma1=Sigma1)


def run_dimension(n: int) -> dict:
    """
    Runs d_F (BFGS) and d_0 on N_TRIALS random geodesics from N(0, I_n) drawn by
    build_random_spectrum_case, and saves the per-seed CSV and the JSON summary.

    Parameters
    ----------
    n : int
        Dimension.

    Returns
    -------
    dict
        Summary: mean d_True, statistics of d_True, ||a||, lambda, cond(Sigma1), eps_F and
        eps_0, iteration counts.
    """
    print(f"[run_dF_random_spectrum_repeat] n={n}, {N_TRIALS} seeds", flush=True)
    results = [evaluate_case(build_random_spectrum_case(n, seed)) for seed in SEEDS]
    with open(f"{STEM}_n{n}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    column = lambda key: np.array([r[key] for r in results])
    n_iter = column("n_iter")
    summary = dict(
        n=n, seeds=f"0..{N_TRIALS - 1}", d_True_mean=column("d_True").mean(),
        d_True=summarize(column("d_True")), mean_norm=summarize(column("mean_norm")),
        stretch=summarize(column("stretch")), cond_Sigma1=summarize(column("cond_Sigma1")),
        eps_F=summarize(column("rel_error_dF_vs_dTrue")), eps_0=summarize(column("rel_error_d0_vs_dTrue")),
        n_iter=dict(mean=n_iter.mean(), min=int(n_iter.min()), max=int(n_iter.max())),
        n_hit_max_iter=int(column("hit_max_iter").sum()),
    )
    for name in ("d_True", "mean_norm", "stretch", "cond_Sigma1", "eps_F", "eps_0"):
        stats = summary[name]
        print(f"  {name}: mean={stats['mean']:+.2e} std={stats['std']:.2e} "
              f"range=[{stats['min']:+.2e}, {stats['max']:+.2e}]")
    print(f"  iterations {summary['n_iter']}, hit max_iter: {summary['n_hit_max_iter']}", flush=True)

    settings = dict(
        P0="N(0, I_n)", n=n, n_trials=N_TRIALS,
        construction="a ~ N(0, I_n), A = diag(l), l ~ N(0, 2 I_n), no rescaling; P1 = Exp_P0(a, A)",
        reference="d_True = Fisher length of the generated geodesic",
        optimizer="BFGS (scipy), K_0 = 0, analytic gradient", tol=TOL, max_iter=MAX_ITER,
    )
    with open(f"{STEM}_n{n}.json", "w", encoding="utf-8") as file:
        json.dump(dict(settings=settings, summary=summary), file, indent=2)
    return summary


def latex_table(summaries: list[dict]) -> str:
    """
    Builds the booktabs LaTeX table with one row per dimension: mean d_True, mean |eps_F|,
    mean |eps_0| and mean BFGS iteration count over the N_TRIALS draws.

    Parameters
    ----------
    summaries : list of dict
        Summaries from run_dimension, ordered by dimension.

    Returns
    -------
    str
        LaTeX tabular environment.
    """
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$n$ & $d_{\mathrm{True}}$ & $\varepsilon_F$ & $\varepsilon_0$ & it. \\", r"\midrule"]
    for s in summaries:
        lines.append(f"{s['n']} & {s['d_True_mean']:.2f} & {latex_sci(s['eps_F']['mean_abs'])} & "
                     f"{latex_sci(s['eps_0']['mean_abs'])} & {s['n_iter']['mean']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    """
    Runs every dimension of DIMENSIONS whose JSON summary is not already in output/, then
    saves the LaTeX table of all dimensions.
    """
    summaries = []
    for n in DIMENSIONS:
        path = f"{STEM}_n{n}.json"
        if os.path.exists(path):
            print(f"[run_dF_random_spectrum_repeat] n={n}: reusing {path}")
            with open(path, encoding="utf-8") as file:
                summaries.append(json.load(file)["summary"])
        else:
            summaries.append(run_dimension(n))
    with open(f"{STEM}.tex", "w", encoding="utf-8") as file:
        file.write(latex_table(summaries) + "\n")
    print(f"[run_dF_random_spectrum_repeat] saved {STEM}.tex")


if __name__ == "__main__":
    main()
