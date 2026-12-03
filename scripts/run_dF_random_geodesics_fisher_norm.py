import csv
import json

import numpy as np
from scipy.stats import ortho_group

from scripts.run_dF_random_geodesics import MAX_ITER, TOL, evaluate_case, latex_sci
from fisher_rao.mvn import exp_map_mvn, fisher_norm2

DIMENSIONS = (2, 5, 10, 30)
MEAN_NORMS = (0.5, 10.0)        # ||a||
COV_NORMS = (0.5, 10.0)         # ||A|| = sqrt(Tr(A^2) / 2), Fisher norm of the covariance velocity
BASE_SEED = 0
STEM = "output/dF_random_geodesics_fisher_norm"


def build_case(n: int, mean_norm: float, cov_norm: float, seed: int) -> dict:
    """
    Builds P1 = Exp_{P0}(a, A) from P0 = N(0, I_n) with prescribed Fisher norms of the mean
    and covariance parts of the initial velocity.

    A = Q diag(l) Q^T with Q Haar-distributed and l evenly spaced in [-l_max, l_max], l_max
    chosen so that ||A|| = sqrt(Tr(A^2) / 2) = cov_norm. a = ||a|| u with u uniform on the unit
    sphere, drawn independently of Q. The geodesic length is d_True^2 = ||a||^2 + ||A||^2.

    Parameters
    ----------
    n : int
        Dimension, n >= 2.
    mean_norm : float
        Norm ||a|| of the mean velocity.
    cov_norm : float
        Fisher norm ||A|| of the covariance velocity.
    seed : int
        Seed of the NumPy generator drawing Q and u.

    Returns
    -------
    dict
        Case record with the parameters, the eigenvalues of A, (a, A), d_True and (mu1, Sigma1);
        stretch = exp(l_max) is recorded for comparison with run_dF_random_geodesics.
    """
    rng = np.random.default_rng(seed)
    shape = np.linspace(-1.0, 1.0, n)
    eigenvalues = cov_norm * shape / np.sqrt(0.5 * np.sum(shape**2))
    Q = ortho_group.rvs(n, random_state=rng)
    A = Q @ np.diag(eigenvalues) @ Q.T
    direction = rng.standard_normal(n)
    a = mean_norm * direction / np.linalg.norm(direction)

    mu0, Sigma0 = np.zeros(n), np.eye(n)
    mu1, Sigma1 = exp_map_mvn(mu0, Sigma0, a, A)
    return dict(n=n, mean_norm=mean_norm, cov_norm=cov_norm, stretch=np.exp(eigenvalues[-1]), seed=seed,
                eigenvalues_A=eigenvalues, a=a, A=A, d_True=np.sqrt(fisher_norm2(Sigma0, a, A)),
                mu0=mu0, Sigma0=Sigma0, mu1=mu1, Sigma1=Sigma1)


def latex_table(results: list[dict]) -> str:
    """
    Builds the booktabs LaTeX table of the results, one block per dimension, in the format
    of the run_dF_random_geodesics table with lambda replaced by ||A||.

    Parameters
    ----------
    results : list of dict
        Result records from evaluate_case, with cov_norm added, ordered by dimension.

    Returns
    -------
    str
        LaTeX tabular environment.
    """
    lines = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
             r"$n$ & $\|a\|$ & $\|A\|$ & $d_{\mathrm{True}}$ & $\varepsilon_F$ & $\varepsilon_0$ & it. \\",
             r"\midrule"]
    for index, r in enumerate(results):
        if index > 0 and r["n"] != results[index - 1]["n"]:
            lines.append(r"\midrule")
        iterations = f"${r['n_iter']}^\\dagger$" if r["hit_max_iter"] else str(r["n_iter"])
        lines.append(f"{r['n']} & {r['mean_norm']:g} & {r['cov_norm']:g} & {r['d_True']:.2f} & "
                     f"{latex_sci(r['rel_error_dF_vs_dTrue'])} & "
                     f"{latex_sci(r['rel_error_d0_vs_dTrue'])} & {iterations} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    """
    Runs d_F (BFGS) and d_0 on random geodesics from N(0, I) over the grid
    (n, ||a||, ||A||), one seed per configuration, and saves CSV, JSON and LaTeX tables.
    """
    print("[run_dF_random_geodesics_fisher_norm] starting...")
    configurations = [(n, cov_norm, mean_norm) for n in DIMENSIONS
                      for cov_norm in COV_NORMS for mean_norm in MEAN_NORMS]

    results, cases = [], []
    for index, (n, cov_norm, mean_norm) in enumerate(configurations):
        case = build_case(n, mean_norm, cov_norm, seed=BASE_SEED + index)
        result = dict(evaluate_case(case), cov_norm=cov_norm)
        cases.append(case)
        results.append(result)
        print(f"  n={n:2d} |a|={mean_norm:4g} |A|={cov_norm:4g}  d_True={result['d_True']:7.3f}  "
              f"eps_F={result['rel_error_dF_vs_dTrue']:+.1e}  eps_0={result['rel_error_d0_vs_dTrue']:+.1e}  "
              f"it={result['n_iter']:4d}  grad={result['final_grad_inf']:.0e}  "
              f"cond(Sigma1)={result['cond_Sigma1']:.1e}  t={result['time_dF']:.2f}s", flush=True)

    with open(f"{STEM}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    settings = dict(
        P0="N(0, I_n)", dimensions=DIMENSIONS, mean_norms=MEAN_NORMS, cov_norms=COV_NORMS,
        seeds="BASE_SEED + configuration index",
        construction="A = Q diag(l) Q^T, Q Haar (scipy ortho_group), l evenly spaced in "
                     "[-l_max, l_max] with sqrt(sum(l^2) / 2) = ||A||; a = ||a|| u, u uniform "
                     "on the sphere; P1 = Exp_P0(a, A)",
        reference="d_True = Fisher length of the geodesic, d_True^2 = ||a||^2 + ||A||^2",
        optimizer="BFGS (scipy), K_0 = 0, analytic gradient", tol=TOL, max_iter=MAX_ITER,
    )
    records = [dict(result, eigenvalues_A=case["eigenvalues_A"].tolist(), a=case["a"].tolist(),
                    mu1=case["mu1"].tolist(), Sigma1=case["Sigma1"].tolist())
               for result, case in zip(results, cases)]
    with open(f"{STEM}.json", "w", encoding="utf-8") as file:
        json.dump(dict(settings=settings, results=records), file, indent=2)
    with open(f"{STEM}.tex", "w", encoding="utf-8") as file:
        file.write(latex_table(results) + "\n")
    print(f"[run_dF_random_geodesics_fisher_norm] saved {STEM}.{{csv,json,tex}}")


if __name__ == "__main__":
    main()
