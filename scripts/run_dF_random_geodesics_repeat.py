import csv
import json

import numpy as np

from scripts.run_dF_random_geodesics import MAX_ITER, TOL, build_case, evaluate_case, latex_sci

# Rows (n, ||a||, lambda) of the run_dF_random_geodesics table, each repeated over N_TRIALS draws.
CONFIGURATIONS = ((30, 10.0, 30.0), (30, 0.5, 30.0))
N_TRIALS = 100
SEEDS = range(N_TRIALS)
OUT_DIR = "output"


def summarize(values: np.ndarray) -> dict:
    """
    Computes summary statistics of a sample of signed relative errors.

    Parameters
    ----------
    values : ndarray
        Signed relative errors, shape (N_TRIALS,).

    Returns
    -------
    dict
        Mean, standard deviation, mean of the absolute value, median and maximum of the
        absolute value, and minimum and maximum of the signed values.
    """
    magnitudes = np.abs(values)
    return dict(mean=values.mean(), std=values.std(ddof=1), mean_abs=magnitudes.mean(),
                median_abs=np.median(magnitudes), max_abs=magnitudes.max(),
                min=values.min(), max=values.max())


def run_configuration(n: int, mean_norm: float, stretch: float) -> dict:
    """
    Repeats one (n, ||a||, lambda) configuration over N_TRIALS seeds, saves the per-seed
    results as CSV and returns the summary of the relative errors with respect to d_True.

    Parameters
    ----------
    n : int
        Dimension.
    mean_norm : float
        Norm of the mean velocity a.
    stretch : float
        lambda, spectral stretch of exp(A).

    Returns
    -------
    dict
        Summary: parameters, mean d_True, statistics of eps_F and eps_0, iteration counts.
    """
    print(f"[run_dF_random_geodesics_repeat] n={n} |a|={mean_norm:g} lambda={stretch:g}, "
          f"{N_TRIALS} seeds", flush=True)
    results = [evaluate_case(build_case(n, mean_norm, stretch, seed)) for seed in SEEDS]

    stem = f"{OUT_DIR}/dF_random_geodesics_repeat_n{n}_a{mean_norm:g}_l{stretch:g}"
    with open(f"{stem}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    column = lambda key: np.array([r[key] for r in results])
    eps_F, eps_0, n_iter = column("rel_error_dF_vs_dTrue"), column("rel_error_d0_vs_dTrue"), column("n_iter")
    return dict(
        n=n, mean_norm=mean_norm, stretch=stretch, seeds=f"0..{N_TRIALS - 1}",
        d_True_mean=column("d_True").mean(), eps_F=summarize(eps_F), eps_0=summarize(eps_0),
        n_iter=dict(mean=n_iter.mean(), min=int(n_iter.min()), max=int(n_iter.max())),
        n_hit_max_iter=int(column("hit_max_iter").sum()),
    )


def latex_table(summaries: list[dict]) -> str:
    """
    Builds the booktabs LaTeX table of the results averaged over N_TRIALS seeds, in the
    format of the run_dF_random_geodesics table.

    eps_F and eps_0 are the means of |eps| over the seeds (the signed mean of eps_F cancels
    out since its sign is random; eps_0 > 0 on every seed). d_True does not depend on the
    seed for this construction, and it. is the mean BFGS iteration count.

    Parameters
    ----------
    summaries : list of dict
        Summaries from run_configuration.

    Returns
    -------
    str
        LaTeX tabular environment.
    """
    lines = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
             r"$n$ & $\|a\|$ & $\lambda$ & $d_{\mathrm{True}}$ & $\varepsilon_F$ & $\varepsilon_0$ & it. \\",
             r"\midrule"]
    for s in summaries:
        lines.append(f"{s['n']} & {s['mean_norm']:g} & {s['stretch']:g} & {s['d_True_mean']:.2f} & "
                     f"{latex_sci(s['eps_F']['mean_abs'])} & {latex_sci(s['eps_0']['mean_abs'])} & "
                     f"{s['n_iter']['mean']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    """
    Runs every configuration of CONFIGURATIONS over N_TRIALS seeds and saves one CSV per
    configuration, a JSON summary and a LaTeX table.
    """
    summaries = []
    for n, mean_norm, stretch in CONFIGURATIONS:
        s = run_configuration(n, mean_norm, stretch)
        summaries.append(s)
        for name in ("eps_F", "eps_0"):
            stats = s[name]
            print(f"  {name}: mean={stats['mean']:+.2e} std={stats['std']:.2e} "
                  f"mean|.|={stats['mean_abs']:.2e} max|.|={stats['max_abs']:.2e} "
                  f"range=[{stats['min']:+.2e}, {stats['max']:+.2e}]")
        print(f"  d_True mean={s['d_True_mean']:.3f}, iterations {s['n_iter']}, "
              f"hit max_iter: {s['n_hit_max_iter']}", flush=True)

    settings = dict(construction="build_case of run_dF_random_geodesics",
                    optimizer="BFGS (scipy), K_0 = 0, analytic gradient", tol=TOL, max_iter=MAX_ITER,
                    reference="d_True = Fisher length of the generated geodesic", n_trials=N_TRIALS)
    with open(f"{OUT_DIR}/dF_random_geodesics_repeat.json", "w", encoding="utf-8") as file:
        json.dump(dict(settings=settings, summaries=summaries), file, indent=2)
    with open(f"{OUT_DIR}/dF_random_geodesics_repeat.tex", "w", encoding="utf-8") as file:
        file.write(latex_table(summaries) + "\n")
    print("[run_dF_random_geodesics_repeat] saved output/dF_random_geodesics_repeat.{json,tex}")


if __name__ == "__main__":
    main()
