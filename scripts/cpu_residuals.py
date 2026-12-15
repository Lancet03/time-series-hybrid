"""CPU pilot. Run from repository root with the project Python."""
from pathlib import Path

import numpy as np
import pandas as pd

from tshybrid.residual_analysis import END, SCENARIOS, analyze_series, split_bounds
from tshybrid.synthetic import generate

TRAIN, VAL = split_bounds(END)
OUT = Path("outputs/cpu-residuals")
REPORT = Path("reports/cpu_residuals")


def study(y, key):
    arrays, rows = analyze_series(y)
    for row in rows:
        yield {**key, **row}
    np.savez_compressed(OUT / "{scenario}_{seed}_{rep}.npz".format(**key), **arrays)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    rows = []
    for scenario, params in SCENARIOS.items():
        for seed in (42, 137, 2026):
            data, _ = generate(length=END, replicates=4, seed=seed, **params)
            for rep, y in enumerate(data.T):
                rows.extend(study(y, dict(scenario=scenario, seed=seed, rep=rep)))
        print(scenario, flush=True)
    df = pd.DataFrame(rows)
    assert np.isfinite(df.select_dtypes("number")).all().all()
    df.to_csv(REPORT / "replicates.csv", index=False)
    df["win"] = df.corrected < df.baseline
    df["best"] = df.win & (df.corrected < df.direct)
    df["adf_reject"] = df.adf_p < .05
    df["kpss_reject"] = df.kpss_p < .05
    summary = df.groupby(["scenario", "base", "horizon"], sort=False).agg(
        {**{k: "mean" for k in ("baseline", "corrected", "direct", "baseline_mae", "corrected_mae",
                                 "direct_mae", "variance", "acf1", "acf48", "acf96")},
         **{k: "sum" for k in ("win", "best", "adf_reject", "kpss_reject")}})
    summary["gain_pct"] = 100*(1-summary.corrected/summary.baseline)
    summary.to_csv(REPORT / "summary.csv", float_format="%.6g")


if __name__ == "__main__":
    main()
