"""Reproduce the 2,000-series control and verify a completed synthetic run."""
import argparse
import hashlib
from pathlib import Path
import json

import numpy as np
import pandas as pd


def trend_control():
    """Keep the original order of random draws from the exploratory experiment."""
    rng = np.random.default_rng(42)
    n, period, context = 2000, 96, 336
    t = np.arange(-context, period) / period
    phase = rng.uniform(0, 2*np.pi, (n, 1))
    common = 3*np.sin(2*np.pi*t + phase) + rng.normal(size=(n, len(t)))
    rows = []
    for rate in [0., 0.5, 1., 2.]:
        data = common + rate*t
        x, target = data[:, :context], data[:, context:]
        previous = x[:, -period:]
        differences = x[:, period:] - x[:, :-period]
        predictions = {
            "seasonal_naive": previous,
            "three_days": x[:, -3*period:].reshape(n, 3, period).mean(axis=1),
            "mean_correction": previous + differences.mean(axis=1, keepdims=True),
        }
        acf = np.corrcoef(differences[:, period:].ravel(), differences[:, :-period].ravel())[0, 1]
        rows.append({"rate": rate, "acf96_pooled": acf,
                     **{k: np.mean((v-target)**2) for k, v in predictions.items()}})
    return pd.DataFrame(rows)


def verify_run(run):
    meta = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    scores = pd.read_csv(run / "metrics.csv")
    if meta["status"] != "completed" or not all("synthetic" in d for d in meta["datasets"]):
        raise ValueError("Provide a complete synthetic experiment")
    expected = {(d["name"], h, m["id"], seed) for d in cfg["datasets"] for h in cfg["horizons"]
                for m in cfg["models"] for seed in m.get("seeds", [0])}
    keys = ["dataset", "horizon", "model", "seed"]
    if len(scores) != len(expected) or set(map(tuple, scores[keys].values)) != expected:
        raise ValueError("Incomplete or duplicate tasks")
    checks = ["origins_sha256", "dataset_sha256", "channels_signature", "n_values"]
    if scores.groupby(["dataset", "horizon"])[checks].nunique().ne(1).any().any():
        raise ValueError("Incompatible windows or channels")

    rows, controls = [], []
    for spec in meta["datasets"]:
        name = spec["name"]
        input_path = run / "inputs" / f"{name}.npy"
        if hashlib.sha256(input_path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"Different input data for {name}")
        x = np.load(input_path)
        with np.load(run / "inputs" / f"{name}.npz") as parts:
            np.testing.assert_allclose(sum(parts.values()), x)
        if spec.get("channels") is not None:
            x = x[:, spec["channels"]]
        evaluated = set()
        for task in scores[scores.dataset == name].itertuples():
            directory = run / f"{name}-{task.model}-H{task.horizon}-s{task.seed}"
            df = pd.read_parquet(directory / "predictions.parquet")
            with np.load(directory / "origins.npz") as origins:
                test = origins["test"]
                digest = hashlib.sha256(origins["validation"].tobytes() + test.tobytes()).hexdigest()
                if digest != task.origins_sha256 or spec["sha256"] != task.dataset_sha256:
                    raise ValueError(f"Unexpected input or origin hash for {directory.name}")
            n = task.horizon
            expected_index = pd.MultiIndex.from_product([test, spec["channel_names"], range(1, n+1)])
            if not pd.MultiIndex.from_frame(df[["origin", "channel", "lead"]]).equals(expected_index):
                raise ValueError(f"Prediction order or coverage differs in {directory.name}")
            period = spec["seasonality"]
            if n not in evaluated and n <= period and task.context >= 3*period:
                evaluated.add(n)
                past = x[test[:, None] + np.arange(-task.context, 0)]
                target = x[test[:, None] + np.arange(n)]
                previous = past[:, -period:][:, :n]
                three_days = past[:, -3*period:].reshape(len(test), 3, period, -1).mean(1)[:, :n]
                adjustment = (past[:, period:] - past[:, :-period]).mean(1, keepdims=True)
                controls.append(dict(dataset=name, horizon=n,
                                     seasonal_naive=np.mean((previous-target)**2),
                                     three_days=np.mean((three_days-target)**2),
                                     mean_correction=np.mean((previous+adjustment-target)**2)))
            index = df.origin.to_numpy() + df.lead.to_numpy() - 1
            ch = pd.Index(spec["channel_names"]).get_indexer(df.channel.astype(str))
            if (ch < 0).any() or df.duplicated(["origin", "channel", "lead"]).any():
                raise ValueError("Invalid prediction index")
            if len(df) != task.n_values or df.origin.min() < spec["val_end"] or index.max() >= spec["test_end"]:
                raise ValueError("Unexpected test targets")
            np.testing.assert_allclose(df.y, x[index, ch], atol=1e-5, rtol=1e-5)
            if "correction" in df:
                np.testing.assert_allclose(df.prediction, df.base_prediction + df.correction, atol=1e-5)
            df["loss"] = (df.prediction - df.y)**2
            np.testing.assert_allclose(df.loss.mean(), task.mse_raw, atol=1e-10)
            np.testing.assert_allclose(np.abs(df.prediction - df.y).mean(), task.mae_raw, atol=1e-10)
            rows.extend(dict(dataset=name, horizon=task.horizon, model=task.model, seed=task.seed,
                             replicate=channel, mse_raw=mse) for channel, mse in df.groupby("channel").loss.mean().items())
    return meta, scores, pd.DataFrame(rows), pd.DataFrame(controls)


def plot_scores(pivot, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    labels = {"white": "Белый шум", "linear": "Тренд", "sine": "Синусоида",
              "linear_noise": "Тренд + шум", "sine_noise": "Сезонность + шум",
              "linear_sine": "Тренд + сезонность", "linear_sine_noise": "Тренд + сезонность + шум",
              "ar1": "AR(1)", "linear_sine_ar_noise": "Тренд + сезонность + AR + шум",
              "daily_weekly": "Два периода + тренд + шум"}
    models = {"arima": "ARIMA", "seasonal_naive": "Повтор\nсуток", "dlinear": "DLinear",
              "timesfm3": "TimesFM 3", "chronos2": "Chronos-2", "arima_chronos2": "ARIMA\n+ Chronos",
              "arima_timesfm3": "ARIMA\n+ TimesFM", "seasonal_timesfm3": "Сутки\n+ TimesFM",
              "seasonal_chronos2": "Сутки\n+ Chronos"}
    horizons = pivot.index.unique("horizon")
    fig, axes = plt.subplots(len(horizons), figsize=(15, 5*len(horizons)+1.2), squeeze=False)
    fig.subplots_adjust(left=.195, right=.985, bottom=.08, top=.855, hspace=.46)
    fig.text(.02, .95, "Синтетические ряды    /    Ошибка прогноза", size=21, weight="bold", color="#17374b")
    fig.text(.02, .911, "MSE в исходных единицах. Тёмный цвет отмечает минимум строки, светлый — отклонение до 5% от него.", size=12)
    for ax, horizon in zip(axes[:, 0], horizons):
        table = pivot.xs(horizon, level="horizon")
        values = table.to_numpy()
        best = values.min(1, keepdims=True)
        ranks = (values <= 1.05 * best + 1e-10).astype(int) + (values <= best + 1e-10)
        ax.imshow(ranks, aspect="auto", vmin=0, vmax=2, cmap=ListedColormap(["#f1f5f8", "#bde6de", "#08665f"]))
        ax.set_xticks(range(len(table.columns)), [models.get(m, m) for m in table.columns])
        ax.set_yticks(range(len(table)), [labels.get(s, s) for s in table.index])
        ax.set_title(f"H = {horizon}", x=-.13, y=1.025, color="#08665f", weight="bold", fontsize=15)
        ax.tick_params(length=0, top=True, labeltop=True, labelbottom=False, pad=7)
        ax.set_xticks(np.arange(len(table.columns)+1)-.5, minor=True)
        ax.set_yticks(np.arange(len(table)+1)-.5, minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.spines[:].set_visible(False)
        for (i, j), v in np.ndenumerate(values):
            text = "≈ 0" if v < 1e-10 else f"{v:.4g}"
            ax.text(j, i, text, ha="center", va="center", color="white" if ranks[i,j] == 2 else "#19354b")
    fig.text(.02, .025, "≈ 0 означает MSE < 10⁻¹⁰. Сутки — повтор предыдущих суток. В гибридах используются Chronos-2 и TimesFM 3.", size=11)
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)


def summarize(run, out):
    meta, scores, replicates, controls = verify_run(run)
    if not controls.empty:
        controls.to_csv(out / "simple_controls.csv", index=False)
    replicates.to_csv(out / "replicates.csv", index=False)
    fields = ["dataset", "horizon", "model", "seed", "mse_raw", "mae_raw", "mse", "mae",
              "coverage_80", "width_80", "arima_nonconverged_fits"]
    scores.reindex(columns=fields).to_csv(out / "metrics.csv", index=False)
    cfg = meta["config"]
    pivot = scores.pivot_table(index=["dataset", "horizon"], columns="model", values="mse_raw")
    pivot = pivot.reindex(index=pd.MultiIndex.from_product(
        [[d["name"] for d in cfg["datasets"]], cfg["horizons"]], names=pivot.index.names),
        columns=[m["id"] for m in cfg["models"]])
    pivot.assign(best=pivot.apply(lambda s: " | ".join(s.index[s <= s.min()+1e-10]), axis=1)).to_csv(
        out / "mse_raw.csv")
    plot_scores(pivot, out)
    gains = []
    for model in cfg["models"]:
        if model["type"] != "hybrid":
            continue
        hybrid, base, fm = [pivot[model[k]] for k in ("id", "base", "residual")]
        gains.append(pd.DataFrame({"hybrid": model["id"], "base": model["base"], "fm": model["residual"],
                                   "gain_base": base-hybrid, "gain_fm": fm-hybrid,
                                   "beats_both": (hybrid + 1e-10 < base) & (hybrid + 1e-10 < fm)}))
    if gains:
        pd.concat(gains).to_csv(out / "hybrid_gains.csv")
    return pivot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    control = trend_control()
    print(control.to_string(index=False))
    control.to_csv(args.out / "trend_control.csv", index=False)
    if args.run:
        print(summarize(args.run, args.out).to_string(float_format=lambda n: f"{n:.5g}"))


if __name__ == "__main__":
    main()
