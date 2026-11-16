
"""
Stability checks for weekly retail demand forecasting.

Run from the project root:
    .\\.venv\\Scripts\\python.exe src\\analyze_stability.py

Faster option (skips Random Forest seed testing):
    .\\.venv\\Scripts\\python.exe src\\analyze_stability.py --skip-seeds

Requires:
    reports/forecast_predictions.csv
    data/processed/ml_all.csv
    data/processed/ml_adjusted.csv
    data/processed/ml_excl_dup.csv

Outputs:
    reports/stability_paired.csv
    reports/stability_by_period.csv
    reports/stability_seeds.csv

Part 1: Paired weekly error comparisons using a 4-week
        moving-block bootstrap confidence interval.
Part 2: MAE by period (Jan-Apr, May-Aug, Sep-Nov).
Part 3: Random Forest stability across five random seeds.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PRED = REPORTS / "forecast_predictions.csv"

N_BOOT = 5000
BLOCK = 4
N_SEEDS = 5

MODELS = [
    "prev_week",
    "moving_avg_4",
    "same_week_last_year",
    "linear_regression",
    "random_forest",
]


def load():
    """Load forecast predictions and calculate weekly absolute errors."""

    pred = pd.read_csv(PRED, parse_dates=["week_start"])

    variants = list(pred["variant"].unique())
    err = {}
    weeks = None

    for v in variants:
        d = pred[pred["variant"] == v].sort_values("week_start")

        if weeks is None:
            weeks = d["week_start"].reset_index(drop=True)
        else:
            assert np.array_equal(
                weeks.to_numpy(),
                d["week_start"].to_numpy()
            ), "Forecast weeks differ across variants."

        for m in MODELS:
            err[(v, m)] = (
                d["actual"] - d[m]
            ).abs().to_numpy()

    return err, weeks, variants


def block_ci(d: np.ndarray, rng) -> tuple:
    """Calculate a 95% moving-block bootstrap interval."""

    n = len(d)
    n_blocks = int(np.ceil(n / BLOCK))

    starts = rng.integers(
        0,
        n - BLOCK + 1,
        size=(N_BOOT, n_blocks),
    )

    idx = (
        starts[:, :, None] + np.arange(BLOCK)
    ).reshape(N_BOOT, -1)[:, :n]

    lo, hi = np.percentile(
        d[idx].mean(axis=1),
        [2.5, 97.5],
    )

    return float(lo), float(hi)


def paired_comparisons(err) -> None:
    """Compare forecast methods using paired weekly errors."""

    print(
        "\nPART 1 - PAIRED COMPARISONS"
        "\nPositive gain means the challenger performed better."
    )

    comps = [
        (
            "RF adjusted vs 4-week average",
            ("adjusted", "random_forest"),
            ("adjusted", "moving_avg_4"),
        ),
        (
            "RF adjusted vs RF all",
            ("adjusted", "random_forest"),
            ("all", "random_forest"),
        ),
        (
            "RF adjusted vs LR adjusted",
            ("adjusted", "random_forest"),
            ("adjusted", "linear_regression"),
        ),
        (
            "RF adjusted vs seasonal (adj.)",
            ("adjusted", "random_forest"),
            ("adjusted", "same_week_last_year"),
        ),
        (
            "RF adjusted vs previous week",
            ("adjusted", "random_forest"),
            ("adjusted", "prev_week"),
        ),
        (
            "LR excl_dup vs 4-week average",
            ("excl_dup", "linear_regression"),
            ("excl_dup", "moving_avg_4"),
        ),
    ]

    rng = np.random.default_rng(7)
    rows = []

    for name, challenger, reference in comps:
        d = err[reference] - err[challenger]

        lo, hi = block_ci(d, rng)

        rows.append({
            "comparison": name,
            "mean_gain_units": round(float(d.mean())),
            "ci95_low": round(lo),
            "ci95_high": round(hi),
            "median_gain": round(float(np.median(d))),
            "challenger_wins_%": round(
                float((d > 0).mean()) * 100, 1
            ),
            "interval_excludes_0": bool(lo > 0 or hi < 0),
        })

    out = pd.DataFrame(rows)

    # NEW: Save results for the dashboard.
    output_path = REPORTS / "stability_paired.csv"
    out.to_csv(output_path, index=False)

    print(out.to_string(index=False))
    print(
        "\nAn interval including zero means the observed "
        "difference is not clearly distinguishable from zero "
        "under this bootstrap method."
    )
    print(f"Saved: {output_path.relative_to(ROOT)}")


def by_period(err, weeks, variants) -> None:
    """Calculate forecast MAE for different periods of 2011."""

    print("\nPART 2 - MAE BY PERIOD")

    seg = pd.cut(
        weeks.dt.month,
        bins=[0, 4, 8, 12],
        labels=["Jan-Apr", "May-Aug", "Sep-Nov"],
    ).astype(str).to_numpy()

    print(
        "Weeks per period:",
        pd.Series(seg).value_counts().sort_index().to_dict(),
    )

    rows = []

    for v in variants:
        for m in MODELS:
            e = pd.DataFrame({
                "e": err[(v, m)],
                "seg": seg,
            })

            row = {
                "variant": v,
                "model": m,
            }

            row.update(
                e.groupby("seg")["e"]
                .mean()
                .round()
                .astype(int)
                .to_dict()
            )

            row["overall"] = round(float(e["e"].mean()))
            rows.append(row)

    out = pd.DataFrame(rows)

    # NEW: Save results for the dashboard.
    output_path = REPORTS / "stability_by_period.csv"
    out.to_csv(output_path, index=False)

    print(out.to_string(index=False))
    print(f"Saved: {output_path.relative_to(ROOT)}")


def seed_robustness() -> None:
    """Evaluate Random Forest across five different random seeds."""

    print(
        "\nPART 3 - RANDOM FOREST ACROSS SEEDS"
        "\nThis may take a few minutes."
    )

    # evaluate_forecasting.py is in the same src folder.
    import evaluate_forecasting as ev

    results = {v: [] for v in ev.VARIANTS}

    for k in range(N_SEEDS):
        ev.SEED = 100 + k

        for v in ev.VARIANTS:
            path = ev.PROC / f"ml_{v}.csv"

            df = pd.read_csv(
                path,
                parse_dates=["week_start"],
            )

            predictions = ev.walk_forward(df)

            score = ev.mae(
                predictions["actual"].to_numpy(),
                predictions["random_forest"].to_numpy(),
            )

            results[v].append(score)

        print(f"  seed {100 + k} done")

    rows = []

    for v, scores in results.items():
        rows.append({
            "variant": v,
            "mean_MAE": round(float(np.mean(scores))),
            "std": round(float(np.std(scores))),
            "min": round(float(min(scores))),
            "max": round(float(max(scores))),
        })

    out = pd.DataFrame(rows)

    # NEW: Save results for the dashboard.
    output_path = REPORTS / "stability_seeds.csv"
    out.to_csv(output_path, index=False)

    print(out.to_string(index=False))

    wins = sum(
        a < b
        for a, b in zip(
            results["adjusted"],
            results["all"],
        )
    )

    print(
        f"\nSeeds where RF adjusted beat RF all: "
        f"{wins} of {N_SEEDS}"
    )

    print(f"Saved: {output_path.relative_to(ROOT)}")


def main() -> None:
    """Run all stability checks and save their results."""

    REPORTS.mkdir(parents=True, exist_ok=True)

    err, weeks, variants = load()

    paired_comparisons(err)
    by_period(err, weeks, variants)

    if "--skip-seeds" not in sys.argv:
        seed_robustness()
    else:
        print(
            "\nSeed robustness skipped. "
            "Run without --skip-seeds to generate stability_seeds.csv."
        )

    print("\nStability analysis completed.")


if __name__ == "__main__":
    main()
