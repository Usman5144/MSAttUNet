from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


PRIMARY_METRICS = [
    "dice",
    "iou",
    "hd95",
    "asd",
]


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--scores_root",
        required=True,
        help="Root containing dataset/model/seed_x/per_image_metrics.csv",
    )

    p.add_argument(
        "--dataset",
        required=True,
    )

    p.add_argument(
        "--models",
        nargs="+",
        required=True,
    )

    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
    )

    p.add_argument(
        "--reference",
        required=True,
        help="Reference model for paired tests.",
    )

    p.add_argument(
        "--subset",
        choices=[
            "all_cases",
            "lesion_positive",
        ],
        default="lesion_positive",
    )

    p.add_argument(
        "--metrics",
        nargs="+",
        default=PRIMARY_METRICS,
    )

    p.add_argument(
        "--bootstrap",
        type=int,
        default=10000,
    )

    p.add_argument(
        "--bootstrap_seed",
        type=int,
        default=2026,
    )

    p.add_argument(
        "--output",
        required=True,
    )

    return p.parse_args()


def as_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series

    return (
        series
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )


def sample_id_from_row(row):
    if "sample_id" in row and pd.notna(row["sample_id"]):
        return str(row["sample_id"])

    return Path(
        str(row["image"])
    ).name


def load_run(
    scores_root,
    dataset,
    model,
    seed,
    subset,
):
    path = (
        scores_root
        / dataset
        / model
        / f"seed_{seed}"
        / "per_image_metrics.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing score file:\n{path}"
        )

    df = pd.read_csv(path)

    if "gt_positive" not in df.columns:
        raise ValueError(
            f"{path} has no gt_positive column."
        )

    df["gt_positive"] = as_bool(
        df["gt_positive"]
    )

    if subset == "lesion_positive":
        df = df[
            df["gt_positive"]
        ].copy()

    df["sample_id"] = df.apply(
        sample_id_from_row,
        axis=1,
    )

    if df["sample_id"].duplicated().any():
        duplicates = df.loc[
            df["sample_id"].duplicated(),
            "sample_id"
        ].tolist()

        raise ValueError(
            f"Duplicate sample IDs in {path}: "
            f"{duplicates[:5]}"
        )

    df = df.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    return df, path


def validate_alignment(runs):
    """
    Ensure every model/seed contains exactly the same test samples.
    """
    reference_key = next(iter(runs))
    reference_ids = runs[
        reference_key
    ]["sample_id"].tolist()

    for key, df in runs.items():
        ids = df["sample_id"].tolist()

        if ids != reference_ids:
            ref_set = set(reference_ids)
            cur_set = set(ids)

            missing = sorted(
                ref_set - cur_set
            )[:5]

            extra = sorted(
                cur_set - ref_set
            )[:5]

            raise ValueError(
                "\nSample alignment failure.\n"
                f"Reference run: {reference_key}\n"
                f"Problem run:   {key}\n"
                f"Missing examples: {missing}\n"
                f"Extra examples:   {extra}\n"
            )

    print(
        "Cross-run sample identity/order: VERIFIED"
    )


def safe_mean(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    return float(
        values.mean()
    )


def hierarchical_bootstrap_ci(
    arrays_by_seed,
    n_bootstrap,
    rng,
):
    """
    Two-level bootstrap:
      1. sample training seeds with replacement
      2. within each selected seed, sample test images with replacement

    Returns a 95% percentile CI for the overall mean.
    """
    seed_keys = list(
        arrays_by_seed.keys()
    )

    if len(seed_keys) == 0:
        return np.nan, np.nan

    boot_values = []

    for _ in range(n_bootstrap):
        sampled_seeds = rng.choice(
            seed_keys,
            size=len(seed_keys),
            replace=True,
        )

        seed_means = []

        for seed in sampled_seeds:
            arr = np.asarray(
                arrays_by_seed[seed],
                dtype=np.float64,
            )

            arr = arr[
                np.isfinite(arr)
            ]

            if len(arr) == 0:
                continue

            sampled_images = rng.choice(
                arr,
                size=len(arr),
                replace=True,
            )

            seed_means.append(
                sampled_images.mean()
            )

        if seed_means:
            boot_values.append(
                np.mean(seed_means)
            )

    if not boot_values:
        return np.nan, np.nan

    low, high = np.percentile(
        boot_values,
        [2.5, 97.5],
    )

    return float(low), float(high)


def holm_adjust(p_values):
    """
    Holm-Bonferroni correction.
    """
    p_values = np.asarray(
        p_values,
        dtype=np.float64,
    )

    m = len(p_values)

    if m == 0:
        return np.asarray([])

    order = np.argsort(
        p_values
    )

    adjusted_sorted = np.empty(
        m,
        dtype=np.float64,
    )

    running_max = 0.0

    for rank, idx in enumerate(order):
        adjusted = (
            (m - rank)
            * p_values[idx]
        )

        adjusted = min(
            adjusted,
            1.0,
        )

        running_max = max(
            running_max,
            adjusted,
        )

        adjusted_sorted[rank] = (
            running_max
        )

    adjusted = np.empty(
        m,
        dtype=np.float64,
    )

    for rank, idx in enumerate(order):
        adjusted[idx] = (
            adjusted_sorted[rank]
        )

    return adjusted


def paired_wilcoxon(
    model_runs,
    reference_runs,
    metric,
    seeds,
):
    """
    Average each test image over the shared seeds first,
    then perform a paired Wilcoxon test across matched images.

    This prevents treating repeated seed predictions for the same
    image as independent observations.
    """
    model_frames = []
    ref_frames = []

    for seed in seeds:
        m = model_runs[seed][
            ["sample_id", metric]
        ].copy()

        r = reference_runs[seed][
            ["sample_id", metric]
        ].copy()

        m = m.rename(
            columns={
                metric: f"value_{seed}"
            }
        )

        r = r.rename(
            columns={
                metric: f"value_{seed}"
            }
        )

        model_frames.append(m)
        ref_frames.append(r)

    def merge_seed_frames(frames):
        out = frames[0]

        for f in frames[1:]:
            out = out.merge(
                f,
                on="sample_id",
                how="inner",
                validate="one_to_one",
            )

        value_cols = [
            c for c in out.columns
            if c.startswith("value_")
        ]

        out["seed_mean"] = (
            out[value_cols]
            .mean(
                axis=1,
                skipna=True,
            )
        )

        return out[
            ["sample_id", "seed_mean"]
        ]

    m = merge_seed_frames(
        model_frames
    ).rename(
        columns={
            "seed_mean": "model"
        }
    )

    r = merge_seed_frames(
        ref_frames
    ).rename(
        columns={
            "seed_mean": "reference"
        }
    )

    paired = m.merge(
        r,
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )

    paired = paired[
        np.isfinite(paired["model"])
        & np.isfinite(paired["reference"])
    ].copy()

    if len(paired) == 0:
        return {
            "n_pairs": 0,
            "statistic": np.nan,
            "p_raw": np.nan,
            "mean_difference": np.nan,
            "median_difference": np.nan,
        }

    differences = (
        paired["model"].to_numpy()
        - paired["reference"].to_numpy()
    )

    if np.allclose(
        differences,
        0.0,
    ):
        statistic = 0.0
        p_value = 1.0
    else:
        result = wilcoxon(
            paired["model"],
            paired["reference"],
            alternative="two-sided",
            zero_method="wilcox",
        )

        statistic = float(
            result.statistic
        )

        p_value = float(
            result.pvalue
        )

    return {
        "n_pairs": int(
            len(paired)
        ),
        "statistic": statistic,
        "p_raw": p_value,
        "mean_difference": float(
            differences.mean()
        ),
        "median_difference": float(
            np.median(differences)
        ),
    }


def main():
    args = parse_args()

    scores_root = Path(
        args.scores_root
    ).expanduser().resolve()

    output = Path(
        args.output
    ).expanduser().resolve()

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.reference not in args.models:
        raise ValueError(
            "--reference must also appear in --models"
        )

    print("=" * 72)
    print("MULTI-SEED STATISTICAL ANALYSIS")
    print("=" * 72)
    print("Dataset:", args.dataset)
    print("Subset:", args.subset)
    print("Models:", ", ".join(args.models))
    print("Seeds:", args.seeds)
    print("Reference:", args.reference)
    print("Metrics:", args.metrics)
    print("Bootstrap repetitions:", args.bootstrap)

    # --------------------------------------------------------
    # Load every requested run
    # --------------------------------------------------------
    runs = {}
    source_files = []

    for model in args.models:
        for seed in args.seeds:
            df, path = load_run(
                scores_root,
                args.dataset,
                model,
                seed,
                args.subset,
            )

            runs[
                (model, seed)
            ] = df

            source_files.append(
                str(path)
            )

    validate_alignment(
        runs
    )

    for metric in args.metrics:
        for key, df in runs.items():
            if metric not in df.columns:
                raise ValueError(
                    f"Metric '{metric}' missing in run {key}"
                )

    # --------------------------------------------------------
    # Seed-level metrics
    # --------------------------------------------------------
    seed_rows = []

    for model in args.models:
        for seed in args.seeds:
            df = runs[
                (model, seed)
            ]

            row = {
                "dataset": args.dataset,
                "subset": args.subset,
                "model": model,
                "seed": seed,
                "n_images": int(
                    len(df)
                ),
            }

            for metric in args.metrics:
                row[metric] = safe_mean(
                    df[metric]
                )

            seed_rows.append(
                row
            )

    seed_df = pd.DataFrame(
        seed_rows
    )

    seed_df.to_csv(
        output / "seed_level_metrics.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Mean ± SD across seeds + hierarchical bootstrap CI
    # --------------------------------------------------------
    rng = np.random.default_rng(
        args.bootstrap_seed
    )

    summary_rows = []

    for model in args.models:
        model_seed_df = seed_df[
            seed_df["model"] == model
        ]

        for metric in args.metrics:
            seed_values = (
                model_seed_df[metric]
                .to_numpy(
                    dtype=np.float64
                )
            )

            finite_seed_values = (
                seed_values[
                    np.isfinite(
                        seed_values
                    )
                ]
            )

            mean = (
                float(
                    finite_seed_values.mean()
                )
                if len(finite_seed_values)
                else np.nan
            )

            sd = (
                float(
                    finite_seed_values.std(
                        ddof=1
                    )
                )
                if len(finite_seed_values) > 1
                else np.nan
            )

            arrays_by_seed = {
                seed: runs[
                    (model, seed)
                ][metric].to_numpy(
                    dtype=np.float64
                )
                for seed in args.seeds
            }

            ci_low, ci_high = (
                hierarchical_bootstrap_ci(
                    arrays_by_seed,
                    args.bootstrap,
                    rng,
                )
            )

            summary_rows.append({
                "dataset": args.dataset,
                "subset": args.subset,
                "model": model,
                "metric": metric,
                "n_seeds": int(
                    len(finite_seed_values)
                ),
                "mean": mean,
                "sd": sd,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        output / "model_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Paired Wilcoxon against reference model
    # --------------------------------------------------------
    reference_runs = {
        seed: runs[
            (args.reference, seed)
        ]
        for seed in args.seeds
    }

    test_rows = []

    for metric in args.metrics:
        metric_rows = []

        for model in args.models:
            if model == args.reference:
                continue

            model_runs = {
                seed: runs[
                    (model, seed)
                ]
                for seed in args.seeds
            }

            result = paired_wilcoxon(
                model_runs,
                reference_runs,
                metric,
                args.seeds,
            )

            direction = (
                "higher_is_better"
                if metric in {
                    "dice",
                    "iou",
                    "precision",
                    "recall",
                    "f1",
                    "specificity",
                    "accuracy",
                }
                else "lower_is_better"
            )

            metric_rows.append({
                "dataset": args.dataset,
                "subset": args.subset,
                "metric": metric,
                "model": model,
                "reference": args.reference,
                "direction": direction,
                **result,
            })

        # Holm correction is applied across baseline-vs-reference
        # comparisons within each metric.
        valid_indices = [
            i for i, row in enumerate(
                metric_rows
            )
            if np.isfinite(
                row["p_raw"]
            )
        ]

        if valid_indices:
            raw_p = [
                metric_rows[i]["p_raw"]
                for i in valid_indices
            ]

            corrected = holm_adjust(
                raw_p
            )

            for i, p_adj in zip(
                valid_indices,
                corrected,
            ):
                metric_rows[i][
                    "p_holm"
                ] = float(
                    p_adj
                )

        for row in metric_rows:
            row.setdefault(
                "p_holm",
                np.nan,
            )

        test_rows.extend(
            metric_rows
        )

    tests_df = pd.DataFrame(
        test_rows
    )

    tests_df.to_csv(
        output / "paired_tests.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Analysis manifest
    # --------------------------------------------------------
    manifest = {
        "dataset": args.dataset,
        "subset": args.subset,
        "models": args.models,
        "seeds": args.seeds,
        "reference": args.reference,
        "metrics": args.metrics,
        "bootstrap_repetitions": args.bootstrap,
        "bootstrap_seed": args.bootstrap_seed,
        "ci_method":
            "hierarchical percentile bootstrap: seeds then images",
        "paired_test":
            "two-sided Wilcoxon signed-rank on per-image values averaged across shared seeds",
        "multiple_testing":
            "Holm correction across baseline-vs-reference comparisons separately within each metric",
        "source_files": source_files,
    }

    with open(
        output / "analysis_manifest.json",
        "w",
    ) as f:
        json.dump(
            manifest,
            f,
            indent=2,
        )

    print("\nFILES CREATED")
    print("  seed_level_metrics.csv")
    print("  model_summary.csv")
    print("  paired_tests.csv")
    print("  analysis_manifest.json")

    print("\nANALYSIS SUCCESSFUL")
    print("Output:", output)


if __name__ == "__main__":
    main()
