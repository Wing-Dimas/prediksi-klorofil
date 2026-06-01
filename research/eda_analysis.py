import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.feature_extraction import FEATURE_COLUMNS
from research.train_rf import DEFAULT_TARGET, build_combined_dataset, get_feature_columns


def ensure_output_dir(output_dir):
    os.makedirs(output_dir, exist_ok=True)


def load_combined_dataset(basah_csv, kering_csv):
    basah_df = pd.read_csv(basah_csv)
    kering_df = pd.read_csv(kering_csv)
    combined = build_combined_dataset(
        basah_df=basah_df,
        kering_df=kering_df,
    )
    return basah_df, kering_df, combined


def save_dataset_summary(basah_df, kering_df, combined, output_dir):
    summary = pd.DataFrame(
        [
            {
                "dataset": "basah_raw",
                "rows": len(basah_df),
                "columns": len(basah_df.columns),
                "unique_samples": basah_df["Sampel"].nunique() if "Sampel" in basah_df else np.nan,
            },
            {
                "dataset": "kering_raw",
                "rows": len(kering_df),
                "columns": len(kering_df.columns),
                "unique_samples": kering_df["Sampel"].nunique() if "Sampel" in kering_df else np.nan,
            },
            {
                "dataset": "combined_after_average",
                "rows": len(combined),
                "columns": len(combined.columns),
                "unique_samples": combined["Sampel"].nunique() if "Sampel" in combined else np.nan,
            },
        ]
    )
    path = os.path.join(output_dir, "dataset_summary.csv")
    summary.to_csv(path, index=False)
    return summary


def save_target_summary(combined, target_col, output_dir):
    summary = combined.groupby("condition")[target_col].describe().reset_index()
    total = combined[target_col].describe().to_frame().T
    total.insert(0, "condition", "combined")
    summary = pd.concat([summary, total], ignore_index=True)
    path = os.path.join(output_dir, "target_summary_by_condition.csv")
    summary.to_csv(path, index=False)
    return summary


def save_missing_values(combined, output_dir):
    missing = pd.DataFrame(
        {
            "column": combined.columns,
            "missing_count": combined.isna().sum().values,
            "missing_percent": combined.isna().mean().values * 100,
        }
    ).sort_values(["missing_count", "column"], ascending=[False, True])
    path = os.path.join(output_dir, "missing_values.csv")
    missing.to_csv(path, index=False)
    return missing


def save_feature_summary(combined, feature_cols, output_dir):
    summary = combined[feature_cols].describe().T.reset_index().rename(columns={"index": "feature"})
    path = os.path.join(output_dir, "feature_summary.csv")
    summary.to_csv(path, index=False)
    return summary


def save_feature_target_correlation(combined, feature_cols, target_col, output_dir):
    correlations = []
    for feature in feature_cols:
        correlations.append(
            {
                "feature": feature,
                "pearson_corr": combined[[feature, target_col]].corr().iloc[0, 1],
                "abs_corr": abs(combined[[feature, target_col]].corr().iloc[0, 1]),
            }
        )
    correlation_df = pd.DataFrame(correlations).sort_values("abs_corr", ascending=False)
    path = os.path.join(output_dir, "feature_target_correlation.csv")
    correlation_df.to_csv(path, index=False)
    return correlation_df


def save_iqr_outlier_summary(combined, feature_cols, output_dir):
    rows = []
    for feature in feature_cols:
        q1 = combined[feature].quantile(0.25)
        q3 = combined[feature].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((combined[feature] < lower) | (combined[feature] > upper)).sum())
        rows.append(
            {
                "feature": feature,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower,
                "upper_bound": upper,
                "outlier_count": count,
                "outlier_percent": count / len(combined) * 100,
            }
        )
    outliers = pd.DataFrame(rows).sort_values("outlier_count", ascending=False)
    path = os.path.join(output_dir, "outlier_iqr_summary.csv")
    outliers.to_csv(path, index=False)
    return outliers


def plot_target_distribution(combined, target_col, output_dir):
    plt.figure(figsize=(9, 5))
    for condition, group in combined.groupby("condition"):
        plt.hist(group[target_col], bins=8, alpha=0.65, label=condition)
    plt.xlabel(target_col)
    plt.ylabel("Frequency")
    plt.title("Target Distribution by Condition")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, "target_distribution.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_target_boxplot(combined, target_col, output_dir):
    conditions = list(combined["condition"].drop_duplicates())
    values = [combined.loc[combined["condition"] == condition, target_col] for condition in conditions]
    plt.figure(figsize=(7, 5))
    plt.boxplot(values, tick_labels=conditions)
    plt.ylabel(target_col)
    plt.title("Target Boxplot by Condition")
    plt.tight_layout()
    path = os.path.join(output_dir, "target_boxplot_by_condition.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_top_correlations(correlation_df, output_dir, top_n=15):
    top = correlation_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["pearson_corr"], color="teal")
    plt.xlabel("Pearson correlation with target")
    plt.title(f"Top {top_n} Feature-Target Correlations")
    plt.tight_layout()
    path = os.path.join(output_dir, "top_feature_target_correlation.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_correlation_heatmap(combined, correlation_df, target_col, output_dir, top_n=12):
    top_features = correlation_df.head(top_n)["feature"].tolist()
    corr = combined[top_features + [target_col]].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_yticks(np.arange(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.index)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    plt.title(f"Correlation Heatmap: Top {top_n} Features")
    plt.tight_layout()
    path = os.path.join(output_dir, "correlation_heatmap_top_features.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_top_feature_scatter(combined, correlation_df, target_col, output_dir, top_n=6):
    top_features = correlation_df.head(top_n)["feature"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes = axes.flatten()
    colors = {"basah": "tab:green", "kering": "tab:blue"}
    for ax, feature in zip(axes, top_features):
        for condition, group in combined.groupby("condition"):
            ax.scatter(group[feature], group[target_col], label=condition, alpha=0.75, color=colors.get(condition))
        ax.set_xlabel(feature)
        ax.set_ylabel(target_col)
        ax.grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    plt.suptitle("Top Feature Scatterplots vs Target")
    plt.tight_layout(rect=[0, 0, 0.95, 0.95])
    path = os.path.join(output_dir, "top_feature_scatterplots.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def write_markdown_report(
    output_dir,
    dataset_summary,
    target_summary,
    missing,
    correlation_df,
    outliers,
    plot_paths,
):
    top_corr = correlation_df.head(10)[["feature", "pearson_corr"]]
    top_outliers = outliers.head(10)[["feature", "outlier_count", "outlier_percent"]]
    missing_total = int(missing["missing_count"].sum())

    lines = [
        "# EDA Report",
        "",
        "## Dataset",
        "```text",
        dataset_summary.to_string(index=False),
        "```",
        "",
        "## Target Summary",
        "```text",
        target_summary.to_string(index=False),
        "```",
        "",
        "## Missing Values",
        f"Total missing values: {missing_total}",
        "",
        "## Top Feature Correlations",
        "```text",
        top_corr.to_string(index=False),
        "```",
        "",
        "## Top IQR Outlier Counts",
        "```text",
        top_outliers.to_string(index=False),
        "```",
        "",
        "## Plots",
    ]
    for name, path in plot_paths.items():
        lines.append(f"- {name}: `{path}`")

    report_path = os.path.join(output_dir, "eda_report.md")
    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines))
    return report_path


def run_eda(args):
    ensure_output_dir(args.output_dir)
    basah_df, kering_df, combined = load_combined_dataset(
        args.basah_csv,
        args.kering_csv,
    )
    feature_cols = get_feature_columns(combined)

    dataset_summary = save_dataset_summary(basah_df, kering_df, combined, args.output_dir)
    target_summary = save_target_summary(combined, args.target, args.output_dir)
    missing = save_missing_values(combined, args.output_dir)
    save_feature_summary(combined, feature_cols, args.output_dir)
    correlation_df = save_feature_target_correlation(combined, feature_cols, args.target, args.output_dir)
    outliers = save_iqr_outlier_summary(combined, feature_cols, args.output_dir)

    plot_paths = {
        "target_distribution": plot_target_distribution(combined, args.target, args.output_dir),
        "target_boxplot_by_condition": plot_target_boxplot(combined, args.target, args.output_dir),
        "top_feature_target_correlation": plot_top_correlations(correlation_df, args.output_dir),
        "correlation_heatmap_top_features": plot_correlation_heatmap(
            combined, correlation_df, args.target, args.output_dir
        ),
        "top_feature_scatterplots": plot_top_feature_scatter(combined, correlation_df, args.target, args.output_dir),
    }
    report_path = write_markdown_report(
        args.output_dir,
        dataset_summary,
        target_summary,
        missing,
        correlation_df,
        outliers,
        plot_paths,
    )

    print("EDA complete")
    print(f"Output directory: {args.output_dir}")
    print(f"Report: {report_path}")
    print("\nTop 10 correlations with target:")
    print(correlation_df.head(10)[["feature", "pearson_corr", "abs_corr"]].to_string(index=False))
    print("\nTarget summary:")
    print(target_summary.to_string(index=False))


def parse_args():
    parser = argparse.ArgumentParser(description="Generate EDA outputs for chlorophyll prediction data.")
    parser.add_argument("--basah-csv", default="images_masked/basah/extracted_features_basah.csv")
    parser.add_argument("--kering-csv", default="images_masked/kering/extracted_features_kering.csv")
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--output-dir", default="eda_outputs")
    return parser.parse_args()


if __name__ == "__main__":
    run_eda(parse_args())
