"""Automatic data chart generator for CSV, Excel, JSON, and tabular inputs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_charts(
    df: pd.DataFrame,
    source_name: str,
    output_dir: Path,
    max_charts: int = 3,
) -> list[Path]:
    """Generate clean, publication-ready PNG charts from a DataFrame."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid", palette="viridis")

    stem = Path(source_name).stem or "dataset"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    generated: list[Path] = []

    numeric_cols = list(df.select_dtypes(include="number").columns)
    cat_cols = [
        col
        for col in df.select_dtypes(include=["object", "category", "string"]).columns
        if 1 < df[col].nunique(dropna=True) <= 20
    ]

    # 1. Numeric distributions
    if numeric_cols and len(generated) < max_charts:
        cols = numeric_cols[:4]
        fig, axes = plt.subplots(1, len(cols), figsize=(4.5 * len(cols), 4))
        if len(cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, cols):
            sns.histplot(df[col].dropna(), kde=True, ax=ax)
            ax.set_title(f"Distribution: {col}")
        fig.suptitle(f"{stem} — Numeric Distributions", fontsize=13, fontweight="bold")
        fig.tight_layout()
        out_path = output_dir / f"{stem}_distributions_{stamp}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        generated.append(out_path)

    # 2. Correlation heatmap (when >= 2 numeric columns)
    if len(numeric_cols) >= 2 and len(generated) < max_charts:
        corr = df[numeric_cols[:10]].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title(f"{stem} — Feature Correlation Matrix")
        fig.tight_layout()
        out_path = output_dir / f"{stem}_correlation_{stamp}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        generated.append(out_path)

    # 3. Categorical breakdown (bar chart)
    if cat_cols and len(generated) < max_charts:
        col = cat_cols[0]
        counts = df[col].value_counts().head(10)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        sns.barplot(x=counts.values, y=counts.index.astype(str), ax=ax)
        ax.set_title(f"{stem} — Top Categories in '{col}'")
        ax.set_xlabel("Count")
        ax.set_ylabel(col)
        fig.tight_layout()
        out_path = output_dir / f"{stem}_categories_{stamp}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        generated.append(out_path)

    return generated
