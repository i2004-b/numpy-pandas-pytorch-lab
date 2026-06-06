from pathlib import Path

import matplotlib.pyplot as plt


def create_eda_figures(df, output_dir):
    """Create and save a compact EDA figure set."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df["score"].dropna(), bins=10)
    ax.set_xlabel("score")
    ax.set_ylabel("count")
    ax.set_title("Score Distribution")
    fig.tight_layout()
    path = output_dir / "score_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(6, 4))
    grouped = df.groupby("grade")["score"].mean()
    ax.bar(grouped.index.astype(str), grouped.values)
    ax.set_xlabel("grade")
    ax.set_ylabel("mean score")
    fig.tight_layout()
    path = output_dir / "grade_score_mean.png"
    fig.savefig(path)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(6, 4))
    missing = df.isna().sum()
    ax.bar(missing.index, missing.values)
    ax.set_ylabel("missing count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path = output_dir / "missing_counts.png"
    fig.savefig(path)
    plt.close(fig)
    paths.append(path)

    return paths

