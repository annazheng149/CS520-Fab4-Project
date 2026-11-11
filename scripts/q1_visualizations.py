
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterSciNotation
from pathlib import Path

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

project_folder = Path(__file__).resolve().parent.parent
input_path = project_folder / "results" / "q1_length_reuse.csv"
figures_folder = project_folder / "figures"

figures_folder.mkdir(parents=True, exist_ok=True)

if not input_path.is_file():
    raise FileNotFoundError(f"CSV file not found: {input_path}")

# --------------------------------------------------
# 2. Load and validate data
# --------------------------------------------------

df = pd.read_csv(input_path)

required_columns = [
    "file_sha",
    "body_chars",
    "repository_count"
]

if not set(required_columns).issubset(df.columns):
    raise ValueError("Required columns are missing.")

if df[required_columns].isna().any().any():
    raise ValueError("Missing values found.")

if df["file_sha"].duplicated().any():
    raise ValueError("Duplicate skill hashes found.")

if (df["body_chars"] <= 0).any():
    raise ValueError("Invalid instruction lengths found.")

if (df["repository_count"] < 1).any():
    raise ValueError("Invalid repository counts found.")

if (df["repository_count"] % 1 != 0).any():
    raise ValueError("Repository counts must be integers.")

print("DATA LOADED")
print("Total skills:", len(df))

# --------------------------------------------------
# 3. Set graph appearance
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none"
})

BLUE = "#3267A8"
ORANGE = "#D67A35"
GRAY = "#777777"

def save_figure(fig, filename):
    png_path = figures_folder / f"{filename}.png"
    svg_path = figures_folder / f"{filename}.svg"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        svg_path,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", png_path)
    print("Saved:", svg_path)

# --------------------------------------------------
# 4. Figure 1: Scatterplot
# --------------------------------------------------

print("\nCREATING FIGURE 1")

fig, ax = plt.subplots(figsize=(10, 6))

# Aggregate identical x/y coordinates to avoid
# overplotting. Marker size represents frequency.
point_counts = (
    df.groupby(["body_chars", "repository_count"])
      .size()
      .reset_index(name="frequency")
)

sizes = 8 + 12 * np.sqrt(point_counts["frequency"])

ax.scatter(
    point_counts["body_chars"],
    point_counts["repository_count"],
    s=sizes,
    color=BLUE,
    alpha=0.35,
    edgecolors="none",
    rasterized=True
)

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_title(
    "Instruction Length vs. Repository Reuse",
    loc="left",
    pad=18
)

ax.set_xlabel("Instruction length (characters, log scale)")
ax.set_ylabel("Number of repositories (log scale)")

ax.grid(
    True,
    which="major",
    linestyle="--",
    linewidth=0.6,
    alpha=0.3
)

ax.set_axisbelow(True)

ax.text(
    0,
    -0.18,
    "Each point represents a length/reuse combination; "
    "larger points represent more skills.",
    transform=ax.transAxes,
    fontsize=9,
    color=GRAY
)

save_figure(fig, "q1_scatterplot")

# --------------------------------------------------
# 5. Figure 2: Boxplot
# --------------------------------------------------

print("\nCREATING FIGURE 2")

single_repo = df.loc[
    df["repository_count"] == 1, "body_chars"
]

multiple_repos = df.loc[
    df["repository_count"] > 1, "body_chars"
]

median_single = single_repo.median()
median_multiple = multiple_repos.median()

fig, ax = plt.subplots(figsize=(10, 6))

box = ax.boxplot(
    [single_repo, multiple_repos],
    positions=[1, 2],
    widths=0.5,
    patch_artist=True,
    showfliers=False,
    medianprops={
        "color": "#222222",
        "linewidth": 2
    },
    whiskerprops={
        "color": GRAY,
        "linewidth": 1.3
    },
    capprops={
        "color": GRAY,
        "linewidth": 1.3
    },
    boxprops={
        "edgecolor": "#444444",
        "linewidth": 1.2
    }
)

for patch, color in zip(
    box["boxes"],
    [BLUE, ORANGE]
):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax.set_yscale("log")

ax.set_xticks([1, 2])
ax.set_xticklabels([
    f"One repository\n(n={len(single_repo):,})",
    f"Multiple repositories\n(n={len(multiple_repos):,})"
])

ax.set_title(
    "Instruction Length by Reuse Group",
    loc="left",
    pad=18
)

ax.set_ylabel("Instruction length (characters, log scale)")

ax.yaxis.set_major_locator(LogLocator(base=10))
ax.yaxis.set_major_formatter(LogFormatterSciNotation())

ax.grid(
    True,
    axis="y",
    which="major",
    linestyle="--",
    linewidth=0.6,
    alpha=0.3
)

ax.set_axisbelow(True)

# Mark and label each median.
for position, median_value in [
    (1, median_single),
    (2, median_multiple)
]:
    ax.annotate(
        f"Median: {median_value:,.0f}",
        xy=(position, median_value),
        xytext=(0, 55),
        textcoords="offset points",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="#222222"
    )

ax.text(
    0,
    -0.22,
    "Boxes show the middle 50% of values; "
    "whiskers extend to 1.5 x IQR. Outliers are hidden.",
    transform=ax.transAxes,
    fontsize=9,
    color=GRAY
)

save_figure(fig, "q1_boxplot")

# --------------------------------------------------
# 6. Summary
# --------------------------------------------------

print("\nVISUALIZATIONS COMPLETE")
print("Median length (one repository):", median_single)
print("Median length (multiple repositories):", median_multiple)
print("Figures saved to:", figures_folder)
