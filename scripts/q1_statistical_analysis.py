
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr, mannwhitneyu

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

project_folder = Path(__file__).resolve().parent.parent
input_path = project_folder / "results" / "q1_length_reuse.csv"
output_path = project_folder / "results" / "q1_statistics.csv"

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

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

if df[required_columns].isna().any().any():
    raise ValueError("Missing values found in required columns.")

if df["file_sha"].duplicated().any():
    raise ValueError("Duplicate skill hashes found.")

if not (df["body_chars"] > 0).all():
    raise ValueError("Invalid instruction lengths found.")

if not (df["repository_count"] >= 1).all():
    raise ValueError("Invalid repository counts found.")

if not (df["repository_count"] % 1 == 0).all():
    raise ValueError("Repository counts must be integers.")

if len(df) < 2:
    raise ValueError("Not enough observations for analysis.")

print("DATA LOADED")
print("Total distinct skills:", len(df))

# --------------------------------------------------
# 3. Divide skills into two groups
# --------------------------------------------------

single_repo = df.loc[
    df["repository_count"] == 1, "body_chars"
]

multiple_repos = df.loc[
    df["repository_count"] > 1, "body_chars"
]

if single_repo.empty or multiple_repos.empty:
    raise ValueError("Both reuse groups must contain skills.")

print("\nDESCRIPTIVE STATISTICS")
print("Skills in one repository:", len(single_repo))
print("Skills in multiple repositories:", len(multiple_repos))
print("Median length (one repo):", single_repo.median())
print("Median length (multiple repos):", multiple_repos.median())

median_difference = (
    multiple_repos.median() - single_repo.median()
)

print("Median difference:", median_difference)

# --------------------------------------------------
# 4. Spearman correlation
# --------------------------------------------------

if df["repository_count"].nunique() < 2:
    raise ValueError("Repository counts have no variation.")

if df["body_chars"].nunique() < 2:
    raise ValueError("Instruction lengths have no variation.")

spearman_rho, spearman_p = spearmanr(
    df["body_chars"],
    df["repository_count"]
)

print("\nSPEARMAN CORRELATION")
print("Correlation coefficient (rho):", round(spearman_rho, 4))
print("P-value:", f"{spearman_p:.6g}")

# --------------------------------------------------
# 5. Mann-Whitney U test
# --------------------------------------------------

# The reused group is first, so positive effect sizes
# indicate a tendency toward longer reused skills.

u_statistic, mw_p = mannwhitneyu(
    multiple_repos,
    single_repo,
    alternative="two-sided",
    method="asymptotic"
)

print("\nMANN-WHITNEY U TEST")
print("U statistic:", u_statistic)
print("P-value:", f"{mw_p:.6g}")

# --------------------------------------------------
# 6. Rank-biserial effect size
# --------------------------------------------------

n_multiple = len(multiple_repos)
n_single = len(single_repo)

rank_biserial = (
    2 * u_statistic / (n_multiple * n_single)
) - 1

print("\nEFFECT SIZE")
print("Rank-biserial correlation:", round(rank_biserial, 4))

# --------------------------------------------------
# 7. Save statistical results
# --------------------------------------------------

results = [
    ["total_skills", len(df)],
    ["single_repository_skills", n_single],
    ["multiple_repository_skills", n_multiple],
    ["median_length_single", single_repo.median()],
    ["median_length_multiple", multiple_repos.median()],
    ["median_difference", median_difference],
    ["spearman_rho", spearman_rho],
    ["spearman_p_value", spearman_p],
    ["mann_whitney_u", u_statistic],
    ["mann_whitney_p_value", mw_p],
    ["rank_biserial_effect_size", rank_biserial]
]

results_df = pd.DataFrame(
    results,
    columns=["metric", "value"]
)

output_path.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(output_path, index=False)

print("\nANALYSIS COMPLETE")
print("Results saved to:", output_path)
