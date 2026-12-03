"""
Evaluation sanity checks for RQ1, RQ2 and RQ3.

Runs data quality checks and tries the candidate metrics and statistical
tests listed in docs/EVALUATION.md on the GitSkills sample. The outputs show
which metric/test combinations have enough coverage and signal in this data,
so each RQ owner can choose from them with evidence.

Outputs (results/eval/):
    data_quality.csv     dataset checks used by every RQ
    rq1_trials.csv       RQ1 candidate metrics and tests
    rq2_trials.csv       RQ2 candidate metrics and similarity measures
    rq3_trials.csv       RQ3 candidate metrics and tests
    all_tests_bh.csv     every p-value above with Benjamini-Hochberg q-values
Figures (figures/):
    eval_rq1_reuse_by_length.png
    eval_rq3_survival_by_popularity.png
"""

import difflib
import math
import re
import sqlite3
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import binomtest, chi2, chi2_contingency, mannwhitneyu, spearmanr

SEED = 42
BOOTSTRAP_RESAMPLES = 1000
PERMUTATIONS = 200
MAX_GROUP_SIZE = 30
RANDOM_BASELINE_PAIRS = 3000
NEAR_DUP_THRESHOLD = 0.8
FULL_DATASET_DISTINCT = 1_877_981  # from the GitSkills README

project_folder = Path(__file__).resolve().parent.parent
database_path = project_folder / "data" / "agent_skills_sample.db"
results_folder = project_folder / "results" / "eval"
figures_folder = project_folder / "figures"

if not database_path.is_file():
    raise FileNotFoundError(f"Database not found: {database_path}")

results_folder.mkdir(parents=True, exist_ok=True)
figures_folder.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)

# Every p-value is collected here for one Benjamini-Hochberg pass at the end.
all_tests = []


def add_row(rows, rq, item, value, meaning):
    rows.append({"rq": rq, "item": item, "value": value, "meaning": meaning})


def record_test(rq, name, p_value):
    all_tests.append({"rq": rq, "test": name, "p_value": float(p_value)})


def rank_biserial(group_a, group_b):
    """Effect size for Mann-Whitney U. Positive means group_a tends to be larger."""
    u, p = mannwhitneyu(group_a, group_b, alternative="two-sided")
    return 2 * u / (len(group_a) * len(group_b)) - 1, p


def bootstrap_ci(stat_fn, *arrays):
    n = len(arrays[0])
    stats = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        idx = rng.integers(0, n, n)
        stats.append(stat_fn(*(a[idx] for a in arrays)))
    return np.percentile(stats, [2.5, 97.5])


def effect_label(value, kind):
    """Romano et al. (2006) for rank-biserial/Cliff; Cohen (1988) for Spearman."""
    v = abs(value)
    cuts = (0.147, 0.33, 0.474) if kind == "rb" else (0.1, 0.3, 0.5)
    if v < cuts[0]:
        return "negligible"
    if v < cuts[1]:
        return "small"
    if v < cuts[2]:
        return "medium"
    return "large"


def strip_front_matter(text):
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2]
    return text


def words(text):
    return re.findall(r"\w+", text.lower())


def shingles(tokens, k=3):
    return {tuple(tokens[i:i + k]) for i in range(max(len(tokens) - k + 1, 1))}


def jaccard(a, b):
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def line_ratio(text_a, text_b):
    lines_a = [line.strip() for line in text_a.splitlines() if line.strip()]
    lines_b = [line.strip() for line in text_b.splitlines() if line.strip()]
    return difflib.SequenceMatcher(None, lines_a, lines_b).ratio()


def km_curve(durations, events):
    """Kaplan-Meier survival estimate. Returns (times, survival)."""
    order = np.argsort(durations)
    d, e = durations[order], events[order]
    times, surv, s = [0.0], [1.0], 1.0
    at_risk = len(d)
    for t in np.unique(d):
        mask = d == t
        deaths = e[mask].sum()
        if deaths:
            s *= 1 - deaths / at_risk
            times.append(t)
            surv.append(s)
        at_risk -= mask.sum()
    return np.array(times), np.array(surv)


def km_at(times, surv, day):
    """Survival probability at a given day (step function)."""
    return float(surv[np.searchsorted(times, day, side="right") - 1])


def logrank(durations, events, groups):
    """Two-group log-rank test. Returns (chi-square, p-value)."""
    observed_minus_expected, variance = 0.0, 0.0
    for t in np.unique(durations[events == 1]):
        at_risk = durations >= t
        n = at_risk.sum()
        n1 = (at_risk & (groups == 1)).sum()
        died = (durations == t) & (events == 1)
        d = died.sum()
        d1 = (died & (groups == 1)).sum()
        observed_minus_expected += d1 - d * n1 / n
        if n > 1:
            variance += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    stat = observed_minus_expected ** 2 / variance
    return stat, chi2.sf(stat, 1)


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

connection = sqlite3.connect(database_path)
try:
    occurrences = pd.read_sql_query("""
        SELECT a.file_sha, a.repo_full_name, r.owner, r.stars, r.created_at
        FROM artifacts AS a
        LEFT JOIN repos AS r ON a.repo_full_name = r.full_name
        GROUP BY a.file_sha, a.repo_full_name;
    """, connection)

    skills = pd.read_sql_query("""
        SELECT a.file_sha, a.name, a.filename, a.repo_full_name AS rep_repo,
               a.body_chars, a.frontmatter_valid, a.content, a.content_sha_ok,
               a.composition_truncated, a.history_fetched, a.commit_count,
               a.first_commit_at, a.last_commit_at, a.last_commit_author_type,
               r.stars AS rep_stars, r.created_at AS rep_created_at
        FROM artifacts AS a
        LEFT JOIN repos AS r ON a.repo_full_name = r.full_name
        WHERE a.dedup_primary = 1;
    """, connection)

    total_occurrences = connection.execute(
        "SELECT COUNT(*) FROM artifacts").fetchone()[0]
    multiple_primary = connection.execute("""
        SELECT COUNT(*) FROM (
            SELECT file_sha FROM artifacts
            GROUP BY file_sha
            HAVING SUM(dedup_primary) <> 1
        );
    """).fetchone()[0]
finally:
    connection.close()

# Snapshot date: the latest commit seen anywhere in the history sample.
snapshot = pd.to_datetime(skills["last_commit_at"], utc=True).max()

reuse = occurrences.groupby("file_sha").agg(
    repo_count=("repo_full_name", "nunique"),
    owner_count=("owner", "nunique"),
    max_stars=("stars", "max"),
).reset_index()
skills = skills.merge(reuse, on="file_sha", how="left")
skills["owner_count"] = skills["owner_count"].clip(lower=1)
skills["rep_stars"] = skills["rep_stars"].fillna(0)
skills["max_stars"] = skills["max_stars"].fillna(0)
skills["rep_repo_age_days"] = (
    snapshot - pd.to_datetime(skills["rep_created_at"], utc=True)
).dt.total_seconds() / 86400

body_text = skills["content"].fillna("").map(strip_front_matter).str.strip()
skills["looks_like_symlink"] = (
    (~body_text.str.contains("\n"))
    & (body_text.str.len() < 200)
    & body_text.str.contains(r"[/\\]|\.md$", regex=True)
)
skills["is_stub"] = skills["body_chars"].fillna(0) < 100
skills["usable"] = skills["content"].notna() & (skills["body_chars"].fillna(0) > 0)
skills["strict"] = (
    skills["usable"]
    & ~skills["is_stub"]
    & ~skills["looks_like_symlink"]
    & (skills["filename"] == "SKILL.md")
)

# --------------------------------------------------
# 2. Data quality checks (shared by every RQ)
# --------------------------------------------------

dq = []
n_skills = len(skills)
add_row(dq, "all", "file_occurrences", total_occurrences, "Rows in artifacts")
add_row(dq, "all", "distinct_skills", n_skills, "One representative per file_sha")
add_row(dq, "all", "file_sha_without_exactly_one_representative", multiple_primary,
        "Must be 0 or dedup-based reuse counts are wrong")
add_row(dq, "all", "content_hash_verified_pct",
        round(100 * skills["content_sha_ok"].isin([1, 2]).mean(), 2),
        "Downloaded text matches its git hash")
add_row(dq, "all", "unusable_length", int((~skills["usable"]).sum()),
        "Missing content or body_chars <= 0; excluded everywhere")
add_row(dq, "all", "stubs_under_100_chars", int(skills["is_stub"].sum()),
        "Too short to be real instructions; excluded in Strict")
add_row(dq, "all", "symlink_like_bodies", int(skills["looks_like_symlink"].sum()),
        "Body is a file path, not instructions; excluded in Strict")
add_row(dq, "all", "non_standard_filename", int((skills["filename"] != "SKILL.md").sum()),
        "skill.md / Skill.md etc. (older format); excluded in Strict")
add_row(dq, "all", "frontmatter_valid_pct",
        round(100 * (skills["frontmatter_valid"] == 1).mean(), 2),
        "YAML header parsed")
add_row(dq, "all", "sibling_listing_truncated_pct",
        round(100 * (skills["composition_truncated"] == 1).mean(), 2),
        "Bundled-file counts undercounted for these")
add_row(dq, "all", "strict_population", int(skills["strict"].sum()),
        "Skills left after all Strict filters")
add_row(dq, "all", "sample_share_of_full_dataset_pct",
        round(100 * n_skills / FULL_DATASET_DISTINCT, 3),
        "Pairs of near-duplicates are both visible only about share^2 of the time")
history = skills[skills["history_fetched"] == 1]
add_row(dq, "RQ3", "skills_with_history", len(history), "Only these have commit data")
add_row(dq, "RQ3", "history_bot_last_commit", int((history["last_commit_author_type"] == "Bot").sum()),
        "Bot-maintained skills; flag in RQ3")
add_row(dq, "RQ3", "snapshot_date", snapshot.date().isoformat(), "Latest commit in the sample")
pd.DataFrame(dq).to_csv(results_folder / "data_quality.csv", index=False)

# --------------------------------------------------
# 3. RQ1: instruction length vs reuse
# --------------------------------------------------

rq1 = []
q1 = skills[skills["usable"]].copy()
length = q1["body_chars"].to_numpy(float)

for outcome in ["repo_count", "owner_count"]:
    y = q1[outcome].to_numpy(float)
    rho, p = spearmanr(length, y)
    low, high = bootstrap_ci(lambda a, b: spearmanr(a, b)[0], length, y)
    record_test("RQ1", f"spearman length vs {outcome}", p)
    add_row(rq1, "RQ1", f"spearman_length_vs_{outcome}",
            f"{rho:.3f} [{low:.3f}, {high:.3f}] ({effect_label(rho, 'rho')})",
            "Do longer skills tend to be reused more? (95% bootstrap CI)")

for outcome, label in [("repo_count", "2+ repos"), ("owner_count", "2+ owners")]:
    reused = q1[outcome] > 1
    rb, p = rank_biserial(length[reused.to_numpy()], length[~reused.to_numpy()])
    low, high = bootstrap_ci(
        lambda a, r: rank_biserial(a[r], a[~r])[0], length, reused.to_numpy())
    record_test("RQ1", f"mann-whitney length, reused ({label}) vs not", p)
    add_row(rq1, "RQ1", f"rank_biserial_length_reused_{label.replace(' ', '_')}",
            f"{rb:.3f} [{low:.3f}, {high:.3f}] ({effect_label(rb, 'rb')})",
            "How much longer are reused skills than non-reused ones?")

# Reuse rate by length quartile (slide-ready view)
q1["length_quartile"] = pd.qcut(q1["body_chars"], 4, labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
by_quartile = q1.groupby("length_quartile", observed=True).agg(
    skills=("file_sha", "size"),
    reused_by_2plus_owners_pct=("owner_count", lambda s: 100 * (s > 1).mean()),
    median_chars=("body_chars", "median"),
)
chi_stat, chi_p, _, _ = chi2_contingency(
    pd.crosstab(q1["length_quartile"], q1["owner_count"] > 1))
record_test("RQ1", "chi-square reuse rate across length quartiles", chi_p)
for quartile, row in by_quartile.iterrows():
    add_row(rq1, "RQ1", f"reuse_rate_{quartile}",
            f"{row.reused_by_2plus_owners_pct:.1f}% (median {row.median_chars:.0f} chars)",
            "Share of skills adopted by 2+ owners in this length band")
add_row(rq1, "RQ1", "chi_square_quartiles", f"chi2={chi_stat:.1f}, p={chi_p:.2g}",
        "Is the reuse rate different across length bands?")

# Mechanical bias check: stars aggregated over every copy (max) rise with copy
# count even when stars are random. Compare to a permutation null.
repo_stars = occurrences.drop_duplicates("repo_full_name").set_index("repo_full_name")["stars"].fillna(0)
observed_max_rho = spearmanr(q1["max_stars"], q1["repo_count"])[0]
rep_rho = spearmanr(q1["rep_stars"], q1["repo_count"])[0]
null_rhos = []
for _ in range(PERMUTATIONS):
    shuffled = pd.Series(rng.permutation(repo_stars.to_numpy()), index=repo_stars.index)
    occ_max = occurrences.assign(s=occurrences["repo_full_name"].map(shuffled)).groupby("file_sha")["s"].max()
    null_rhos.append(spearmanr(q1["file_sha"].map(occ_max), q1["repo_count"])[0])
add_row(rq1, "RQ1", "spearman_max_stars_vs_repo_count", f"{observed_max_rho:.3f}",
        "Stars taken as max over all copies (used in the extended analysis)")
add_row(rq1, "RQ1", "same_with_randomly_shuffled_stars",
        f"{np.mean(null_rhos):.3f} (sd {np.std(null_rhos):.3f})",
        "Part of the correlation produced by max() alone")
add_row(rq1, "RQ1", "spearman_rep_repo_stars_vs_repo_count", f"{rep_rho:.3f}",
        "Stars of the skill's own repo: an unbiased popularity control")

# Negative binomial regression with unbiased controls.
# Outcome = extra owners beyond the first (allows zeros).
for population, frame in [("All", q1), ("Strict", q1[q1["strict"]])]:
    X = pd.DataFrame({
        "log2_length": np.log2(frame["body_chars"]),
        "frontmatter_valid": (frame["frontmatter_valid"] == 1).astype(float),
        "log1p_rep_stars": np.log1p(frame["rep_stars"]),
        "rep_repo_age_months": frame["rep_repo_age_days"].fillna(frame["rep_repo_age_days"].median()) / 30,
    })
    X = sm.add_constant(X)
    y = frame["owner_count"] - 1
    poisson = sm.Poisson(y, X).fit(disp=0)
    # Start from the Poisson fit; Newton steps can diverge on the long tail.
    model = sm.NegativeBinomial(y, X).fit(
        start_params=np.append(poisson.params.to_numpy(), 1.0),
        method="bfgs", maxiter=2000, disp=0)
    for term in ["log2_length", "frontmatter_valid", "log1p_rep_stars"]:
        irr = math.exp(model.params[term])
        low, high = np.exp(model.conf_int().loc[term])
        record_test("RQ1", f"NB regression {term} ({population})", model.pvalues[term])
        add_row(rq1, "RQ1", f"nb_irr_{term}_{population}",
                f"{irr:.3f} [{low:.3f}, {high:.3f}]",
                {"log2_length": "Change in extra adopters when length doubles, other factors fixed",
                 "frontmatter_valid": "Change in extra adopters when the YAML header is valid",
                 "log1p_rep_stars": "Popularity control"}[term])
    add_row(rq1, "RQ1", f"nb_dispersion_alpha_{population}",
            f"{model.params['alpha']:.2f} (AIC NB {model.aic:.0f} vs Poisson {poisson.aic:.0f})",
            "alpha > 0 and lower AIC justify negative binomial over Poisson")

# Split-half replication: the sample is ordered by hash, so parity is random.
parity = q1["file_sha"].str[-1].map(lambda c: int(c, 16) % 2)
for half in [0, 1]:
    part = q1[parity == half]
    rho = spearmanr(part["body_chars"], part["owner_count"])[0]
    add_row(rq1, "RQ1", f"split_half_{half}_spearman_length_vs_owner_count",
            f"{rho:.3f} (n={len(part)})", "Same sign and size in both halves = stable")

pd.DataFrame(rq1).to_csv(results_folder / "rq1_trials.csv", index=False)

# Figure: reuse rate by length quartile (one series, so one hue and no legend)
fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
bars = ax.bar(by_quartile.index.astype(str), by_quartile["reused_by_2plus_owners_pct"],
              color="#2a78d6", width=0.6)
for bar, value in zip(bars, by_quartile["reused_by_2plus_owners_pct"]):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.4, f"{value:.1f}%",
            ha="center", va="bottom", fontsize=10, color="#0b0b0b")
ax.set_ylabel("Skills adopted by 2+ owners (%)", color="#52514e")
ax.set_xlabel("Instruction length quartile", color="#52514e")
ax.set_title("RQ1: share of skills reused by 2+ owners, by instruction length", loc="left", fontsize=12)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
ax.set_axisbelow(True)
ax.set_ylim(0, max(by_quartile["reused_by_2plus_owners_pct"]) * 1.25)
fig.tight_layout()
fig.savefig(figures_folder / "eval_rq1_reuse_by_length.png")
plt.close(fig)

# --------------------------------------------------
# 4. RQ2: new skills vs copies and slight modifications
# --------------------------------------------------

rq2 = []
exact_copies = total_occurrences - n_skills
test = binomtest(exact_copies, total_occurrences, 0.5)
ci = test.proportion_ci(confidence_level=0.95)
record_test("RQ2", "binomial exact copy rate vs 50%", test.pvalue)
add_row(rq2, "RQ2", "exact_copy_rate_occurrences",
        f"{100 * exact_copies / total_occurrences:.1f}% [{100 * ci.low:.1f}, {100 * ci.high:.1f}]",
        "Share of all skill files that are byte-identical copies of another")
add_row(rq2, "RQ2", "skills_copied_to_2plus_repos_pct",
        f"{100 * (skills['repo_count'] > 1).mean():.1f}%", "Distinct skills with any exact copy")
add_row(rq2, "RQ2", "skills_copied_by_2plus_owners_pct",
        f"{100 * (skills['owner_count'] > 1).mean():.1f}%",
        "Copied by other developers, not only within one owner's repos")
same_owner_only = ((skills["repo_count"] > 1) & (skills["owner_count"] == 1)).sum()
add_row(rq2, "RQ2", "copies_that_stay_within_one_owner_pct",
        f"{100 * same_owner_only / (skills['repo_count'] > 1).sum():.1f}%",
        "Multi-repo copies that never leave one developer")

# Similarity candidates on skills that share a front-matter name.
texts = skills[skills["usable"] & ~skills["is_stub"]].copy()
texts["body"] = texts["content"].map(strip_front_matter)
texts["tokens"] = texts["body"].map(words)
texts["shingles"] = texts["tokens"].map(shingles)
texts["norm_name"] = texts["name"].fillna("").str.lower().str.strip().str.replace(r"[\s_]+", "-", regex=True)
document_frequency = Counter()
for tokens in texts["tokens"]:
    document_frequency.update(set(tokens))
n_docs = len(texts)
idf = {w: math.log(n_docs / df) for w, df in document_frequency.items()}


def tfidf_cosine(tokens_a, tokens_b):
    va = {w: c * idf[w] for w, c in Counter(tokens_a).items()}
    vb = {w: c * idf[w] for w, c in Counter(tokens_b).items()}
    dot = sum(v * vb.get(w, 0.0) for w, v in va.items())
    norm = math.sqrt(sum(v * v for v in va.values())) * math.sqrt(sum(v * v for v in vb.values()))
    return dot / norm if norm else 0.0


def score_pair(i, j):
    a, b = texts.loc[i], texts.loc[j]
    return {
        "jaccard_3shingle": jaccard(a["shingles"], b["shingles"]),
        "tfidf_cosine": tfidf_cosine(a["tokens"], b["tokens"]),
        "line_diff_ratio": line_ratio(a["body"], b["body"]),
    }


named = texts[texts["norm_name"] != ""]
groups = named.groupby("norm_name").groups
same_name_pairs = []
for name, index in groups.items():
    members = list(index)
    if len(members) < 2:
        continue
    if len(members) > MAX_GROUP_SIZE:
        members = list(rng.choice(members, MAX_GROUP_SIZE, replace=False))
    for i, j in combinations(members, 2):
        same_name_pairs.append({"pair_type": "same_name", "name": name, "i": i, "j": j, **score_pair(i, j)})

all_index = named.index.to_numpy()
random_pairs = []
while len(random_pairs) < RANDOM_BASELINE_PAIRS:
    i, j = rng.choice(all_index, 2, replace=False)
    if named.at[i, "norm_name"] != named.at[j, "norm_name"]:
        random_pairs.append({"pair_type": "random", "name": "", "i": i, "j": j, **score_pair(i, j)})

pairs = pd.DataFrame(same_name_pairs + random_pairs)
same = pairs[pairs["pair_type"] == "same_name"]
rand = pairs[pairs["pair_type"] == "random"]
add_row(rq2, "RQ2", "names_with_2plus_variants", int(sum(len(v) > 1 for v in groups.values())),
        "Front-matter names shared by different contents (likely copy-then-edit)")
add_row(rq2, "RQ2", "same_name_pairs_scored", len(same), "Pairs used to compare similarity measures")

for measure in ["jaccard_3shingle", "tfidf_cosine", "line_diff_ratio"]:
    u, p = mannwhitneyu(same[measure], rand[measure], alternative="greater")
    auc = u / (len(same) * len(rand))
    record_test("RQ2", f"mann-whitney {measure} same-name vs random", p)
    add_row(rq2, "RQ2", f"separation_auc_{measure}", f"{auc:.3f}",
            "How well the measure separates same-name variants from unrelated skills (1.0 = perfect)")
    add_row(rq2, "RQ2", f"false_positive_rate_{measure}_at_{NEAR_DUP_THRESHOLD}",
            f"{100 * (rand[measure] >= NEAR_DUP_THRESHOLD).mean():.2f}%",
            "Unrelated pairs wrongly called near-duplicates (lower = better precision)")
    add_row(rq2, "RQ2", f"same_name_pairs_at_{NEAR_DUP_THRESHOLD}_{measure}",
            f"{100 * (same[measure] >= NEAR_DUP_THRESHOLD).mean():.1f}%",
            "Same-name pairs this measure calls near-duplicates")

measure_corr = spearmanr(same["jaccard_3shingle"], same["line_diff_ratio"])[0]
add_row(rq2, "RQ2", "spearman_jaccard_vs_line_diff", f"{measure_corr:.3f}",
        "Agreement between the two text-similarity measures")

for threshold in [0.7, 0.8, 0.9]:
    near = same[same["jaccard_3shingle"] >= threshold]
    in_pair = set(near["i"]) | set(near["j"])
    add_row(rq2, "RQ2", f"skills_with_same_name_near_dup_jaccard_{threshold}",
            f"{len(in_pair)} ({100 * len(in_pair) / len(texts):.1f}% of skills)",
            "Lower bound on copy-then-modify (only same-name pairs searched)")
near = same[same["jaccard_3shingle"] >= NEAR_DUP_THRESHOLD]
add_row(rq2, "RQ2", "median_modification_size_near_dups",
        f"{100 * (1 - near['line_diff_ratio']).median():.1f}% of lines changed",
        "How 'slight' the edits are in near-duplicate pairs")

pairs.drop(columns=["i", "j"]).assign(
    sha_1=texts.loc[pairs["i"], "file_sha"].to_numpy(),
    sha_2=texts.loc[pairs["j"], "file_sha"].to_numpy(),
).to_csv(results_folder / "rq2_similarity_pairs.csv", index=False)
pd.DataFrame(rq2).to_csv(results_folder / "rq2_trials.csv", index=False)

# --------------------------------------------------
# 5. RQ3: maintenance of popular skills
# --------------------------------------------------

rq3 = []
h = history.copy()
h["first"] = pd.to_datetime(h["first_commit_at"], utc=True)
h["last"] = pd.to_datetime(h["last_commit_at"], utc=True)
h["age_days"] = (snapshot - h["first"]).dt.total_seconds() / 86400
h["lifespan_days"] = (h["last"] - h["first"]).dt.total_seconds() / 86400
h["days_since_last"] = (snapshot - h["last"]).dt.total_seconds() / 86400
h["update_rate_per_30d"] = (h["commit_count"] - 1) / (h["age_days"].clip(lower=1) / 30)
h["popular_stars"] = (h["rep_stars"] >= h["rep_stars"].quantile(2 / 3)).astype(int)
h["popular_owners"] = (h["owner_count"] > 1).astype(int)

add_row(rq3, "RQ3", "single_commit_skills_pct", f"{100 * (h['commit_count'] == 1).mean():.1f}%",
        "Never edited after being added; if high, commit counts carry little spread")
add_row(rq3, "RQ3", "median_age_days", f"{h['age_days'].median():.0f}",
        "Ecosystem is young; long abandonment windows leave few skills")
add_row(rq3, "RQ3", "stars_top_third_cutoff", f"{h['rep_stars'].quantile(2 / 3):.0f} stars",
        "Popularity split by repository attention")
add_row(rq3, "RQ3", "adopted_by_2plus_owners_pct", f"{100 * h['popular_owners'].mean():.1f}%",
        "Popularity split by adoption")

for window in [60, 90, 180]:
    eligible = h[h["age_days"] >= window]
    add_row(rq3, "RQ3", f"inactive_{window}d",
            f"{100 * (eligible['days_since_last'] >= window).mean():.1f}% of {len(eligible)} eligible",
            "No commit in the last N days (only skills older than N days can be judged)")

for pop in ["popular_stars", "popular_owners"]:
    pop_label = "stars top third" if pop == "popular_stars" else "2+ owners"
    driver = h["rep_stars"] if pop == "popular_stars" else h["owner_count"]
    for metric in ["commit_count", "lifespan_days", "update_rate_per_30d"]:
        rho, p = spearmanr(driver, h[metric])
        # Partial Spearman controlling for age: correlate rank residuals.
        ranks = pd.DataFrame({"x": driver.rank(), "y": h[metric].rank(), "age": h["age_days"].rank()})
        res_x = ranks["x"] - np.polyval(np.polyfit(ranks["age"], ranks["x"], 1), ranks["age"])
        res_y = ranks["y"] - np.polyval(np.polyfit(ranks["age"], ranks["y"], 1), ranks["age"])
        partial = np.corrcoef(res_x, res_y)[0, 1]
        rb, p_mw = rank_biserial(h.loc[h[pop] == 1, metric], h.loc[h[pop] == 0, metric])
        record_test("RQ3", f"spearman {pop_label} vs {metric}", p)
        record_test("RQ3", f"mann-whitney {metric} by {pop_label}", p_mw)
        add_row(rq3, "RQ3", f"{pop}_vs_{metric}",
                f"rho {rho:.3f} | age-controlled {partial:.3f} | rank-biserial {rb:.3f} ({effect_label(rb, 'rb')})",
                f"Do {pop_label} skills get more {metric.replace('_', ' ')}?")

    eligible = h[h["age_days"] >= 90]
    table = pd.crosstab(eligible[pop], eligible["days_since_last"] >= 90)
    chi_stat, chi_p, _, _ = chi2_contingency(table)
    record_test("RQ3", f"chi-square inactive 90d by {pop_label}", chi_p)
    rates = eligible.groupby(pop).apply(lambda g: 100 * (g["days_since_last"] >= 90).mean(), include_groups=False)
    add_row(rq3, "RQ3", f"inactive_90d_by_{pop}",
            f"popular {rates.get(1, float('nan')):.1f}% vs others {rates.get(0, float('nan')):.1f}% (p={chi_p:.2g})",
            "Simple abandonment comparison")

    # Survival: time until the skill goes quiet for 90 days.
    event = (h["days_since_last"] >= 90).astype(int).to_numpy()
    duration = np.where(event == 1, h["lifespan_days"], h["age_days"]).astype(float)
    group = h[pop].to_numpy()
    stat, p_lr = logrank(duration, event, group)
    record_test("RQ3", f"log-rank by {pop_label}", p_lr)
    still = []
    for g in [1, 0]:
        t, s = km_curve(duration[group == g], event[group == g])
        still.append(km_at(t, s, 30))
    add_row(rq3, "RQ3", f"kaplan_meier_{pop}",
            f"not yet abandoned 30 days after creation: popular {100 * still[0]:.1f}% vs others {100 * still[1]:.1f}%; "
            f"log-rank chi2 {stat:.1f}, p={p_lr:.2g}",
            "Time until abandonment, counting skills still active as censored")

pd.DataFrame(rq3).to_csv(results_folder / "rq3_trials.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=200, sharey=True)
for ax, pop, title in [(axes[0], "popular_stars", "By repo stars (top third)"),
                       (axes[1], "popular_owners", "By adoption (2+ owners)")]:
    event = (h["days_since_last"] >= 90).astype(int).to_numpy()
    duration = np.where(event == 1, h["lifespan_days"], h["age_days"]).astype(float)
    for g, color, label in [(1, "#2a78d6", "Popular"), (0, "#eb6834", "Others")]:
        t, s = km_curve(duration[h[pop].to_numpy() == g], event[h[pop].to_numpy() == g])
        ax.step(t, s, where="post", color=color, linewidth=2, label=label)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("Days since first commit", color="#52514e")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e4e3df", linewidth=0.8)
    ax.legend(frameon=False)
axes[0].set_ylabel("Share not yet abandoned", color="#52514e")
fig.suptitle("RQ3: Kaplan-Meier, skill counted abandoned after 90 quiet days", x=0.01, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(figures_folder / "eval_rq3_survival_by_popularity.png")
plt.close(fig)

# --------------------------------------------------
# 6. Benjamini-Hochberg correction over every test above
# --------------------------------------------------

tests = pd.DataFrame(all_tests).sort_values("p_value").reset_index(drop=True)
m = len(tests)
q_values = tests["p_value"].to_numpy() * m / (np.arange(m) + 1)
tests["q_value_bh"] = np.minimum(np.minimum.accumulate(q_values[::-1])[::-1], 1.0)
tests["significant_q_0.05"] = tests["q_value_bh"] < 0.05
tests.to_csv(results_folder / "all_tests_bh.csv", index=False)

for name, frame in [("DATA QUALITY", dq), ("RQ1", rq1), ("RQ2", rq2), ("RQ3", rq3)]:
    print(f"\n===== {name}")
    for row in frame:
        print(f"{row['item']}: {row['value']}")
print(f"\n{int(tests['significant_q_0.05'].sum())} of {m} tests significant after BH correction")
print("Results saved to:", results_folder)
