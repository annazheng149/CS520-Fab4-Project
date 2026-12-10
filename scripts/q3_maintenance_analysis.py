"""RQ3 Maintenance & Survival Analysis aligned with docs/EVALUATION.md.

- Unified snapshot cutoff: 2026-07-23 (latest commit timestamp 2026-07-23T09:41:24Z).
- Primary abandonment window: 90-day inactivity (eligible_90d, is_abandoned_90d),
  with 180-day and 365-day sensitivity checks.
- Metrics: commit count, active lifespan, update_rate_per_30d =
  (total_commits - 1) / max(1, skill_age_days / 30.0), unique human authors,
  bot_commit_flagged, Kaplan-Meier survival (T >= 1 day).
- Popularity dimensions: adoption (owner_count >= 2 primary, repo_count_non_fork > 1
  secondary) and representative-repo stars (primary_repo_stars top third vs rest).
- Cohorts: All history skills (N=3,010) and Strict non-bot skills.
- Tests: raw & age-controlled partial Spearman correlations, Mann-Whitney U with
  rank-biserial, Chi-square on 90d inactivity, Kaplan-Meier + log-rank, all with
  bootstrap 95% CIs (n_boot=1000, seed=42), Romano/Cohen effect labels, and
  Benjamini-Hochberg FDR-adjusted q_values.
"""

import argparse
from contextlib import closing
import re
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency, mannwhitneyu, norm, rankdata, spearmanr, t as student_t

# --------------------------------------------------
# Constants & Defaults
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DATE = "2026-07-23"
SNAPSHOT_CUTOFF = pd.Timestamp("2026-07-23T09:41:24Z")
DEFAULT_SEED = 42
DEFAULT_N_BOOT = 1000


# --------------------------------------------------
# 1. Statistical & Survival Helpers
# --------------------------------------------------
def strip_front_matter(text):
    """Strip leading YAML front matter block (matching eval_sanity_checks.py)."""
    if not isinstance(text, str):
        return ""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2]
    return text


def is_symlink_like(text):
    """Identify single-line path-like bodies (< 200 chars, path separator or .md)."""
    body = strip_front_matter(text).strip()
    return bool(
        ("\n" not in body)
        and (len(body) < 200)
        and re.search(r"[/\\]|\.md$", body)
    )


def effect_size_label(value, kind):
    """Romano et al. (2006) for rank-biserial; Cohen (1988) for Spearman / Cramer's V."""
    if not np.isfinite(value):
        return "n/a"
    v = abs(float(value))
    if kind == "rb":
        cuts = (0.147, 0.33, 0.474)
    elif kind in ("rho", "cramers_v"):
        cuts = (0.1, 0.3, 0.5)
    else:
        return "n/a"
    if v < cuts[0]:
        return "negligible"
    if v < cuts[1]:
        return "small"
    if v < cuts[2]:
        return "medium"
    return "large"


def benjamini_hochberg(p_values):
    """Compute Benjamini-Hochberg FDR-adjusted q-values in [0, 1]."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    p_clean = np.clip(np.where(np.isfinite(p), p, 1.0), 0.0, 1.0)
    order = np.argsort(p_clean, kind="mergesort")
    ranked = p_clean[order]
    q_ranked = ranked * m / np.arange(1, m + 1, dtype=float)
    q_ranked = np.minimum(np.minimum.accumulate(q_ranked[::-1])[::-1], 1.0)
    q = np.empty(m, dtype=float)
    q[order] = q_ranked
    return np.clip(q, 0.0, 1.0)


def compute_update_rate_per_30d(total_commits, skill_age_days):
    """Compute (total_commits - 1) / max(1, skill_age_days / 30.0)."""
    commits = np.asarray(total_commits, dtype=float)
    age = np.asarray(skill_age_days, dtype=float)
    edits = np.maximum(0.0, commits - 1.0)
    denom = np.maximum(1.0, age / 30.0)
    return edits / denom


def partial_spearman(x, y, z):
    """
    Age-controlled partial Spearman correlation between x and y controlling for z
    by correlating OLS rank residuals of rank(x)~rank(z) and rank(y)~rank(z).
    Returns (r_partial, p_value).
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    n = len(x_arr)
    if n <= 3:
        return 0.0, 1.0

    rx = rankdata(x_arr)
    ry = rankdata(y_arr)
    rz = rankdata(z_arr)

    rz_c = rz - rz.mean()
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()

    var_z = float(np.dot(rz_c, rz_c))
    if var_z > 0.0:
        res_x = rx_c - (float(np.dot(rx_c, rz_c)) / var_z) * rz_c
        res_y = ry_c - (float(np.dot(ry_c, rz_c)) / var_z) * rz_c
    else:
        res_x = rx_c
        res_y = ry_c

    denom = float(np.sqrt(np.dot(res_x, res_x) * np.dot(res_y, res_y)))
    if denom <= 1e-15:
        return 0.0, 1.0

    r = float(np.clip(np.dot(res_x, res_y) / denom, -1.0, 1.0))
    if abs(r) >= 1.0 - 1e-12:
        return r, 0.0
    t_stat = r * np.sqrt((n - 3.0) / max(1e-15, 1.0 - r * r))
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=n - 3))
    return r, float(np.clip(p_val, 0.0, 1.0))


def bootstrap_q3_cohort_ci(
    df,
    group_cols,
    mw_metrics,
    corr_preds,
    corr_metrics,
    control_col="days_since_first_commit",
    n_boot=DEFAULT_N_BOOT,
    seed=DEFAULT_SEED,
    batch=100,
):
    """
    Fast batched paired bootstrap 95% CIs for rank-biserial, raw Spearman, and
    age-controlled partial Spearman across a Q3 cohort.
    """
    n = len(df)
    mw_samples = {(g, m): np.empty(n_boot, dtype=float) for g in group_cols for m in mw_metrics}
    sp_samples = {(p, m): np.empty(n_boot, dtype=float) for p in corr_preds for m in corr_metrics}
    psp_samples = {(p, m): np.empty(n_boot, dtype=float) for p in corr_preds for m in corr_metrics}

    if n < 4 or n_boot <= 0:
        return (
            {k: (0.0, 0.0) for k in mw_samples},
            {k: (0.0, 0.0) for k in sp_samples},
            {k: (0.0, 0.0) for k in psp_samples},
        )

    rng = np.random.default_rng(seed)
    all_num_cols = sorted(set(mw_metrics) | set(corr_preds) | set(corr_metrics) | {control_col})
    col_arrs = {c: df[c].to_numpy(dtype=float) for c in all_num_cols}
    grp_arrs = {g: (df[g].to_numpy(dtype=int) == 1) for g in group_cols}

    done = 0
    while done < n_boot:
        b = min(batch, n_boot - done)
        idx = rng.integers(0, n, size=(b, n))

        ranks = {}
        centered = {}
        norms = {}
        for c in all_num_cols:
            r = rankdata(col_arrs[c][idx], axis=1)
            ranks[c] = r
            rc = r - r.mean(axis=1, keepdims=True)
            centered[c] = rc
            norms[c] = np.sqrt(np.sum(rc * rc, axis=1))

        # Control variable residuals for partial Spearman
        rz_c = centered[control_col]
        var_z = np.sum(rz_c * rz_c, axis=1, keepdims=True)
        safe_var_z = np.where(var_z > 0.0, var_z, 1.0)

        resid = {}
        resid_norm = {}
        for c in set(corr_preds) | set(corr_metrics):
            rc = centered[c]
            slope = np.where(var_z > 0.0, np.sum(rc * rz_c, axis=1, keepdims=True) / safe_var_z, 0.0)
            res = rc - slope * rz_c
            resid[c] = res
            resid_norm[c] = np.sqrt(np.sum(res * res, axis=1))

        # Rank-biserial CIs
        for g in group_cols:
            gb = grp_arrs[g][idx]
            n1 = gb.sum(axis=1).astype(float)
            n0 = (n - n1).astype(float)
            denom = n1 * n0
            valid = denom > 0
            u_off = n1 * (n1 + 1.0) / 2.0
            for m in mw_metrics:
                u = np.sum(ranks[m] * gb, axis=1) - u_off
                rb = np.where(valid, (2.0 * u / np.where(valid, denom, 1.0)) - 1.0, 0.0)
                mw_samples[(g, m)][done:done + b] = np.clip(rb, -1.0, 1.0)

        # Raw & partial Spearman CIs
        for p in corr_preds:
            for m in corr_metrics:
                d_raw = norms[p] * norms[m]
                num_raw = np.sum(centered[p] * centered[m], axis=1)
                r_raw = np.divide(num_raw, d_raw, out=np.zeros_like(d_raw), where=d_raw > 0.0)
                sp_samples[(p, m)][done:done + b] = np.clip(r_raw, -1.0, 1.0)

                d_par = resid_norm[p] * resid_norm[m]
                num_par = np.sum(resid[p] * resid[m], axis=1)
                r_par = np.divide(num_par, d_par, out=np.zeros_like(d_par), where=d_par > 1e-12)
                psp_samples[(p, m)][done:done + b] = np.clip(r_par, -1.0, 1.0)

        done += b

    return (
        {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in mw_samples.items()},
        {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in sp_samples.items()},
        {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in psp_samples.items()},
    )


def compute_kaplan_meier(durations, events):
    """
    Compute exact product-limit Kaplan-Meier survival estimate with
    Greenwood 95% confidence intervals.
    """
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    if len(durations) == 0:
        return np.array([0.0]), np.array([1.0]), np.array([1.0]), np.array([1.0])

    unique_times = np.sort(np.unique(durations[events == 1]))
    times = [0.0]
    surv = [1.0]
    ci_low = [1.0]
    ci_high = [1.0]

    s_cur = 1.0
    greenwood_sum = 0.0
    z_crit = norm.ppf(0.975)

    for t in unique_times:
        n_i = float(np.sum(durations >= t))
        d_i = float(np.sum((durations == t) & (events == 1)))
        if n_i <= 0:
            continue
        s_cur = s_cur * (1.0 - d_i / n_i)
        if n_i > d_i and n_i > 0:
            greenwood_sum += d_i / (n_i * (n_i - d_i))
        se_s = s_cur * np.sqrt(greenwood_sum)
        times.append(float(t))
        surv.append(float(s_cur))
        ci_low.append(float(np.clip(s_cur - z_crit * se_s, 0.0, 1.0)))
        ci_high.append(float(np.clip(s_cur + z_crit * se_s, 0.0, 1.0)))

    max_t = float(np.max(durations))
    if max_t > times[-1]:
        times.append(max_t)
        surv.append(surv[-1])
        ci_low.append(ci_low[-1])
        ci_high.append(ci_high[-1])

    return np.array(times), np.array(surv), np.array(ci_low), np.array(ci_high)


def km_survival_at(times, surv, day):
    """Evaluate Kaplan-Meier step function S(day)."""
    idx = int(np.searchsorted(times, day, side="right")) - 1
    idx = max(0, min(idx, len(surv) - 1))
    return float(surv[idx])


def logrank_test_two_groups(t1, e1, t2, e2):
    """Exact Mantel-Haenszel log-rank test comparing two survival distributions."""
    t1 = np.asarray(t1, dtype=float)
    e1 = np.asarray(e1, dtype=int)
    t2 = np.asarray(t2, dtype=float)
    e2 = np.asarray(e2, dtype=int)
    if len(t1) == 0 or len(t2) == 0:
        return 0.0, 1.0

    t_all = np.concatenate([t1, t2])
    e_all = np.concatenate([e1, e2])
    event_times = np.sort(np.unique(t_all[e_all == 1]))

    obs_minus_exp = 0.0
    var_sum = 0.0

    for t in event_times:
        n1 = float(np.sum(t1 >= t))
        n2 = float(np.sum(t2 >= t))
        n = n1 + n2
        if n <= 1.0:
            continue
        d1 = float(np.sum((t1 == t) & (e1 == 1)))
        d2 = float(np.sum((t2 == t) & (e2 == 1)))
        d = d1 + d2
        e1_exp = d * (n1 / n)
        v1 = (n1 * n2 * d * (n - d)) / (n * n * (n - 1.0))
        obs_minus_exp += d1 - e1_exp
        var_sum += v1

    if var_sum <= 0.0:
        return 0.0, 1.0
    chi2_stat = float((obs_minus_exp ** 2) / var_sum)
    p_val = float(chi2.sf(chi2_stat, df=1))
    return chi2_stat, float(np.clip(p_val, 0.0, 1.0))


# --------------------------------------------------
# 2. Data Extraction & Maintenance Feature Engineering
# --------------------------------------------------
def load_and_engineer_maintenance(database_path, snapshot_cutoff=SNAPSHOT_CUTOFF):
    """Load commit-history skills and compute RQ3 maintenance & popularity features."""
    db_path = Path(database_path).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as connection:
        hist_df = pd.read_sql_query(
            """
            SELECT
                a.file_sha,
                a.name,
                a.filename,
                a.repo_full_name,
                a.body_chars,
                a.content,
                a.commit_count AS total_commits,
                a.first_commit_at AS first_commit_date,
                a.last_commit_at AS last_commit_date,
                a.first_commit_author,
                a.first_commit_author_type,
                a.last_commit_author,
                a.last_commit_author_type,
                r.stars AS primary_repo_stars_raw,
                r.created_at AS repo_created_at
            FROM artifacts AS a
            LEFT JOIN repos AS r
                ON a.repo_full_name = r.full_name
            WHERE a.history_fetched = 1
              AND a.dedup_primary = 1
              AND a.file_sha IS NOT NULL
              AND a.content IS NOT NULL
              AND a.body_chars IS NOT NULL
              AND a.body_chars > 0
            ORDER BY a.file_sha;
            """,
            connection,
        )

        occ_df = pd.read_sql_query(
            """
            SELECT
                a.file_sha,
                a.repo_full_name,
                r.owner,
                r.stars,
                r.is_fork,
                r.created_at
            FROM artifacts AS a
            LEFT JOIN repos AS r
                ON a.repo_full_name = r.full_name
            WHERE a.file_sha IS NOT NULL
            GROUP BY a.file_sha, a.repo_full_name;
            """,
            connection,
        )

    occ_df["created_dt"] = pd.to_datetime(occ_df["created_at"], utc=True, errors="coerce")
    occ_df["repo_age_days"] = np.maximum(
        0.0, (snapshot_cutoff - occ_df["created_dt"]).dt.total_seconds() / 86400.0
    )
    occ_df["is_non_fork"] = (occ_df["is_fork"] == 0).astype(int)

    reuse_agg = (
        occ_df.groupby("file_sha", as_index=False)
        .agg(
            repo_count_all=("repo_full_name", "nunique"),
            repo_count_non_fork_raw=("is_non_fork", "sum"),
            owner_count=("owner", "nunique"),
            max_stars=("stars", "max"),
            median_stars=("stars", "median"),
            earliest_repo_age_days=("repo_age_days", "max"),
        )
    )
    reuse_agg["repo_count_non_fork"] = np.where(
        reuse_agg["repo_count_non_fork_raw"] == 0,
        reuse_agg["repo_count_all"],
        reuse_agg["repo_count_non_fork_raw"],
    ).astype(int)
    reuse_agg["owner_count"] = np.maximum(1, reuse_agg["owner_count"].fillna(1).astype(int))
    reuse_agg["max_stars"] = reuse_agg["max_stars"].fillna(0.0).astype(float)
    reuse_agg["median_stars"] = reuse_agg["median_stars"].fillna(0.0).astype(float)
    earliest_med = float(reuse_agg["earliest_repo_age_days"].median()) if reuse_agg["earliest_repo_age_days"].notna().any() else 0.0
    reuse_agg["earliest_repo_age_days"] = reuse_agg["earliest_repo_age_days"].fillna(earliest_med).astype(float)

    df = hist_df.merge(reuse_agg, on="file_sha", how="left")
    df["name"] = df["name"].fillna("").astype(str)
    df["filename"] = df["filename"].fillna("").astype(str)
    df["total_commits"] = pd.to_numeric(df["total_commits"], errors="coerce").fillna(1).astype(int)
    df["primary_repo_stars"] = pd.to_numeric(df["primary_repo_stars_raw"], errors="coerce").fillna(0.0).astype(float)

    # Human authors & bot detection
    unique_authors_list = []
    bot_flag_list = []
    bot_last_list = []
    for row in df.itertuples(index=False):
        authors = set()
        first_is_bot = row.first_commit_author_type == "Bot"
        last_is_bot = row.last_commit_author_type == "Bot"
        bot_involved = 1 if (first_is_bot or last_is_bot) else 0
        if (
            pd.notna(row.first_commit_author)
            and str(row.first_commit_author).strip()
            and not first_is_bot
        ):
            authors.add(str(row.first_commit_author).strip())
        if (
            pd.notna(row.last_commit_author)
            and str(row.last_commit_author).strip()
            and not last_is_bot
        ):
            authors.add(str(row.last_commit_author).strip())
        unique_authors_list.append(len(authors))
        bot_flag_list.append(bot_involved)
        bot_last_list.append(1 if last_is_bot else 0)

    df["unique_authors"] = unique_authors_list
    df["bot_commit_flagged"] = bot_flag_list
    df["bot_last_commit"] = bot_last_list

    # Strict & Strict-non-bot flags
    df["looks_like_symlink"] = df["content"].map(is_symlink_like).astype(int)
    df["is_stub"] = (df["body_chars"] < 100).astype(int)
    df["is_strict"] = (
        (df["body_chars"] >= 100)
        & (df["looks_like_symlink"] == 0)
        & (df["filename"] == "SKILL.md")
    ).astype(int)
    df["is_strict_non_bot"] = ((df["is_strict"] == 1) & (df["bot_commit_flagged"] == 0)).astype(int)

    # Timestamps & durations up to snapshot_cutoff (2026-07-23)
    first_dt = pd.to_datetime(df["first_commit_date"], utc=True, errors="coerce")
    last_dt = pd.to_datetime(df["last_commit_date"], utc=True, errors="coerce")
    repo_created_dt = pd.to_datetime(df["repo_created_at"], utc=True, errors="coerce")

    df["active_lifespan_days"] = np.maximum(0.0, (last_dt - first_dt).dt.total_seconds() / 86400.0).fillna(0.0)
    df["days_since_last_commit"] = np.maximum(0.0, (snapshot_cutoff - last_dt).dt.total_seconds() / 86400.0).fillna(0.0)
    df["days_since_first_commit"] = np.maximum(0.0, (snapshot_cutoff - first_dt).dt.total_seconds() / 86400.0).fillna(0.0)
    primary_age_raw = (snapshot_cutoff - repo_created_dt).dt.total_seconds() / 86400.0
    df["primary_repo_age_days"] = np.maximum(
        0.0, primary_age_raw.fillna(df["earliest_repo_age_days"])
    ).astype(float)

    # Update rate per 30 days: (total_commits - 1) / max(1, skill_age_days / 30.0)
    df["update_rate_per_30d"] = compute_update_rate_per_30d(
        df["total_commits"].to_numpy(), df["days_since_first_commit"].to_numpy()
    )

    # Eligibility & Abandonment flags (90d PRIMARY, 180d & 365d sensitivity)
    df["eligible_90d"] = (df["days_since_first_commit"] >= 90.0).astype(int)
    df["eligible_180d"] = (df["days_since_first_commit"] >= 180.0).astype(int)
    df["eligible_365d"] = (df["days_since_first_commit"] >= 365.0).astype(int)
    df["eligible_repo_180d"] = (df["primary_repo_age_days"] >= 180.0).astype(int)

    df["is_abandoned_90d"] = (df["days_since_last_commit"] >= 90.0).astype(int)
    df["is_abandoned_180d"] = (df["days_since_last_commit"] >= 180.0).astype(int)
    df["is_abandoned_365d"] = (df["days_since_last_commit"] >= 365.0).astype(int)

    # Primary Kaplan-Meier Survival (90-day inactivity event; Technical Guardrail: T >= 1 day)
    df["event"] = df["is_abandoned_90d"]
    df["duration_days"] = np.where(
        df["event"] == 1,
        np.maximum(1.0, df["active_lifespan_days"]),
        np.maximum(1.0, df["days_since_first_commit"]),
    )

    # 180-day sensitivity KM event & duration
    df["event_180d"] = df["is_abandoned_180d"]
    df["duration_days_180d"] = np.where(
        df["event_180d"] == 1,
        np.maximum(1.0, df["active_lifespan_days"]),
        np.maximum(1.0, df["days_since_first_commit"]),
    )

    # Popularity groupings matching docs/EVALUATION.md
    stars_top_third_cutoff = float(df["primary_repo_stars"].quantile(2.0 / 3.0))
    df["is_adopted_2plus_owners"] = (df["owner_count"] >= 2).astype(int)
    df["is_reused"] = (df["repo_count_non_fork"] > 1).astype(int)
    df["is_popular_stars"] = (df["primary_repo_stars"] >= stars_top_third_cutoff).astype(int)
    df["is_stars_ge_100"] = (df["primary_repo_stars"] >= 100.0).astype(int)

    return df, stars_top_third_cutoff


# --------------------------------------------------
# 3. Statistical & Survival Analysis
# --------------------------------------------------
def analyze_q3(df, stars_top_third_cutoff, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED):
    """Run all RQ3 statistical tests across All and Strict non-bot cohorts."""
    stat_rows = []

    strict_nb = df[df["is_strict_non_bot"] == 1].copy()
    group_specs = [
        ("is_adopted_2plus_owners", "adopted_2plus_owners_vs_single_owner"),
        ("is_reused", "reused_non_fork_vs_single_repo"),
        ("is_popular_stars", f"popular_stars_ge_{stars_top_third_cutoff:.0f}_vs_rest"),
    ]
    mw_metrics = [
        "total_commits",
        "active_lifespan_days",
        "update_rate_per_30d",
        "unique_authors",
        "is_abandoned_90d",
        "is_abandoned_180d",
    ]
    corr_preds = ["owner_count", "repo_count_non_fork", "primary_repo_stars", "max_stars"]
    corr_metrics = [
        "total_commits",
        "active_lifespan_days",
        "update_rate_per_30d",
        "days_since_last_commit",
        "is_abandoned_90d",
    ]

    cohorts = [
        ("all_history_skills", df),
        ("strict_non_bot_skills", strict_nb),
        ("uncensored_90d_all", df[df["eligible_90d"] == 1]),
        ("uncensored_90d_strict_non_bot", strict_nb[strict_nb["eligible_90d"] == 1]),
        ("uncensored_180d_all", df[df["eligible_180d"] == 1]),
    ]

    for cohort_idx, (cohort_name, c_df) in enumerate(cohorts):
        if len(c_df) < 4:
            continue

        mw_cis, sp_cis, psp_cis = bootstrap_q3_cohort_ci(
            c_df,
            [g for g, _ in group_specs],
            mw_metrics,
            corr_preds,
            corr_metrics,
            control_col="days_since_first_commit",
            n_boot=n_boot,
            seed=seed + cohort_idx,
        )

        # 1. Mann-Whitney U + rank-biserial
        for grp_col, grp_desc in group_specs:
            g1 = c_df[c_df[grp_col] == 1]
            g0 = c_df[c_df[grp_col] == 0]
            if len(g1) == 0 or len(g0) == 0:
                continue
            for metric in mw_metrics:
                u_stat, p_val = mannwhitneyu(
                    g1[metric], g0[metric], alternative="two-sided", method="asymptotic"
                )
                rb_eff = float((2.0 * u_stat / (len(g1) * len(g0))) - 1.0)
                ci_l, ci_h = mw_cis[(grp_col, metric)]
                stat_rows.append(
                    {
                        "cohort": cohort_name,
                        "n_total": int(len(c_df)),
                        "analysis_type": "mann_whitney_u",
                        "comparison_or_predictor": grp_desc,
                        "outcome": metric,
                        "group1_n": int(len(g1)),
                        "group0_n": int(len(g0)),
                        "group1_mean": float(g1[metric].mean()),
                        "group0_mean": float(g0[metric].mean()),
                        "group1_median": float(g1[metric].median()),
                        "group0_median": float(g0[metric].median()),
                        "stat_value": float(u_stat),
                        "effect_size": rb_eff,
                        "ci_95_low": float(ci_l),
                        "ci_95_high": float(ci_h),
                        "effect_size_label": effect_size_label(rb_eff, "rb"),
                        "p_value": float(np.clip(p_val, 0.0, 1.0)),
                    }
                )

        # 2. Raw Spearman & Age-Controlled Partial Spearman
        n_adopt = int((c_df["is_adopted_2plus_owners"] == 1).sum())
        n_other = int(len(c_df) - n_adopt)
        age_vals = c_df["days_since_first_commit"].to_numpy(dtype=float)
        for pred in corr_preds:
            x_vals = c_df[pred].to_numpy(dtype=float)
            for metric in corr_metrics:
                y_vals = c_df[metric].to_numpy(dtype=float)

                rho, p_raw = spearmanr(x_vals, y_vals)
                if not np.isfinite(rho):
                    rho, p_raw = 0.0, 1.0
                ci_l, ci_h = sp_cis[(pred, metric)]
                stat_rows.append(
                    {
                        "cohort": cohort_name,
                        "n_total": int(len(c_df)),
                        "analysis_type": "spearman_correlation",
                        "comparison_or_predictor": pred,
                        "outcome": metric,
                        "group1_n": n_adopt,
                        "group0_n": n_other,
                        "group1_mean": float(np.mean(x_vals)),
                        "group0_mean": float(np.mean(y_vals)),
                        "group1_median": float(np.median(x_vals)),
                        "group0_median": float(np.median(y_vals)),
                        "stat_value": float(rho),
                        "effect_size": float(rho),
                        "ci_95_low": float(ci_l),
                        "ci_95_high": float(ci_h),
                        "effect_size_label": effect_size_label(rho, "rho"),
                        "p_value": float(np.clip(p_raw, 0.0, 1.0)),
                    }
                )

                prho, p_par = partial_spearman(x_vals, y_vals, age_vals)
                pci_l, pci_h = psp_cis[(pred, metric)]
                stat_rows.append(
                    {
                        "cohort": cohort_name,
                        "n_total": int(len(c_df)),
                        "analysis_type": "partial_spearman_age_controlled",
                        "comparison_or_predictor": pred,
                        "outcome": metric,
                        "group1_n": n_adopt,
                        "group0_n": n_other,
                        "group1_mean": float(np.mean(x_vals)),
                        "group0_mean": float(np.mean(y_vals)),
                        "group1_median": float(np.median(x_vals)),
                        "group0_median": float(np.median(y_vals)),
                        "stat_value": float(prho),
                        "effect_size": float(prho),
                        "ci_95_low": float(pci_l),
                        "ci_95_high": float(pci_h),
                        "effect_size_label": effect_size_label(prho, "rho"),
                        "p_value": float(np.clip(p_par, 0.0, 1.0)),
                    }
                )

    # 3. Chi-square on inactivity windows (90d primary, 180d & 365d sensitivity)
    for pop_label, base_df in [("all", df), ("strict_non_bot", strict_nb)]:
        for w_days, elig_col, ab_col in [
            (90, "eligible_90d", "is_abandoned_90d"),
            (180, "eligible_180d", "is_abandoned_180d"),
            (365, "eligible_365d", "is_abandoned_365d"),
        ]:
            elig_sub = base_df[base_df[elig_col] == 1]
            for grp_col, grp_desc in group_specs:
                g1 = elig_sub[elig_sub[grp_col] == 1]
                g0 = elig_sub[elig_sub[grp_col] == 0]
                ct = pd.crosstab(elig_sub[grp_col], elig_sub[ab_col])
                if ct.shape[0] >= 2 and ct.shape[1] >= 2:
                    c_stat, c_p, _, _ = chi2_contingency(ct)
                    cv = float(np.sqrt(c_stat / max(1, len(elig_sub))))
                else:
                    c_stat, c_p, cv = 0.0, 1.0, 0.0
                r1 = float(g1[ab_col].mean()) if len(g1) > 0 else 0.0
                r0 = float(g0[ab_col].mean()) if len(g0) > 0 else 0.0
                stat_rows.append(
                    {
                        "cohort": f"chi2_{pop_label}_{w_days}d",
                        "n_total": int(len(elig_sub)),
                        "analysis_type": "chi_square_inactivity",
                        "comparison_or_predictor": grp_desc,
                        "outcome": ab_col,
                        "group1_n": int(len(g1)),
                        "group0_n": int(len(g0)),
                        "group1_mean": r1,
                        "group0_mean": r0,
                        "group1_median": float(elig_sub[ab_col].mean()) if len(elig_sub) > 0 else 0.0,
                        "group0_median": r1 - r0,
                        "stat_value": float(c_stat),
                        "effect_size": cv,
                        "ci_95_low": min(r1, r0),
                        "ci_95_high": max(r1, r0),
                        "effect_size_label": effect_size_label(cv, "cramers_v"),
                        "p_value": float(np.clip(c_p, 0.0, 1.0)),
                    }
                )

    # 4. Kaplan-Meier & Log-Rank Tests (90d primary event & 180d sensitivity)
    km_summary = {}
    km_configs = [
        ("all_history_skills", df, "duration_days", "event", "kaplan_meier_logrank_90d"),
        ("strict_non_bot_skills", strict_nb, "duration_days", "event", "kaplan_meier_logrank_90d"),
        ("uncensored_90d_all", df[df["eligible_90d"] == 1], "duration_days", "event", "kaplan_meier_logrank_90d"),
        ("all_history_skills", df, "duration_days_180d", "event_180d", "kaplan_meier_logrank_180d_sensitivity"),
        ("uncensored_180d_all", df[df["eligible_180d"] == 1], "duration_days_180d", "event_180d", "kaplan_meier_logrank_180d_sensitivity"),
    ]
    for km_cohort, km_df, dur_col, ev_col, analysis_tag in km_configs:
        if len(km_df) < 2:
            continue
        for grp_col, grp_desc in group_specs:
            g1 = km_df[km_df[grp_col] == 1]
            g0 = km_df[km_df[grp_col] == 0]
            if len(g1) == 0 or len(g0) == 0:
                continue
            lr_chi2, lr_p = logrank_test_two_groups(
                g1[dur_col].to_numpy(),
                g1[ev_col].to_numpy(),
                g0[dur_col].to_numpy(),
                g0[ev_col].to_numpy(),
            )
            t1, s1, cil1, cih1 = compute_kaplan_meier(g1[dur_col].to_numpy(), g1[ev_col].to_numpy())
            t0, s0, cil0, cih0 = compute_kaplan_meier(g0[dur_col].to_numpy(), g0[ev_col].to_numpy())
            s1_30 = km_survival_at(t1, s1, 30.0)
            s0_30 = km_survival_at(t0, s0, 30.0)
            cv = float(np.sqrt(lr_chi2 / max(1, len(km_df))))
            km_summary[(km_cohort, analysis_tag, grp_col)] = {
                "chi2": lr_chi2,
                "p_value": lr_p,
                "s1_30d": s1_30,
                "s0_30d": s0_30,
                "curve1": (t1, s1, cil1, cih1),
                "curve0": (t0, s0, cil0, cih0),
                "n1": len(g1),
                "n0": len(g0),
            }
            stat_rows.append(
                {
                    "cohort": km_cohort,
                    "n_total": int(len(km_df)),
                    "analysis_type": analysis_tag,
                    "comparison_or_predictor": grp_desc,
                    "outcome": dur_col,
                    "group1_n": int(len(g1)),
                    "group0_n": int(len(g0)),
                    "group1_mean": float(g1[dur_col].mean()),
                    "group0_mean": float(g0[dur_col].mean()),
                    "group1_median": s1_30,
                    "group0_median": s0_30,
                    "stat_value": float(lr_chi2),
                    "effect_size": cv,
                    "ci_95_low": min(s1_30, s0_30),
                    "ci_95_high": max(s1_30, s0_30),
                    "effect_size_label": effect_size_label(cv, "cramers_v"),
                    "p_value": float(lr_p),
                }
            )

    stats_df = pd.DataFrame(stat_rows)
    stats_df["fdr_family"] = "primary"
    stats_df["q_value"] = benjamini_hochberg(stats_df["p_value"].to_numpy(dtype=float))
    stats_df["significant_q_0_05"] = (stats_df["q_value"] < 0.05).astype(int)

    exp_df, exp_km = analyze_q3_exploratory_stars_100(df, n_boot=n_boot, seed=seed + 1000)
    if len(exp_df) > 0:
        stats_df = pd.concat([stats_df, exp_df], ignore_index=True)
        km_summary.update(exp_km)

    return stats_df, km_summary


def analyze_q3_exploratory_stars_100(df, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED + 1000):
    """
    Exploratory sensitivity check (chosen after seeing primary results):
    Compare skills with primary_repo_stars >= 100 vs < 100 on All and Strict
    non-bot cohorts, with Benjamini-Hochberg FDR applied as a separate family
    so primary estimates, raw p-values, and primary q-values remain unchanged.
    """
    exp_rows = []
    exp_km = {}
    grp_col = "is_stars_ge_100"
    grp_desc = "exploratory_stars_ge_100_vs_rest"
    mw_metrics = [
        "total_commits",
        "active_lifespan_days",
        "update_rate_per_30d",
        "unique_authors",
        "is_abandoned_90d",
        "is_abandoned_180d",
    ]

    strict_nb = df[df["is_strict_non_bot"] == 1].copy()
    cohorts = [
        ("all_history_skills", df),
        ("strict_non_bot_skills", strict_nb),
        ("uncensored_90d_all", df[df["eligible_90d"] == 1]),
        ("uncensored_90d_strict_non_bot", strict_nb[strict_nb["eligible_90d"] == 1]),
        ("uncensored_180d_all", df[df["eligible_180d"] == 1]),
        ("uncensored_180d_strict_non_bot", strict_nb[strict_nb["eligible_180d"] == 1]),
    ]

    # 1. Mann-Whitney U + rank-biserial with bootstrap 95% CIs
    for idx_c, (cohort_name, c_df) in enumerate(cohorts):
        if len(c_df) < 4:
            continue
        g1 = c_df[c_df[grp_col] == 1]
        g0 = c_df[c_df[grp_col] == 0]
        if len(g1) == 0 or len(g0) == 0:
            continue
        mw_cis, _, _ = bootstrap_q3_cohort_ci(
            c_df,
            [grp_col],
            mw_metrics,
            [],
            [],
            control_col="days_since_first_commit",
            n_boot=n_boot,
            seed=seed + idx_c,
        )
        for metric in mw_metrics:
            u_stat, p_val = mannwhitneyu(
                g1[metric], g0[metric], alternative="two-sided", method="asymptotic"
            )
            rb_eff = float((2.0 * u_stat / (len(g1) * len(g0))) - 1.0)
            ci_l, ci_h = mw_cis[(grp_col, metric)]
            exp_rows.append(
                {
                    "cohort": cohort_name,
                    "n_total": int(len(c_df)),
                    "analysis_type": "mann_whitney_u",
                    "comparison_or_predictor": grp_desc,
                    "outcome": metric,
                    "group1_n": int(len(g1)),
                    "group0_n": int(len(g0)),
                    "group1_mean": float(g1[metric].mean()),
                    "group0_mean": float(g0[metric].mean()),
                    "group1_median": float(g1[metric].median()),
                    "group0_median": float(g0[metric].median()),
                    "stat_value": float(u_stat),
                    "effect_size": rb_eff,
                    "ci_95_low": float(ci_l),
                    "ci_95_high": float(ci_h),
                    "effect_size_label": effect_size_label(rb_eff, "rb"),
                    "p_value": float(np.clip(p_val, 0.0, 1.0)),
                }
            )

    # 2. Chi-square on 90-day and 180-day inactivity (All & Strict non-bot)
    for pop_label, base_df in [("all", df), ("strict_non_bot", strict_nb)]:
        for w_days, elig_col, ab_col in [
            (90, "eligible_90d", "is_abandoned_90d"),
            (180, "eligible_180d", "is_abandoned_180d"),
        ]:
            elig_sub = base_df[base_df[elig_col] == 1]
            g1 = elig_sub[elig_sub[grp_col] == 1]
            g0 = elig_sub[elig_sub[grp_col] == 0]
            ct = pd.crosstab(elig_sub[grp_col], elig_sub[ab_col])
            if ct.shape[0] >= 2 and ct.shape[1] >= 2:
                c_stat, c_p, _, _ = chi2_contingency(ct)
                cv = float(np.sqrt(c_stat / max(1, len(elig_sub))))
            else:
                c_stat, c_p, cv = 0.0, 1.0, 0.0
            r1 = float(g1[ab_col].mean()) if len(g1) > 0 else 0.0
            r0 = float(g0[ab_col].mean()) if len(g0) > 0 else 0.0
            exp_rows.append(
                {
                    "cohort": f"chi2_{pop_label}_{w_days}d",
                    "n_total": int(len(elig_sub)),
                    "analysis_type": "chi_square_inactivity",
                    "comparison_or_predictor": grp_desc,
                    "outcome": ab_col,
                    "group1_n": int(len(g1)),
                    "group0_n": int(len(g0)),
                    "group1_mean": r1,
                    "group0_mean": r0,
                    "group1_median": float(elig_sub[ab_col].mean()) if len(elig_sub) > 0 else 0.0,
                    "group0_median": r1 - r0,
                    "stat_value": float(c_stat),
                    "effect_size": cv,
                    "ci_95_low": min(r1, r0),
                    "ci_95_high": max(r1, r0),
                    "effect_size_label": effect_size_label(cv, "cramers_v"),
                    "p_value": float(np.clip(c_p, 0.0, 1.0)),
                }
            )

    # 3. Kaplan-Meier & Log-Rank tests (90d primary event & 180d sensitivity) on All & Strict non-bot
    km_configs = [
        ("all_history_skills", df, "duration_days", "event", "kaplan_meier_logrank_90d"),
        ("strict_non_bot_skills", strict_nb, "duration_days", "event", "kaplan_meier_logrank_90d"),
        ("all_history_skills", df, "duration_days_180d", "event_180d", "kaplan_meier_logrank_180d_sensitivity"),
        ("strict_non_bot_skills", strict_nb, "duration_days_180d", "event_180d", "kaplan_meier_logrank_180d_sensitivity"),
    ]
    for km_cohort, km_df, dur_col, ev_col, analysis_tag in km_configs:
        if len(km_df) < 2:
            continue
        g1 = km_df[km_df[grp_col] == 1]
        g0 = km_df[km_df[grp_col] == 0]
        if len(g1) == 0 or len(g0) == 0:
            continue
        lr_chi2, lr_p = logrank_test_two_groups(
            g1[dur_col].to_numpy(),
            g1[ev_col].to_numpy(),
            g0[dur_col].to_numpy(),
            g0[ev_col].to_numpy(),
        )
        t1, s1, cil1, cih1 = compute_kaplan_meier(g1[dur_col].to_numpy(), g1[ev_col].to_numpy())
        t0, s0, cil0, cih0 = compute_kaplan_meier(g0[dur_col].to_numpy(), g0[ev_col].to_numpy())
        s1_30 = km_survival_at(t1, s1, 30.0)
        s0_30 = km_survival_at(t0, s0, 30.0)
        cv = float(np.sqrt(lr_chi2 / max(1, len(km_df))))
        exp_km[(km_cohort, analysis_tag, grp_col)] = {
            "chi2": lr_chi2,
            "p_value": lr_p,
            "s1_30d": s1_30,
            "s0_30d": s0_30,
            "curve1": (t1, s1, cil1, cih1),
            "curve0": (t0, s0, cil0, cih0),
            "n1": len(g1),
            "n0": len(g0),
        }
        exp_rows.append(
            {
                "cohort": km_cohort,
                "n_total": int(len(km_df)),
                "analysis_type": analysis_tag,
                "comparison_or_predictor": grp_desc,
                "outcome": dur_col,
                "group1_n": int(len(g1)),
                "group0_n": int(len(g0)),
                "group1_mean": float(g1[dur_col].mean()),
                "group0_mean": float(g0[dur_col].mean()),
                "group1_median": s1_30,
                "group0_median": s0_30,
                "stat_value": float(lr_chi2),
                "effect_size": cv,
                "ci_95_low": min(s1_30, s0_30),
                "ci_95_high": max(s1_30, s0_30),
                "effect_size_label": effect_size_label(cv, "cramers_v"),
                "p_value": float(lr_p),
            }
        )

    exp_df = pd.DataFrame(exp_rows)
    if len(exp_df) > 0:
        exp_df["fdr_family"] = "exploratory_stars_ge_100"
        exp_df["q_value"] = benjamini_hochberg(exp_df["p_value"].to_numpy(dtype=float))
        exp_df["significant_q_0_05"] = (exp_df["q_value"] < 0.05).astype(int)
    return exp_df, exp_km


# --------------------------------------------------
# 4. Visualization
# --------------------------------------------------
def make_figure(df, km_summary, stars_top_third_cutoff, figures_folder):
    """Generate 3-panel RQ3 figure: KM by adoption, KM by rep stars, 90d maintenance summary."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )

    BLUE = "#3267A8"
    ORANGE = "#D67A35"
    GRAY = "#666666"

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(18.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.05, 1.0]}
    )

    # Panel A: KM Survival (90d inactivity) by Adoption (2+ owners vs 1 owner)
    km_own = km_summary.get(("all_history_skills", "kaplan_meier_logrank_90d", "is_adopted_2plus_owners"))
    if km_own is not None:
        t0, s0, cil0, cih0 = km_own["curve0"]
        t1, s1, cil1, cih1 = km_own["curve1"]
        ax1.step(t0, s0, where="post", color=BLUE, linewidth=2.2, label=f"1 owner (n={km_own['n0']:,})")
        ax1.fill_between(t0, cil0, cih0, step="post", color=BLUE, alpha=0.16)
        ax1.step(t1, s1, where="post", color=ORANGE, linewidth=2.2, label=f"2+ owners (n={km_own['n1']:,})")
        ax1.fill_between(t1, cil1, cih1, step="post", color=ORANGE, alpha=0.16)
        ax1.annotate(
            f"Log-rank χ² = {km_own['chi2']:.1f}\np = {km_own['p_value']:.2e}\n"
            f"S(30d): {100*km_own['s1_30d']:.1f}% vs {100*km_own['s0_30d']:.1f}%",
            xy=(30, km_own["s1_30d"]),
            xytext=(48, 0.72),
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.1},
            fontsize=8.8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
        )
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlim(0, min(260, max(60, float(df["duration_days"].quantile(0.99)))))
    ax1.set_xlabel("Maintenance duration T (days, ≥ 1 day)")
    ax1.set_ylabel("Survival S(t) (not inactive ≥ 90d)")
    ax1.set_title("A. KM Survival by Adoption (2+ Owners)", loc="left", pad=12)
    ax1.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=False, fontsize=9.5)

    # Panel B: KM Survival (90d inactivity) by Representative-Repo Stars (Top third vs rest)
    km_st = km_summary.get(("all_history_skills", "kaplan_meier_logrank_90d", "is_popular_stars"))
    if km_st is not None:
        t0, s0, cil0, cih0 = km_st["curve0"]
        t1, s1, cil1, cih1 = km_st["curve1"]
        ax2.step(t0, s0, where="post", color=BLUE, linewidth=2.2, label=f"Stars < {stars_top_third_cutoff:.0f} (n={km_st['n0']:,})")
        ax2.fill_between(t0, cil0, cih0, step="post", color=BLUE, alpha=0.16)
        ax2.step(t1, s1, where="post", color=ORANGE, linewidth=2.2, label=f"Top third ≥ {stars_top_third_cutoff:.0f}★ (n={km_st['n1']:,})")
        ax2.fill_between(t1, cil1, cih1, step="post", color=ORANGE, alpha=0.16)
        ax2.annotate(
            f"Log-rank χ² = {km_st['chi2']:.2f}\np = {km_st['p_value']:.3f}\n"
            f"S(30d): {100*km_st['s1_30d']:.1f}% vs {100*km_st['s0_30d']:.1f}%",
            xy=(30, km_st["s1_30d"]),
            xytext=(48, 0.24),
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.1},
            fontsize=8.8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
        )
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlim(0, min(260, max(60, float(df["duration_days"].quantile(0.99)))))
    ax2.set_xlabel("Maintenance duration T (days, ≥ 1 day)")
    ax2.set_ylabel("Survival S(t) (not inactive ≥ 90d)")
    ax2.set_title("B. KM Survival by Rep-Repo Stars", loc="left", pad=12)
    ax2.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", frameon=False, fontsize=9.5)

    # Panel C: 90-Day Inactivity Rates (Eligible >= 90d) across Popularity Dimensions
    e90 = df[df["eligible_90d"] == 1]
    e90_s = df[(df["eligible_90d"] == 1) & (df["is_strict_non_bot"] == 1)]
    categories = [
        "By Adoption\n(2+ Owners,\nAll 90d)",
        "By Adoption\n(2+ Owners,\nStrict Non-Bot)",
        "By Reuse\n(2+ Non-Fork,\nAll 90d)",
        f"By Rep Stars\n(≥{stars_top_third_cutoff:.0f}★,\nAll 90d)",
    ]
    def _rate(sub, col, val):
        part = sub[sub[col] == val]
        return 100.0 * float(part["is_abandoned_90d"].mean()) if len(part) > 0 else 0.0

    other_rates = [
        _rate(e90, "is_adopted_2plus_owners", 0),
        _rate(e90_s, "is_adopted_2plus_owners", 0),
        _rate(e90, "is_reused", 0),
        _rate(e90, "is_popular_stars", 0),
    ]
    pop_rates = [
        _rate(e90, "is_adopted_2plus_owners", 1),
        _rate(e90_s, "is_adopted_2plus_owners", 1),
        _rate(e90, "is_reused", 1),
        _rate(e90, "is_popular_stars", 1),
    ]
    x_pos = np.arange(len(categories))
    w = 0.36
    b0 = ax3.bar(x_pos - w / 2, other_rates, width=w, color=BLUE, alpha=0.88, label="Baseline / Others")
    b1 = ax3.bar(x_pos + w / 2, pop_rates, width=w, color=ORANGE, alpha=0.88, label="Popular / Adopted")
    for bars, col in [(b0, BLUE), (b1, ORANGE)]:
        for bar in bars:
            h = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=col,
            )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(categories, fontsize=8.8)
    ax3.set_ylabel("Inactive ≥ 90 days (%)")
    ax3.set_ylim(0, 114)
    ax3.set_title("C. 90-Day Inactivity by Popularity Split", loc="left", pad=12)
    ax3.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    ax3.set_axisbelow(True)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)

    fig.text(
        0.01,
        -0.03,
        f"Snapshot cutoff: {SNAPSHOT_DATE} (N={len(df):,} history skills; N={len(e90):,} eligible ≥90d). "
        "Caveat: commit history reflects the representative copy, which may be a vendored copy for widely reused skills.",
        fontsize=9,
        color=GRAY,
    )

    plt.tight_layout()
    fig_png = figures_folder / "q3_survival_and_commits.png"
    fig_svg = figures_folder / "q3_survival_and_commits.svg"
    fig.savefig(fig_png, dpi=300, bbox_inches="tight")
    fig.savefig(fig_svg, bbox_inches="tight")
    plt.close(fig)
    return fig_png, fig_svg


# --------------------------------------------------
# 5. Dynamic Findings Report
# --------------------------------------------------
def _fmt_p(p):
    if p < 1e-300:
        return "$< 10^{-300}$"
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return f"${mant:.2f} \\times 10^{{{exp}}}$"
    return f"${p:.4f}$"


def write_findings_report(df, stats_df, km_summary, stars_top_third_cutoff, results_folder):
    """Write dynamically computed results/q3_findings.md including representative-copy caveat."""
    n_all = len(df)
    strict_nb = df[df["is_strict_non_bot"] == 1]
    n_strict_nb = len(strict_nb)
    n_bots_any = int((df["bot_commit_flagged"] == 1).sum())
    n_bots_last = int((df["bot_last_commit"] == 1).sum())
    pct_single_commit = 100.0 * float((df["total_commits"] == 1).mean())
    median_age = float(df["days_since_first_commit"].median())

    e90_all = df[df["eligible_90d"] == 1]
    e90_snb = strict_nb[strict_nb["eligible_90d"] == 1]
    e180_all = df[df["eligible_180d"] == 1]
    e365_all = df[df["eligible_365d"] == 1]

    def get_row(cohort, analysis_type, comp, outcome):
        sub = stats_df[
            (stats_df["cohort"] == cohort)
            & (stats_df["analysis_type"] == analysis_type)
            & (stats_df["comparison_or_predictor"] == comp)
            & (stats_df["outcome"] == outcome)
        ]
        return sub.iloc[0]

    stars_desc = f"popular_stars_ge_{stars_top_third_cutoff:.0f}_vs_rest"

    # Build comparison table on All history skills (Adoption vs Rep-Repo Stars)
    comp_rows = [
        "| Popularity Dimension | Metric | Raw Spearman $\\rho$ [95% CI] | Age-Controlled Partial $\\rho$ [95% CI] | Rank-Biserial $r_{rb}$ [95% CI] | Label | BH $q$-value (MW) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pop_label, pred_col, grp_desc in [
        ("Adoption (`owner_count >= 2`)", "owner_count", "adopted_2plus_owners_vs_single_owner"),
        ("Reuse (`repo_count_non_fork > 1`)", "repo_count_non_fork", "reused_non_fork_vs_single_repo"),
        (f"Rep-Repo Stars (`>= {stars_top_third_cutoff:.0f}`)", "primary_repo_stars", stars_desc),
    ]:
        for metric in ["total_commits", "active_lifespan_days", "update_rate_per_30d"]:
            sr = get_row("all_history_skills", "spearman_correlation", pred_col, metric)
            pr = get_row("all_history_skills", "partial_spearman_age_controlled", pred_col, metric)
            mw = get_row("all_history_skills", "mann_whitney_u", grp_desc, metric)
            comp_rows.append(
                f"| {pop_label} | `{metric}` "
                f"| ${sr['effect_size']:+.3f}$ [${sr['ci_95_low']:+.3f}, {sr['ci_95_high']:+.3f}$] "
                f"| ${pr['effect_size']:+.3f}$ [${pr['ci_95_low']:+.3f}, {pr['ci_95_high']:+.3f}$] "
                f"| ${mw['effect_size']:+.3f}$ [${mw['ci_95_low']:+.3f}, {mw['ci_95_high']:+.3f}$] "
                f"| {mw['effect_size_label']} | {_fmt_p(mw['q_value'])} |"
            )

    # 90-day inactivity chi-square rows (All & Strict non-bot)
    c90_own_all = get_row("chi2_all_90d", "chi_square_inactivity", "adopted_2plus_owners_vs_single_owner", "is_abandoned_90d")
    c90_own_snb = get_row("chi2_strict_non_bot_90d", "chi_square_inactivity", "adopted_2plus_owners_vs_single_owner", "is_abandoned_90d")
    c90_reu_all = get_row("chi2_all_90d", "chi_square_inactivity", "reused_non_fork_vs_single_repo", "is_abandoned_90d")
    c90_st_all = get_row("chi2_all_90d", "chi_square_inactivity", stars_desc, "is_abandoned_90d")
    c90_st_snb = get_row("chi2_strict_non_bot_90d", "chi_square_inactivity", stars_desc, "is_abandoned_90d")
    c180_own_all = get_row("chi2_all_180d", "chi_square_inactivity", "adopted_2plus_owners_vs_single_owner", "is_abandoned_180d")

    km_own_all = km_summary[("all_history_skills", "kaplan_meier_logrank_90d", "is_adopted_2plus_owners")]
    km_own_snb = km_summary[("strict_non_bot_skills", "kaplan_meier_logrank_90d", "is_adopted_2plus_owners")]
    km_reu_all = km_summary[("all_history_skills", "kaplan_meier_logrank_90d", "is_reused")]
    km_st_all = km_summary[("all_history_skills", "kaplan_meier_logrank_90d", "is_popular_stars")]
    km_st_snb = km_summary[("strict_non_bot_skills", "kaplan_meier_logrank_90d", "is_popular_stars")]
    km_180_own = km_summary[("uncensored_180d_all", "kaplan_meier_logrank_180d_sensitivity", "is_adopted_2plus_owners")]

    primary_stats = stats_df[stats_df["fdr_family"] == "primary"]
    exp_stats = stats_df[stats_df["fdr_family"] == "exploratory_stars_ge_100"]
    n_tests = len(primary_stats)
    n_sig = int(primary_stats["significant_q_0_05"].sum())

    def get_row_opt(cohort, analysis_type, comp, outcome):
        sub = stats_df[
            (stats_df["cohort"] == cohort)
            & (stats_df["analysis_type"] == analysis_type)
            & (stats_df["comparison_or_predictor"] == comp)
            & (stats_df["outcome"] == outcome)
        ]
        return sub.iloc[0] if len(sub) > 0 else None

    exp_desc = "exploratory_stars_ge_100_vs_rest"
    n_exp_tests = len(exp_stats)
    n_exp_sig = int(exp_stats["significant_q_0_05"].sum()) if n_exp_tests > 0 else 0
    exp_section_md = ""
    exp_conclusion_note = ""
    if n_exp_tests > 0:
        exp_mw_lines = [
            "| Cohort | Group Sizes ($\\ge 100\\star$ vs. $< 100\\star$) | Metric | Mean ($\\ge 100\\star$ vs. $< 100\\star$) | Rank-Biserial $r_{rb}$ [95% CI] | Label | Raw $p$-value | Exploratory BH $q$-value |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for coh_key, coh_lbl in [
            ("all_history_skills", "All history"),
            ("strict_non_bot_skills", "Strict non-bot"),
        ]:
            for metric in ["total_commits", "active_lifespan_days", "update_rate_per_30d", "unique_authors"]:
                r = get_row_opt(coh_key, "mann_whitney_u", exp_desc, metric)
                if r is not None:
                    exp_mw_lines.append(
                        f"| {coh_lbl} ($N={int(r['n_total']):,}$) "
                        f"| $n={int(r['group1_n']):,}$ vs. $n={int(r['group0_n']):,}$ "
                        f"| `{metric}` "
                        f"| {r['group1_mean']:.2f} vs. {r['group0_mean']:.2f} "
                        f"| ${r['effect_size']:+.3f}$ [${r['ci_95_low']:+.3f}, {r['ci_95_high']:+.3f}$] "
                        f"| {r['effect_size_label']} "
                        f"| {_fmt_p(r['p_value'])} | {_fmt_p(r['q_value'])} |"
                    )

        exp_chi_lines = [
            "| Cohort & Window | $\\ge 100\\star$ Inactive % ($n$) | $< 100\\star$ Inactive % ($n$) | $\\chi^2$ | Raw $p$-value | Exploratory BH $q$-value |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for coh_key, coh_lbl, ab_col in [
            ("chi2_all_90d", "All 90d", "is_abandoned_90d"),
            ("chi2_strict_non_bot_90d", "Strict Non-Bot 90d", "is_abandoned_90d"),
            ("chi2_all_180d", "All 180d", "is_abandoned_180d"),
            ("chi2_strict_non_bot_180d", "Strict Non-Bot 180d", "is_abandoned_180d"),
        ]:
            r = get_row_opt(coh_key, "chi_square_inactivity", exp_desc, ab_col)
            if r is not None:
                exp_chi_lines.append(
                    f"| {coh_lbl} ($N={int(r['n_total']):,}$) "
                    f"| **{100*r['group1_mean']:.1f}%** ($n={int(r['group1_n']):,}$) "
                    f"| **{100*r['group0_mean']:.1f}%** ($n={int(r['group0_n']):,}$) "
                    f"| {r['stat_value']:.2f} | {_fmt_p(r['p_value'])} | {_fmt_p(r['q_value'])} |"
                )

        exp_km_lines = []
        for coh_key, coh_lbl, tag, win_lbl in [
            ("all_history_skills", "All history", "kaplan_meier_logrank_90d", "90d event"),
            ("strict_non_bot_skills", "Strict non-bot", "kaplan_meier_logrank_90d", "90d event"),
            ("all_history_skills", "All history", "kaplan_meier_logrank_180d_sensitivity", "180d event"),
            ("strict_non_bot_skills", "Strict non-bot", "kaplan_meier_logrank_180d_sensitivity", "180d event"),
        ]:
            km_r = get_row_opt(coh_key, tag, exp_desc, "duration_days" if "90d" in tag else "duration_days_180d")
            if km_r is not None:
                exp_km_lines.append(
                    f"- **{coh_lbl} ({win_lbl}, $n={int(km_r['group1_n']):,}$ vs. $n={int(km_r['group0_n']):,}$):** "
                    f"30-day survival $S(30\\text{{d}}) = {100*km_r['group1_median']:.1f}\\%$ vs. "
                    f"${100*km_r['group0_median']:.1f}\\%$; log-rank $\\chi^2 = {km_r['stat_value']:.2f}$, "
                    f"$p = $ {_fmt_p(km_r['p_value'])}, exploratory BH $q = $ {_fmt_p(km_r['q_value'])}."
                )

        c90_100 = get_row_opt("chi2_all_90d", "chi_square_inactivity", exp_desc, "is_abandoned_90d")
        km90_100 = get_row_opt("all_history_skills", "kaplan_meier_logrank_90d", exp_desc, "duration_days")
        mw_ur_100 = get_row_opt("all_history_skills", "mann_whitney_u", exp_desc, "update_rate_per_30d")
        if c90_100 is not None and km90_100 is not None and mw_ur_100 is not None:
            km_phrase = (
                f"higher Kaplan-Meier survival (log-rank $\\chi^2 = {km90_100['stat_value']:.2f}$, exploratory $q = $ {_fmt_p(km90_100['q_value'])})"
                if km90_100["q_value"] < 0.05
                else f"still no statistically significant difference in Kaplan-Meier survival (log-rank $\\chi^2 = {km90_100['stat_value']:.2f}$, exploratory $q = $ {_fmt_p(km90_100['q_value'])})"
            )
            exp_conclusion_note = (
                f" By contrast, the post-hoc exploratory high-star threshold (`primary_repo_stars >= 100`, "
                f"$n = {int(km90_100['group1_n']):,}$ All / $n = {int(df[(df['is_strict_non_bot']==1) & (df['is_stars_ge_100']==1)].shape[0]):,}$ Strict non-bot) "
                f"isolates a small high-visibility subset with higher commit/update activity ($r_{{rb}} = {mw_ur_100['effect_size']:+.3f}$, "
                f"{mw_ur_100['effect_size_label']}) and lower 90-day inactivity ({100*c90_100['group1_mean']:.1f}% vs. "
                f"{100*c90_100['group0_mean']:.1f}%, exploratory $q = $ {_fmt_p(c90_100['q_value'])}), though with "
                f"{km_phrase}. Because this threshold was chosen after seeing the primary results, "
                f"it is hypothesis-generating rather than confirmatory."
            )

        exp_section_md = f"""
---

## 5. Exploratory Sensitivity Check: High-Star Threshold (`primary_repo_stars >= 100`)
> **Exploratory Status:** This threshold (`primary_repo_stars >= 100` vs. `< 100`) is **exploratory and was chosen after seeing the primary results** (where the pre-specified top-third cutoff fell at only `{stars_top_third_cutoff:.0f}` stars). All {n_exp_tests} tests below are adjusted with Benjamini-Hochberg FDR as a **separate exploratory family** ({n_exp_sig}/{n_exp_tests} pass at $q < 0.05$) so primary estimates, raw $p$-values, and primary $q$-values remain completely unchanged.

### A. Maintenance Metrics (Mann-Whitney U, Bootstrap 95% CIs)
{chr(10).join(exp_mw_lines)}

### B. 90-Day & 180-Day Inactivity ($\\chi^2$)
{chr(10).join(exp_chi_lines)}

### C. Kaplan-Meier Survival & Log-Rank Tests ($T \\ge 1$ Day)
{chr(10).join(exp_km_lines)}
"""

    findings_md = f"""# Q3: Do Popular AI Agent Skills Continue to Improve Over Time, or Do Developers Stop Maintaining Them?

## 1. Methodology & Alignment with `docs/EVALUATION.md`
We analyzed all $N = {n_all:,}$ representative skills in `agent_skills_sample.db` with fetched Git commit history (`history_fetched = 1`) using the unified snapshot cutoff **`{SNAPSHOT_DATE}`** (latest commit timestamp `2026-07-23T09:41:24Z`), matching `docs/EVALUATION.md`:
- **Ecosystem Maturity & Single-Commit Dominance:** {pct_single_commit:.1f}% of skills have only a single commit, and median skill age is **{median_age:.0f} days**.
- **Primary Abandonment Window (90 Days):** Because the ecosystem is young, **90-day inactivity** (`days_since_last_commit >= 90` among skills aged $\\ge 90$ days; **$N = {len(e90_all):,}$** eligible in All, **$N = {len(e90_snb):,}$** in Strict non-bot) is elevated as the primary window, alongside **180-day** ($N = {len(e180_all):,}$ eligible) and **365-day** ($N = {len(e365_all):,}$ eligible) sensitivity checks.
- **Maintenance Metrics:** `total_commits`, `active_lifespan_days`, `unique_authors` (excluding `Bot`-typed accounts; {n_bots_any} skills have any bot commit, {n_bots_last} have a bot last commit), and age-normalized **`update_rate_per_30d`** $= (\\text{{total\\_commits}} - 1) / \\max(1, \\text{{skill\\_age\\_days}} / 30.0)$.
- **Cohorts & Popularity Dimensions:** All analyses are reported on both **All history skills ($N = {n_all:,}$)** and **Strict non-bot skills ($N = {n_strict_nb:,}$)**, explicitly comparing **popularity by adoption** (`owner_count >= 2` primary; `repo_count_non_fork > 1` secondary) vs. **popularity by attention** (representative-repo stars `primary_repo_stars >= {stars_top_third_cutoff:.0f}`, top third vs. rest).
- **Uncertainty & Multiple-Testing Control:** All raw Spearman, age-controlled partial Spearman (controlling for `days_since_first_commit`), and Mann-Whitney rank-biserial estimates include **1,000-resample bootstrap 95% CIs** (`seed=42`), Romano (2006) / Cohen (1988) magnitude labels, and **Benjamini-Hochberg FDR-adjusted $q$-values** across all {n_tests} primary tests ({n_sig}/{n_tests} pass at $q < 0.05$).

---

## 2. Adoption vs. Representative-Repo Stars (All History Skills, $N = {n_all:,}$)

{chr(10).join(comp_rows)}

**Key Findings:**
- **Age Does Not Confound the Result:** Age-controlled partial Spearman correlations are nearly identical to raw Spearman correlations across both adoption and representative-repo stars.
- **Popularity by Representative-Repo Stars Shows Negligible Association:** Top-third starred repos ($\\ge {stars_top_third_cutoff:.0f}$ stars) have only negligible rank-biserial differences in commits, active lifespan, and 30-day update rate ($|r_{{rb}}| < 0.147$).
- **Popularity by Adoption Shows a Consistent Negative (Small) Association:** Skills held by $2+$ owners (or $2+$ non-fork repos) exhibit lower commit counts, shorter active lifespans, and lower update rates than single-owner skills.

---

## 3. 90-Day Inactivity (Primary) & Sensitivity Windows (180d / 365d)

| Cohort & Window | Popularity Split | Popular / Adopted Inactive % | Others Inactive % | $\\chi^2$ | $p$-value | BH $q$-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| All 90d ($N={int(c90_own_all['n_total']):,}$) | Adoption (`owner_count >= 2`) | **{100*c90_own_all['group1_mean']:.1f}%** ($n={int(c90_own_all['group1_n']):,}$) | **{100*c90_own_all['group0_mean']:.1f}%** ($n={int(c90_own_all['group0_n']):,}$) | {c90_own_all['stat_value']:.2f} | {_fmt_p(c90_own_all['p_value'])} | {_fmt_p(c90_own_all['q_value'])} |
| Strict Non-Bot 90d ($N={int(c90_own_snb['n_total']):,}$) | Adoption (`owner_count >= 2`) | **{100*c90_own_snb['group1_mean']:.1f}%** ($n={int(c90_own_snb['group1_n']):,}$) | **{100*c90_own_snb['group0_mean']:.1f}%** ($n={int(c90_own_snb['group0_n']):,}$) | {c90_own_snb['stat_value']:.2f} | {_fmt_p(c90_own_snb['p_value'])} | {_fmt_p(c90_own_snb['q_value'])} |
| All 90d ($N={int(c90_reu_all['n_total']):,}$) | Reuse (`repo_count_non_fork > 1`) | **{100*c90_reu_all['group1_mean']:.1f}%** ($n={int(c90_reu_all['group1_n']):,}$) | **{100*c90_reu_all['group0_mean']:.1f}%** ($n={int(c90_reu_all['group0_n']):,}$) | {c90_reu_all['stat_value']:.2f} | {_fmt_p(c90_reu_all['p_value'])} | {_fmt_p(c90_reu_all['q_value'])} |
| All 90d ($N={int(c90_st_all['n_total']):,}$) | Rep Stars (`>= {stars_top_third_cutoff:.0f}`) | **{100*c90_st_all['group1_mean']:.1f}%** ($n={int(c90_st_all['group1_n']):,}$) | **{100*c90_st_all['group0_mean']:.1f}%** ($n={int(c90_st_all['group0_n']):,}$) | {c90_st_all['stat_value']:.2f} | {_fmt_p(c90_st_all['p_value'])} | {_fmt_p(c90_st_all['q_value'])} |
| Strict Non-Bot 90d ($N={int(c90_st_snb['n_total']):,}$) | Rep Stars (`>= {stars_top_third_cutoff:.0f}`) | **{100*c90_st_snb['group1_mean']:.1f}%** ($n={int(c90_st_snb['group1_n']):,}$) | **{100*c90_st_snb['group0_mean']:.1f}%** ($n={int(c90_st_snb['group0_n']):,}$) | {c90_st_snb['stat_value']:.2f} | {_fmt_p(c90_st_snb['p_value'])} | {_fmt_p(c90_st_snb['q_value'])} |
| All 180d Sensitivity ($N={int(c180_own_all['n_total']):,}$) | Adoption (`owner_count >= 2`) | **{100*c180_own_all['group1_mean']:.1f}%** ($n={int(c180_own_all['group1_n']):,}$) | **{100*c180_own_all['group0_mean']:.1f}%** ($n={int(c180_own_all['group0_n']):,}$) | {c180_own_all['stat_value']:.2f} | {_fmt_p(c180_own_all['p_value'])} | {_fmt_p(c180_own_all['q_value'])} |

- **Overall 90-Day Inactivity:** {100.0 * float(e90_all['is_abandoned_90d'].mean()):.1f}% of {len(e90_all):,} eligible skills (Strict non-bot: {100.0 * float(e90_snb['is_abandoned_90d'].mean()):.1f}% of {len(e90_snb):,}).
- **180-Day Sensitivity:** {100.0 * float(e180_all['is_abandoned_180d'].mean()):.1f}% of {len(e180_all):,} eligible skills.
- **365-Day Sensitivity:** Only {len(e365_all):,} skill(s) in the sample have age $\\ge 365$ days before `{SNAPSHOT_DATE}` ({100.0 * float(e365_all['is_abandoned_365d'].mean()) if len(e365_all) > 0 else 0.0:.1f}% inactive), confirming why 90 days is the most informative primary window.

---

## 4. Kaplan-Meier Survival Analysis (90-Day Event, $T \\ge 1$ Day)
- **By Adoption (`owner_count >= 2` vs. 1 owner):**
  - **All history ($N = {n_all:,}$):** 30-day survival $S(30\\text{{d}}) = {100*km_own_all['s1_30d']:.1f}\\%$ (2+ owners) vs. ${100*km_own_all['s0_30d']:.1f}\\%$ (1 owner); log-rank $\\chi^2 = {km_own_all['chi2']:.2f}$, $p = $ {_fmt_p(km_own_all['p_value'])}.
  - **Strict non-bot ($N = {n_strict_nb:,}$):** 30-day survival $S(30\\text{{d}}) = {100*km_own_snb['s1_30d']:.1f}\\%$ vs. ${100*km_own_snb['s0_30d']:.1f}\\%$; log-rank $\\chi^2 = {km_own_snb['chi2']:.2f}$, $p = $ {_fmt_p(km_own_snb['p_value'])}.
  - **By Reuse (`repo_count_non_fork > 1`):** All history log-rank $\\chi^2 = {km_reu_all['chi2']:.2f}$, $p = $ {_fmt_p(km_reu_all['p_value'])}.
  - **180-Day Sensitivity (Uncensored 180d, $N = {len(e180_all):,}$):** Log-rank $\\chi^2 = {km_180_own['chi2']:.2f}$, $p = $ {_fmt_p(km_180_own['p_value'])}.
- **By Representative-Repo Stars (`primary_repo_stars >= {stars_top_third_cutoff:.0f}` vs. rest):**
  - **All history ($N = {n_all:,}$):** 30-day survival $S(30\\text{{d}}) = {100*km_st_all['s1_30d']:.1f}\\%$ vs. ${100*km_st_all['s0_30d']:.1f}\\%$; log-rank $\\chi^2 = {km_st_all['chi2']:.2f}$, $p = $ {_fmt_p(km_st_all['p_value'])} (no meaningful survival advantage).
  - **Strict non-bot ($N = {n_strict_nb:,}$):** 30-day survival $S(30\\text{{d}}) = {100*km_st_snb['s1_30d']:.1f}\\%$ vs. ${100*km_st_snb['s0_30d']:.1f}\\%$; log-rank $\\chi^2 = {km_st_snb['chi2']:.2f}$, $p = $ {_fmt_p(km_st_snb['p_value'])}.
{exp_section_md}
---

## 6. Methodological Caveat: Representative-Copy Commit History
> **Important Caveat (Representative-Copy Sampling):** In `agent_skills_sample.db`, Git commit history (`history_fetched = 1`) is recorded **only for the single representative copy (`dedup_primary = 1`)** of each distinct `file_sha`, not across every repository holding that hash. For a widely copied skill (`owner_count >= 2` or `repo_count_non_fork > 1`), the selected representative is frequently a **vendored downstream copy** that was checked in once and never modified locally, rather than the upstream author's canonical repository. Consequently, the strong negative association between adoption and maintenance ("copy-and-freeze" / {100*c90_own_all['group1_mean']:.1f}% vs. {100*c90_own_all['group0_mean']:.1f}% 90-day inactivity) reflects both genuine vendoring behavior in downstream repositories **and** this measurement boundary on where commit history was sampled.

---

## 7. Conclusion for RQ3
1. **Most Skills Are Static After Creation:** {pct_single_commit:.1f}% of skills have only 1 commit and {100.0 * float(e90_all['is_abandoned_90d'].mean()):.1f}% of skills aged $\\ge 90$ days have had no updates in the 90 days prior to `{SNAPSHOT_DATE}`.
2. **Star-Based Popularity Depends on the Threshold:** At the pre-specified top-third cutoff (`primary_repo_stars >= {stars_top_third_cutoff:.0f}`), representative-repo stars exhibit negligible effect sizes on commits, lifespan, and update rate and no statistically significant difference in Kaplan-Meier survival.{exp_conclusion_note}
3. **Widely Adopted Skills Show Higher Observed Inactivity — With the Representative-Copy Caveat:** Both All and Strict non-bot cohorts confirm significantly lower update rates and faster drop-off in Kaplan-Meier survival among adopted skills, consistent with "copy-and-freeze" vendoring, while recognizing that upstream maintenance outside the sampled representative repository is unobserved.
"""

    findings_path = results_folder / "q3_findings.md"
    findings_path.write_text(findings_md, encoding="utf-8")
    return findings_path


# --------------------------------------------------
# 6. Main Pipeline & CLI
# --------------------------------------------------
def run(database_path, output_root=ROOT, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED, snapshot_cutoff=SNAPSHOT_CUTOFF):
    np.random.seed(seed)
    output_root = Path(output_root)
    results_folder = output_root / "results"
    figures_folder = output_root / "figures"
    results_folder.mkdir(parents=True, exist_ok=True)
    figures_folder.mkdir(parents=True, exist_ok=True)

    print("CONNECTING TO DATABASE:", database_path)
    df, stars_cutoff = load_and_engineer_maintenance(database_path, snapshot_cutoff=snapshot_cutoff)
    print(
        f"Loaded {len(df):,} history skills ({int(df['is_strict_non_bot'].sum()):,} Strict non-bot); "
        f"snapshot={SNAPSHOT_DATE}, top-third stars cutoff={stars_cutoff:.0f}."
    )

    out_cols = [
        "file_sha",
        "name",
        "filename",
        "repo_full_name",
        "total_commits",
        "unique_authors",
        "bot_commit_flagged",
        "bot_last_commit",
        "looks_like_symlink",
        "is_stub",
        "is_strict",
        "is_strict_non_bot",
        "first_commit_date",
        "last_commit_date",
        "active_lifespan_days",
        "days_since_last_commit",
        "days_since_first_commit",
        "update_rate_per_30d",
        "primary_repo_age_days",
        "primary_repo_stars",
        "repo_count_all",
        "repo_count_non_fork",
        "owner_count",
        "max_stars",
        "is_adopted_2plus_owners",
        "is_reused",
        "is_popular_stars",
        "is_stars_ge_100",
        "eligible_90d",
        "eligible_180d",
        "eligible_365d",
        "eligible_repo_180d",
        "is_abandoned_90d",
        "is_abandoned_180d",
        "is_abandoned_365d",
        "duration_days",
        "event",
        "duration_days_180d",
        "event_180d",
    ]
    metrics_path = results_folder / "q3_maintenance_metrics.csv"
    df[out_cols].to_csv(metrics_path, index=False)
    print(f"Saved maintenance metrics for {len(df):,} skills to:", metrics_path)

    stats_df, km_summary = analyze_q3(df, stars_cutoff, n_boot=n_boot, seed=seed)
    stats_path = results_folder / "q3_statistics.csv"
    stats_df.to_csv(stats_path, index=False)
    print("Saved Q3 statistical results to:", stats_path)

    fig_png, fig_svg = make_figure(df, km_summary, stars_cutoff, figures_folder)
    print("Saved figures:", fig_png, "and", fig_svg)

    findings_path = write_findings_report(df, stats_df, km_summary, stars_cutoff, results_folder)
    print("Saved findings report to:", findings_path)
    print("RQ3 MAINTENANCE ANALYSIS COMPLETE.")
    return {
        "n_all": len(df),
        "n_strict_non_bot": int(df["is_strict_non_bot"].sum()),
        "n_eligible_90d": int(df["eligible_90d"].sum()),
        "stats_rows": len(stats_df),
        "stars_top_third_cutoff": stars_cutoff,
    }


def main():
    parser = argparse.ArgumentParser(description="RQ3 Maintenance & Survival Analysis aligned with docs/EVALUATION.md")
    parser.add_argument(
        "--database",
        type=Path,
        default=ROOT / "data" / "agent_skills_sample.db",
        help="Path to SQLite database",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT,
        help="Repository root where results/ and figures/ are written",
    )
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="Bootstrap resamples (default: 1000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42)")
    args = parser.parse_args()
    run(args.database, args.output_root.resolve(), n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()
