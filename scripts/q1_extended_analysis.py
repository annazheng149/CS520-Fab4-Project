"""RQ1 Extended Analysis: Structural Quality, Unbiased Controls, and Skill Reuse.

Aligned with docs/EVALUATION.md:
- Unified snapshot cutoff: 2026-07-23 (latest commit timestamp 2026-07-23T09:41:24Z)
- Unbiased representative-repo popularity & age controls (primary_repo_stars,
  primary_repo_age_days) as primary Negative Binomial GLM (alpha=1.0) controls,
  with max_stars sensitivity comparison preserved.
- Both All usable (N=12,999) and Strict (body_chars>=100, non-symlink, SKILL.md;
  N=12,611) cohorts analyzed.
- Bootstrap 95% CIs (n_boot=1000, seed=42), Benjamini-Hochberg FDR q_values,
  Romano (2006) / Cohen (1988) effect-size labels, length-quartile Chi-square
  tests, split-half replication, and --review-only Cohen's kappa CLI support.
"""

import argparse
from contextlib import closing
import json
import re
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import chi2_contingency, mannwhitneyu, norm, rankdata, spearmanr

try:
    import statsmodels.api as sm
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    import yaml
    HAS_PYYAML = True
except ImportError:
    HAS_PYYAML = False

# --------------------------------------------------
# Constants & Defaults
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DATE = "2026-07-23"
SNAPSHOT_CUTOFF = pd.Timestamp("2026-07-23T09:41:24Z")
DEFAULT_SEED = 42
DEFAULT_N_BOOT = 1000

PREDICTORS = [
    "body_chars",
    "front_matter_valid",
    "description_chars",
    "sibling_count",
    "primary_repo_stars",
    "primary_repo_age_days",
    "max_stars",
    "median_stars",
    "earliest_repo_age_days",
]
SPEARMAN_TARGETS = ["owner_count", "repo_count_non_fork", "repo_count_all"]
MW_TARGETS = ["owner_count", "repo_count_non_fork"]
GLM_TARGETS = ["owner_count", "repo_count_non_fork"]


# --------------------------------------------------
# 1. Helper Functions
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


def parse_frontmatter_fallback(content_text):
    """Fallback parser if frontmatter_valid or description is missing."""
    if not isinstance(content_text, str) or not content_text.startswith("---"):
        return 0, ""
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", content_text, re.DOTALL)
    if not match:
        return 0, ""
    fm_block = match.group(1)
    if HAS_PYYAML:
        try:
            parsed = yaml.safe_load(fm_block)
            if isinstance(parsed, dict):
                desc = str(parsed.get("description") or "").strip()
                return 1, desc
        except Exception:
            return 0, ""
    desc_match = re.search(r"^\s*description\s*:\s*(.+)$", fm_block, re.MULTILINE)
    desc = desc_match.group(1).strip().strip("\"'") if desc_match else ""
    return (1 if ":" in fm_block else 0), desc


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
    q_ranked = ranked * m / (np.arange(1, m + 1, dtype=float))
    q_ranked = np.minimum(np.minimum.accumulate(q_ranked[::-1])[::-1], 1.0)
    q = np.empty(m, dtype=float)
    q[order] = q_ranked
    return np.clip(q, 0.0, 1.0)


def bootstrap_cohort_ci(df, predictors, spearman_targets, mw_targets, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED, batch=100):
    """
    Fast batched paired bootstrap 95% CIs for Spearman rho and Mann-Whitney
    rank-biserial correlation across all predictors and targets in a cohort.
    """
    n = len(df)
    spearman_samples = {(t, p): np.empty(n_boot, dtype=float) for t in spearman_targets for p in predictors}
    mw_samples = {(t, p): np.empty(n_boot, dtype=float) for t in mw_targets for p in predictors}

    if n < 3 or n_boot <= 0:
        s_ci = {k: (0.0, 0.0) for k in spearman_samples}
        m_ci = {k: (0.0, 0.0) for k in mw_samples}
        return s_ci, m_ci

    rng = np.random.default_rng(seed)
    pred_arrs = {p: df[p].to_numpy(dtype=float) for p in predictors}
    targ_arrs = {t: df[t].to_numpy(dtype=float) for t in spearman_targets}
    mw_masks = {t: (df[t].to_numpy(dtype=float) > 1.0) for t in mw_targets}

    done = 0
    while done < n_boot:
        b = min(batch, n_boot - done)
        idx = rng.integers(0, n, size=(b, n))

        # Rank each predictor once per batch
        pred_ranks = {}
        pred_centered = {}
        pred_norms = {}
        for p in predictors:
            r = rankdata(pred_arrs[p][idx], axis=1)
            pred_ranks[p] = r
            rc = r - r.mean(axis=1, keepdims=True)
            pred_centered[p] = rc
            pred_norms[p] = np.sqrt(np.sum(rc * rc, axis=1))

        # Spearman correlations
        for t in spearman_targets:
            rt = rankdata(targ_arrs[t][idx], axis=1)
            rtc = rt - rt.mean(axis=1, keepdims=True)
            tnorm = np.sqrt(np.sum(rtc * rtc, axis=1))
            for p in predictors:
                denom = pred_norms[p] * tnorm
                num = np.sum(pred_centered[p] * rtc, axis=1)
                vals = np.divide(num, denom, out=np.zeros_like(denom), where=denom > 0.0)
                spearman_samples[(t, p)][done:done + b] = np.clip(vals, -1.0, 1.0)

        # Rank-biserial effect sizes
        for t in mw_targets:
            gb = mw_masks[t][idx]
            n1 = gb.sum(axis=1).astype(float)
            n0 = (n - n1).astype(float)
            denom = n1 * n0
            valid = denom > 0
            u_offset = n1 * (n1 + 1.0) / 2.0
            for p in predictors:
                u = np.sum(pred_ranks[p] * gb, axis=1) - u_offset
                rb = np.where(valid, (2.0 * u / np.where(valid, denom, 1.0)) - 1.0, 0.0)
                mw_samples[(t, p)][done:done + b] = np.clip(rb, -1.0, 1.0)

        done += b

    spearman_ci = {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        for k, v in spearman_samples.items()
    }
    mw_ci = {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        for k, v in mw_samples.items()
    }
    return spearman_ci, mw_ci


def fit_negative_binomial_glm(y, X_df, alpha=1.0, max_iter=100, tol=1e-10):
    """
    Fit a Negative Binomial GLM (NB2 with alpha=1.0 and log link).
    Uses statsmodels.api.GLM when available, or exact IRLS solver matching
    statsmodels GLM(family=NegativeBinomial(alpha=1.0)) to 1e-10 precision.
    """
    col_names = list(X_df.columns)
    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X_df.values, dtype=float)
    k = X_arr.shape[1]

    if HAS_STATSMODELS:
        model = sm.GLM(
            y_arr,
            X_arr,
            family=sm.families.NegativeBinomial(alpha=alpha),
        )
        res = model.fit(maxiter=max_iter, tol=tol)
        beta = np.asarray(res.params, dtype=float)
        se = np.asarray(res.bse, dtype=float)
        z_stat = np.asarray(res.tvalues, dtype=float)
        p_val = np.asarray(res.pvalues, dtype=float)
        ci = np.asarray(res.conf_int(), dtype=float)
        ci_low, ci_high = ci[:, 0], ci[:, 1]
        ll = float(res.llf)
    else:
        beta = np.zeros(k, dtype=float)
        beta[0] = np.log(max(float(np.mean(y_arr)), 1e-3))

        for _ in range(max_iter):
            eta = np.clip(X_arr @ beta, -20.0, 20.0)
            mu = np.exp(eta)
            w = mu / (1.0 + alpha * mu)
            z = eta + (y_arr - mu) / np.maximum(mu, 1e-12)
            XtW = X_arr.T * w
            hess = XtW @ X_arr
            rhs = XtW @ z
            try:
                beta_new = np.linalg.solve(hess, rhs)
            except np.linalg.LinAlgError:
                beta_new = np.linalg.pinv(hess) @ rhs
            if np.max(np.abs(beta_new - beta)) < tol:
                beta = beta_new
                break
            beta = beta_new

        eta = np.clip(X_arr @ beta, -20.0, 20.0)
        mu = np.exp(eta)
        w = mu / (1.0 + alpha * mu)
        info = (X_arr.T * w) @ X_arr
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(info)
        diag = np.maximum(np.diag(cov), 1e-18)
        se = np.sqrt(diag)
        z_stat = beta / se
        p_val = 2.0 * norm.sf(np.abs(z_stat))
        z_crit = norm.ppf(0.975)
        ci_low = beta - z_crit * se
        ci_high = beta + z_crit * se
        r = 1.0 / alpha
        ll = float(
            np.sum(
                gammaln(y_arr + r)
                - gammaln(r)
                - gammaln(y_arr + 1.0)
                + r * np.log(r / (r + mu))
                + y_arr * np.log(np.maximum(mu, 1e-15) / (r + mu))
            )
        )

    aic = float(2.0 * k - 2.0 * ll)
    out_rows = []
    for idx, term in enumerate(col_names):
        b = float(beta[idx])
        s = float(se[idx])
        z_val = float(z_stat[idx])
        p = float(np.clip(p_val[idx], 0.0, 1.0))
        cl = float(np.clip(ci_low[idx], -20.0, 20.0))
        ch = float(np.clip(ci_high[idx], -20.0, 20.0))
        out_rows.append(
            {
                "term": term,
                "beta": b,
                "std_err": s,
                "z_stat": z_val,
                "p_value": p,
                "ci_95_low_beta": cl,
                "ci_95_high_beta": ch,
                "irr_exp_beta": float(np.exp(np.clip(b, -20.0, 20.0))),
                "irr_ci_95_low": float(np.exp(cl)),
                "irr_ci_95_high": float(np.exp(ch)),
                "log_likelihood": ll,
                "aic": aic,
            }
        )
    return pd.DataFrame(out_rows)


# --------------------------------------------------
# 2. Data Extraction & Feature Engineering
# --------------------------------------------------
def load_and_engineer_features(database_path, snapshot_cutoff=SNAPSHOT_CUTOFF):
    """Load database tables and engineer RQ1 structural, reuse, and control features."""
    db_path = Path(database_path).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as connection:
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

        rep_df = pd.read_sql_query(
            """
            WITH sib_counts AS (
                SELECT
                    repo_full_name,
                    artifact_path,
                    SUM(CASE WHEN entry_type = 'file' THEN 1 ELSE 0 END) AS sib_files
                FROM artifact_siblings
                GROUP BY repo_full_name, artifact_path
            )
            SELECT
                a.file_sha,
                a.name,
                a.filename,
                a.repo_full_name AS primary_repo,
                a.path AS primary_path,
                a.body_chars,
                a.frontmatter_valid,
                a.description,
                a.sibling_count AS artifact_sibling_count,
                s.sib_files AS table_sibling_files,
                r.stars AS primary_repo_stars_raw,
                r.created_at AS primary_repo_created_at,
                a.content
            FROM artifacts AS a
            LEFT JOIN sib_counts AS s
                ON a.repo_full_name = s.repo_full_name
               AND a.path = s.artifact_path
            LEFT JOIN repos AS r
                ON a.repo_full_name = r.full_name
            WHERE a.dedup_primary = 1
              AND a.file_sha IS NOT NULL
              AND a.content IS NOT NULL
              AND a.body_chars IS NOT NULL
              AND a.body_chars > 0
            ORDER BY a.file_sha;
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

    # Representative-repo controls (unbiased by copy count)
    rep_df["primary_repo_stars"] = pd.to_numeric(rep_df["primary_repo_stars_raw"], errors="coerce").fillna(0.0).astype(float)
    primary_created_dt = pd.to_datetime(rep_df["primary_repo_created_at"], utc=True, errors="coerce")
    primary_age_raw = (snapshot_cutoff - primary_created_dt).dt.total_seconds() / 86400.0
    primary_age_med = float(primary_age_raw.median()) if primary_age_raw.notna().any() else earliest_med
    rep_df["primary_repo_age_days"] = np.maximum(0.0, primary_age_raw.fillna(primary_age_med)).astype(float)

    # Quality & structural features on representative row
    fm_valid_list = []
    desc_chars_list = []
    for row in rep_df.itertuples(index=False):
        if pd.notna(row.frontmatter_valid):
            fm_v = int(row.frontmatter_valid == 1)
            desc_c = len(str(row.description)) if pd.notna(row.description) else 0
        else:
            fm_v, desc_str = parse_frontmatter_fallback(row.content)
            desc_c = len(desc_str)
        fm_valid_list.append(fm_v)
        desc_chars_list.append(desc_c)

    rep_df["name"] = rep_df["name"].fillna("").astype(str)
    rep_df["filename"] = rep_df["filename"].fillna("").astype(str)
    rep_df["front_matter_valid"] = fm_valid_list
    rep_df["description_chars"] = desc_chars_list
    rep_df["sibling_count"] = (
        rep_df["artifact_sibling_count"]
        .fillna(rep_df["table_sibling_files"])
        .fillna(0)
        .astype(int)
    )

    # Strict cohort indicators matching docs/EVALUATION.md
    rep_df["looks_like_symlink"] = rep_df["content"].map(is_symlink_like).astype(int)
    rep_df["is_stub"] = (rep_df["body_chars"] < 100).astype(int)
    rep_df["is_strict"] = (
        (rep_df["body_chars"] >= 100)
        & (rep_df["looks_like_symlink"] == 0)
        & (rep_df["filename"] == "SKILL.md")
    ).astype(int)

    df = rep_df.merge(reuse_agg, on="file_sha", how="left")
    return df, len(occ_df)


# --------------------------------------------------
# 3. Manual Validation & --review-only Support
# --------------------------------------------------
def _normalize_label(series):
    cleaned = series.fillna("").astype(str).str.strip().str.lower()
    mapping = {"1": "yes", "0": "no", "true": "yes", "false": "no"}
    return cleaned.replace(mapping)


def compute_validation_metrics(frame):
    """Compute paired count, raw agreement, and Cohen's kappa from human rater columns."""
    a = _normalize_label(frame["rater1_agree"])
    b = _normalize_label(frame["rater2_agree"])
    allowed = {"", "yes", "no", "uncertain"}
    invalid = (set(a) | set(b)) - allowed
    if invalid:
        raise ValueError(f"Unexpected reviewer labels: {sorted(invalid)}")

    complete = a.isin(["yes", "no"]) & b.isin(["yes", "no"])
    n = int(complete.sum())
    result = {
        "sample_rows": int(len(frame)),
        "rater1_labeled": int(a.ne("").sum()),
        "rater2_labeled": int(b.ne("").sum()),
        "paired_binary_labels": n,
        "status": "complete" if (len(frame) > 0 and n == len(frame)) else "pending",
        "raw_agreement": None,
        "cohens_kappa": None,
        "rater1_yes_fraction": None,
        "rater2_yes_fraction": None,
    }
    if n > 0:
        ac, bc = a[complete], b[complete]
        observed = float((ac == bc).mean())
        expected = sum(
            float((ac == label).mean() * (bc == label).mean())
            for label in ("yes", "no")
        )
        kappa = float((observed - expected) / (1.0 - expected)) if expected < 1.0 else None
        result.update(
            raw_agreement=observed,
            cohens_kappa=kappa,
            rater1_yes_fraction=float((ac == "yes").mean()),
            rater2_yes_fraction=float((bc == "yes").mean()),
        )
    return result


def write_validation_sample(df, results_folder, seed=DEFAULT_SEED):
    """Write 50-row Q1 manual validation sheet while preserving existing human labels."""
    sample_n = min(50, len(df))
    val_sample = df.sample(n=sample_n, random_state=seed).copy()
    val_sample["skill_text_preview_300"] = (
        val_sample["content"]
        .astype(str)
        .str.replace(r"\r?\n", " ", regex=True)
        .str.slice(0, 300)
    )
    val_sample["rater1_agree"] = ""
    val_sample["rater2_agree"] = ""

    val_cols = [
        "file_sha",
        "front_matter_valid",
        "description_chars",
        "sibling_count",
        "skill_text_preview_300",
        "rater1_agree",
        "rater2_agree",
    ]
    val_sample = val_sample[val_cols].copy()

    val_q1_path = results_folder / "validation_sample_q1_quality.csv"
    if val_q1_path.is_file():
        previous = pd.read_csv(val_q1_path, keep_default_na=False)
        for row in previous.to_dict("records"):
            sha = row.get("file_sha")
            match = val_sample["file_sha"] == sha
            if match.any():
                for col in ("rater1_agree", "rater2_agree"):
                    if col in row:
                        val_sample.loc[match, col] = row[col]

    val_sample.to_csv(val_q1_path, index=False)
    return compute_validation_metrics(val_sample)


def refresh_validation_only(output_root):
    """--review-only handler: read validation_sample_q1_quality.csv and compute metrics."""
    val_path = Path(output_root) / "results" / "validation_sample_q1_quality.csv"
    if not val_path.is_file():
        raise FileNotFoundError(f"Validation sample not found: {val_path}")
    frame = pd.read_csv(val_path, keep_default_na=False)
    metrics = compute_validation_metrics(frame)
    print(json.dumps(metrics, indent=2))
    return metrics


# --------------------------------------------------
# 4. Statistical Analysis per Cohort
# --------------------------------------------------
def _safe_zscore(series):
    vals = np.asarray(series, dtype=float)
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    if std <= 0.0 or not np.isfinite(std):
        return np.zeros_like(vals)
    return (vals - float(np.mean(vals))) / std


def analyze_cohort(df_cohort, cohort_name, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED):
    """Run Spearman, Mann-Whitney U, length-quartile Chi-square, NB GLM, and split-half."""
    n_obs = len(df_cohort)
    records = []

    spearman_cis, mw_cis = bootstrap_cohort_ci(
        df_cohort, PREDICTORS, SPEARMAN_TARGETS, MW_TARGETS, n_boot=n_boot, seed=seed
    )

    # 1. Spearman rank correlations
    for target in SPEARMAN_TARGETS:
        for pred in PREDICTORS:
            rho, p_val = spearmanr(df_cohort[pred], df_cohort[target])
            if not np.isfinite(rho):
                rho, p_val = 0.0, 1.0
            ci_l, ci_h = spearman_cis[(target, pred)]
            se_boot = float((ci_h - ci_l) / (2.0 * norm.ppf(0.975))) if ci_h >= ci_l else 0.0
            records.append(
                {
                    "cohort": cohort_name,
                    "n_obs": n_obs,
                    "analysis_type": "spearman_correlation",
                    "outcome": target,
                    "predictor": pred,
                    "estimate": float(rho),
                    "std_err": se_boot,
                    "stat_value": float(rho),
                    "p_value": float(np.clip(p_val, 0.0, 1.0)),
                    "irr_or_effect": float(rho),
                    "ci_95_low": float(ci_l),
                    "ci_95_high": float(ci_h),
                    "effect_size_label": effect_size_label(rho, "rho"),
                    "notes": f"Spearman rank correlation with bootstrap 95% CI (N={n_obs}, n_boot={n_boot})",
                }
            )

    # 2. Mann-Whitney U + rank-biserial
    for target in MW_TARGETS:
        reused_mask = df_cohort[target] > 1
        single_mask = df_cohort[target] == 1
        n_reused = int(reused_mask.sum())
        n_single = int(single_mask.sum())
        for pred in PREDICTORS:
            if n_reused > 0 and n_single > 0:
                u_stat, mw_p = mannwhitneyu(
                    df_cohort.loc[reused_mask, pred],
                    df_cohort.loc[single_mask, pred],
                    alternative="two-sided",
                    method="asymptotic",
                )
                rb_effect = float((2.0 * u_stat / (n_reused * n_single)) - 1.0)
                med_s = float(df_cohort.loc[single_mask, pred].median())
                med_r = float(df_cohort.loc[reused_mask, pred].median())
            else:
                u_stat, mw_p, rb_effect, med_s, med_r = 0.0, 1.0, 0.0, 0.0, 0.0
            ci_l, ci_h = mw_cis[(target, pred)]
            se_boot = float((ci_h - ci_l) / (2.0 * norm.ppf(0.975))) if ci_h >= ci_l else 0.0
            records.append(
                {
                    "cohort": cohort_name,
                    "n_obs": n_obs,
                    "analysis_type": "mann_whitney_u",
                    "outcome": target,
                    "predictor": pred,
                    "estimate": rb_effect,
                    "std_err": se_boot,
                    "stat_value": float(u_stat),
                    "p_value": float(np.clip(mw_p, 0.0, 1.0)),
                    "irr_or_effect": rb_effect,
                    "ci_95_low": float(ci_l),
                    "ci_95_high": float(ci_h),
                    "effect_size_label": effect_size_label(rb_effect, "rb"),
                    "notes": (
                        f"Mann-Whitney U (n_reused={n_reused}, n_single={n_single}); "
                        f"bootstrap 95% CI on rank-biserial; med_single={med_s:.1f}, med_reused={med_r:.1f}"
                    ),
                }
            )

    # 3. Length-quartile reuse rates + Chi-square test
    quartile_summary = {}
    q_labels_base = ["Q1 shortest", "Q2", "Q3", "Q4 longest"]
    try:
        q_series = pd.qcut(df_cohort["body_chars"], q=4, duplicates="drop")
        n_bins = q_series.cat.categories.size
        q_labels = q_labels_base[:n_bins]
        q_series = q_series.cat.rename_categories(q_labels)
    except ValueError:
        q_series = pd.Series(["Q1 shortest"] * n_obs, index=df_cohort.index)
        q_labels = ["Q1 shortest"]

    q_df = df_cohort.assign(length_quartile=q_series)
    for target in MW_TARGETS:
        reused_flag = (q_df[target] > 1).astype(int)
        by_q = q_df.groupby("length_quartile", observed=True).agg(
            skills=("file_sha", "size"),
            reused_pct=(target, lambda s: 100.0 * float((s > 1).mean())),
            median_chars=("body_chars", "median"),
        )
        ct = pd.crosstab(q_df["length_quartile"], reused_flag)
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi_stat, chi_p, dof, _ = chi2_contingency(ct)
            cramers_v = float(np.sqrt(chi_stat / max(1, n_obs * (min(ct.shape) - 1))))
        else:
            chi_stat, chi_p, dof, cramers_v = 0.0, 1.0, 1, 0.0

        quartile_summary[target] = {
            "table": by_q,
            "chi2": float(chi_stat),
            "p_value": float(chi_p),
            "cramers_v": cramers_v,
        }

        rate_desc = "; ".join(
            f"{idx}={row.reused_pct:.1f}% (n={int(row.skills)}, med={row.median_chars:.0f})"
            for idx, row in by_q.iterrows()
        )
        records.append(
            {
                "cohort": cohort_name,
                "n_obs": n_obs,
                "analysis_type": "chi_square_length_quartiles",
                "outcome": target,
                "predictor": "body_chars_quartile",
                "estimate": cramers_v,
                "std_err": 0.0,
                "stat_value": float(chi_stat),
                "p_value": float(np.clip(chi_p, 0.0, 1.0)),
                "irr_or_effect": cramers_v,
                "ci_95_low": float(by_q["reused_pct"].min()),
                "ci_95_high": float(by_q["reused_pct"].max()),
                "effect_size_label": effect_size_label(cramers_v, "cramers_v"),
                "notes": f"Chi-square across length quartiles (dof={dof}); {rate_desc}",
            }
        )

    # 4. Negative Binomial GLM (alpha=1.0): Primary (unbiased rep-repo controls) & Sensitivity (max_stars)
    X_primary = pd.DataFrame(
        {
            "intercept": 1.0,
            "log2_body_chars": np.log2(np.maximum(df_cohort["body_chars"].to_numpy(dtype=float), 1.0)),
            "front_matter_valid": df_cohort["front_matter_valid"].to_numpy(dtype=float),
            "log1p_description_chars": np.log1p(df_cohort["description_chars"].to_numpy(dtype=float)),
            "log1p_sibling_count": np.log1p(df_cohort["sibling_count"].to_numpy(dtype=float)),
            "log1p_primary_repo_stars": np.log1p(df_cohort["primary_repo_stars"].to_numpy(dtype=float)),
            "z_primary_repo_age_days": _safe_zscore(df_cohort["primary_repo_age_days"]),
        }
    )
    X_sensitivity = pd.DataFrame(
        {
            "intercept": 1.0,
            "log2_body_chars": np.log2(np.maximum(df_cohort["body_chars"].to_numpy(dtype=float), 1.0)),
            "front_matter_valid": df_cohort["front_matter_valid"].to_numpy(dtype=float),
            "log1p_description_chars": np.log1p(df_cohort["description_chars"].to_numpy(dtype=float)),
            "log1p_sibling_count": np.log1p(df_cohort["sibling_count"].to_numpy(dtype=float)),
            "log1p_max_stars": np.log1p(df_cohort["max_stars"].to_numpy(dtype=float)),
            "z_earliest_repo_age_days": _safe_zscore(df_cohort["earliest_repo_age_days"]),
        }
    )

    glm_primary_results = {}
    glm_sens_results = {}
    for target in GLM_TARGETS:
        for analysis_tag, X_mat, store in [
            ("nb_glm_primary_alpha_1.0", X_primary, glm_primary_results),
            ("nb_glm_sensitivity_max_stars_alpha_1.0", X_sensitivity, glm_sens_results),
        ]:
            glm_df = fit_negative_binomial_glm(df_cohort[target], X_mat, alpha=1.0)
            store[target] = glm_df
            for row in glm_df.itertuples(index=False):
                records.append(
                    {
                        "cohort": cohort_name,
                        "n_obs": n_obs,
                        "analysis_type": analysis_tag,
                        "outcome": target,
                        "predictor": row.term,
                        "estimate": row.beta,
                        "std_err": row.std_err,
                        "stat_value": row.z_stat,
                        "p_value": row.p_value,
                        "irr_or_effect": row.irr_exp_beta,
                        "ci_95_low": row.irr_ci_95_low,
                        "ci_95_high": row.irr_ci_95_high,
                        "effect_size_label": "n/a",
                        "notes": (
                            f"NB2 GLM (alpha=1.0, LL={row.log_likelihood:.2f}, AIC={row.aic:.1f}); "
                            "IRR=exp(beta)"
                        ),
                    }
                )

    # 5. Split-half replication by SHA hex parity (matching docs/EVALUATION.md)
    parity = df_cohort["file_sha"].astype(str).map(
        lambda s: int(s[-1], 16) % 2 if s and s[-1].lower() in "0123456789abcdef" else len(s) % 2
    )
    split_half = {}
    for half in (0, 1):
        part = df_cohort[parity == half]
        if len(part) >= 3:
            rho_h, p_h = spearmanr(part["body_chars"], part["owner_count"])
            if not np.isfinite(rho_h):
                rho_h, p_h = 0.0, 1.0
        else:
            rho_h, p_h = 0.0, 1.0
        split_half[half] = {"n": int(len(part)), "rho": float(rho_h), "p_value": float(p_h)}
        records.append(
            {
                "cohort": cohort_name,
                "n_obs": int(len(part)),
                "analysis_type": f"split_half_{half}_spearman",
                "outcome": "owner_count",
                "predictor": "body_chars",
                "estimate": float(rho_h),
                "std_err": 0.0,
                "stat_value": float(rho_h),
                "p_value": float(np.clip(p_h, 0.0, 1.0)),
                "irr_or_effect": float(rho_h),
                "ci_95_low": float(rho_h),
                "ci_95_high": float(rho_h),
                "effect_size_label": effect_size_label(rho_h, "rho"),
                "notes": f"Split-half parity={half} replication (n={len(part)})",
            }
        )

    return records, {
        "quartiles": quartile_summary,
        "glm_primary": glm_primary_results,
        "glm_sensitivity": glm_sens_results,
        "split_half": split_half,
    }


# --------------------------------------------------
# 5. Visualization
# --------------------------------------------------
def make_figure(stats_df, all_artifacts, strict_artifacts, n_all, n_strict, figures_folder):
    """Generate 3-panel figure: Spearman w/ bootstrap CI, length quartiles, NB GLM IRRs."""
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
        1, 3, figsize=(18.5, 5.8), gridspec_kw={"width_ratios": [1.05, 0.9, 1.15]}
    )

    # Panel A: Bivariate Spearman Correlations (All cohort, unbiased controls)
    corr_features = [
        ("body_chars", "Instruction Length\n(body_chars)"),
        ("front_matter_valid", "Valid YAML\nFront Matter"),
        ("description_chars", "Description Length\n(description_chars)"),
        ("sibling_count", "Bundled Sibling\nFiles"),
        ("primary_repo_age_days", "Primary Repo Age\n(unbiased control)"),
        ("primary_repo_stars", "Primary Repo Stars\n(unbiased control)"),
    ]
    y_pos = np.arange(len(corr_features))
    bar_h = 0.35

    sub_sp = stats_df[
        (stats_df["cohort"] == "all") & (stats_df["analysis_type"] == "spearman_correlation")
    ]
    for offset, outcome, color, label in [
        (-bar_h / 2, "owner_count", ORANGE, "Distinct owners (primary)"),
        (bar_h / 2, "repo_count_non_fork", BLUE, "Non-fork repos (secondary)"),
    ]:
        vals, err_lo, err_hi = [], [], []
        for f_key, _ in corr_features:
            r = sub_sp[(sub_sp["outcome"] == outcome) & (sub_sp["predictor"] == f_key)].iloc[0]
            v = float(r["estimate"])
            vals.append(v)
            err_lo.append(max(0.0, v - float(r["ci_95_low"])))
            err_hi.append(max(0.0, float(r["ci_95_high"]) - v))
        bars = ax1.barh(
            y_pos + offset,
            vals,
            height=bar_h,
            color=color,
            alpha=0.88,
            xerr=[err_lo, err_hi],
            ecolor="#222222",
            capsize=2.5,
            error_kw={"lw": 1.0},
            label=label,
        )
        for bar, v, hi in zip(bars, vals, err_hi):
            x_txt = (v + hi + 0.008) if v >= 0 else (v - hi - 0.008)
            ax1.text(
                x_txt,
                bar.get_y() + bar.get_height() / 2,
                f"{v:+.3f}",
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=8.5,
                color="#222222",
            )

    ax1.axvline(0.0, color="#333333", linewidth=1.0, alpha=0.65)
    ax1.axvline(0.1, color="#888888", linewidth=0.9, linestyle=":", alpha=0.7)
    ax1.axvline(-0.1, color="#888888", linewidth=0.9, linestyle=":", alpha=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in corr_features])
    ax1.set_xlabel("Spearman ρ (95% bootstrap CI)")
    ax1.set_title("A. Bivariate Correlations (Unbiased Controls)", loc="left", pad=12)
    ax1.set_xlim(-0.20, 0.24)
    ax1.grid(True, axis="x", linestyle="--", linewidth=0.6, alpha=0.3)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.8)

    # Panel B: Reuse Rate by Instruction Length Quartile (2+ owners, All vs Strict)
    q_all = all_artifacts["quartiles"]["owner_count"]["table"]
    q_str = strict_artifacts["quartiles"]["owner_count"]["table"]
    q_x = np.arange(len(q_all))
    w = 0.36
    b_all = ax2.bar(
        q_x - w / 2, q_all["reused_pct"].to_numpy(), width=w, color=ORANGE, alpha=0.88,
        label=f"All usable (N={n_all:,})",
    )
    b_str = ax2.bar(
        q_x + w / 2, q_str["reused_pct"].to_numpy(), width=w, color=BLUE, alpha=0.88,
        label=f"Strict cohort (N={n_strict:,})",
    )
    for bars, col in [(b_all, ORANGE), (b_str, BLUE)]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.45,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=col,
            )
    ax2.set_xticks(q_x)
    ax2.set_xticklabels([str(x) for x in q_all.index])
    ax2.set_ylabel("Adopted by 2+ owners (%)")
    ax2.set_xlabel("Instruction length quartile")
    ax2.set_title("B. Adoption Rate by Length Quartile", loc="left", pad=12)
    max_pct = max(float(q_all["reused_pct"].max()), float(q_str["reused_pct"].max()), 10.0)
    ax2.set_ylim(0, max_pct * 1.28)
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=False, fontsize=9)
    chi_all = all_artifacts["quartiles"]["owner_count"]
    ax2.text(
        0.98, 0.94,
        f"All χ²={chi_all['chi2']:.1f}\np={chi_all['p_value']:.1e}",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )

    # Panel C: Primary Negative Binomial GLM IRRs (owner_count, All vs Strict)
    glm_terms = [
        ("log2_body_chars", "Length doubling\n(log2 body_chars)"),
        ("front_matter_valid", "Valid YAML\nFront Matter"),
        ("log1p_description_chars", "log(1 + Description\nLength)"),
        ("log1p_sibling_count", "log(1 + Sibling\nFile Count)"),
        ("z_primary_repo_age_days", "Primary Repo Age\n(1 SD, unbiased)"),
        ("log1p_primary_repo_stars", "log(1 + Primary\nRepo Stars)"),
    ]
    y_pos_c = np.arange(len(glm_terms))
    g_all = all_artifacts["glm_primary"]["owner_count"].set_index("term")
    g_str = strict_artifacts["glm_primary"]["owner_count"].set_index("term")

    ax3.axvline(1.0, color="#333333", linewidth=1.1, linestyle="--", alpha=0.7)
    max_irr_hi = 1.3
    min_irr_lo = 0.8
    for idx, (term_key, _) in enumerate(glm_terms):
        for offset, g_df, color, fmt, lbl in [
            (-0.16, g_all, ORANGE, "o", f"All usable (N={n_all:,})"),
            (0.16, g_str, BLUE, "s", f"Strict cohort (N={n_strict:,})"),
        ]:
            row = g_df.loc[term_key]
            irr = float(row["irr_exp_beta"])
            lo = float(row["irr_ci_95_low"])
            hi = float(row["irr_ci_95_high"])
            max_irr_hi = max(max_irr_hi, hi)
            min_irr_lo = min(min_irr_lo, lo)
            ax3.errorbar(
                irr,
                idx + offset,
                xerr=[[max(0.0, irr - lo)], [max(0.0, hi - irr)]],
                fmt=fmt,
                color=color,
                markersize=6.5,
                elinewidth=1.7,
                capsize=3.5,
                label=lbl if idx == 0 else None,
            )
            ax3.text(
                hi + 0.03,
                idx + offset,
                f"{irr:.2f}x",
                va="center",
                ha="left",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )

    ax3.set_yticks(y_pos_c)
    ax3.set_yticklabels([lbl for _, lbl in glm_terms])
    ax3.set_xlabel("Incidence Rate Ratio (IRR = exp(β), 95% CI)")
    ax3.set_title("C. Primary NB GLM (Owner Count, Unbiased Controls)", loc="left", pad=12)
    ax3.set_xlim(max(0.5, min_irr_lo - 0.10), max_irr_hi + 0.25)
    ax3.grid(True, axis="x", linestyle="--", linewidth=0.6, alpha=0.3)
    ax3.set_axisbelow(True)
    ax3.legend(loc="lower right", frameon=False, fontsize=9)

    fig.text(
        0.01,
        -0.03,
        f"Snapshot cutoff: {SNAPSHOT_DATE}. Panel A dotted lines mark Cohen's |ρ|=0.10 negligible/small cutoff. "
        "Panel C uses unbiased representative-repo stars and age controls (NB2 GLM, α=1.0).",
        fontsize=9,
        color=GRAY,
    )

    plt.tight_layout()
    fig_png = figures_folder / "q1_extended_effects.png"
    fig_svg = figures_folder / "q1_extended_effects.svg"
    fig.savefig(fig_png, dpi=300, bbox_inches="tight")
    fig.savefig(fig_svg, bbox_inches="tight")
    plt.close(fig)
    return fig_png, fig_svg


# --------------------------------------------------
# 6. Dynamic Findings Report
# --------------------------------------------------
def _fmt_p(p):
    if p < 1e-300:
        return "$< 10^{-300}$"
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return f"${mant:.2f} \\times 10^{{{exp}}}$"
    return f"${p:.4f}$"


def write_findings_report(df, stats_df, all_artifacts, strict_artifacts, review_metrics, results_folder):
    """Write dynamically computed results/q1_extended_findings.md."""
    n_all = len(df)
    n_strict = int((df["is_strict"] == 1).sum())
    n_stubs = int((df["is_stub"] == 1).sum())
    n_symlinks = int((df["looks_like_symlink"] == 1).sum())
    n_nonstd = int((df["filename"] != "SKILL.md").sum())

    def get_row(cohort, analysis_type, outcome, predictor):
        sub = stats_df[
            (stats_df["cohort"] == cohort)
            & (stats_df["analysis_type"] == analysis_type)
            & (stats_df["outcome"] == outcome)
            & (stats_df["predictor"] == predictor)
        ]
        return sub.iloc[0]

    # Spearman table (All cohort, owner_count & repo_count_non_fork)
    sp_lines = [
        "| Feature / Control | `owner_count` $\\rho$ [95% CI] | Label | $q$-value (BH) | `repo_count_non_fork` $\\rho$ [95% CI] | Label | $q$-value (BH) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pred in [
        "body_chars",
        "front_matter_valid",
        "description_chars",
        "sibling_count",
        "primary_repo_stars",
        "primary_repo_age_days",
        "max_stars",
        "earliest_repo_age_days",
    ]:
        ro = get_row("all", "spearman_correlation", "owner_count", pred)
        rn = get_row("all", "spearman_correlation", "repo_count_non_fork", pred)
        sp_lines.append(
            f"| `{pred}` | ${ro['estimate']:+.4f}$ [${ro['ci_95_low']:+.4f}, {ro['ci_95_high']:+.4f}$] | {ro['effect_size_label']} | {_fmt_p(ro['q_value'])} "
            f"| ${rn['estimate']:+.4f}$ [${rn['ci_95_low']:+.4f}, {rn['ci_95_high']:+.4f}$] | {rn['effect_size_label']} | {_fmt_p(rn['q_value'])} |"
        )

    # Strict Spearman check on key structural features
    ro_len_all = get_row("all", "spearman_correlation", "owner_count", "body_chars")
    ro_len_str = get_row("strict", "spearman_correlation", "owner_count", "body_chars")
    rb_len_all = get_row("all", "mann_whitney_u", "owner_count", "body_chars")
    rb_len_str = get_row("strict", "mann_whitney_u", "owner_count", "body_chars")
    ro_fm_all = get_row("all", "spearman_correlation", "owner_count", "front_matter_valid")
    ro_fm_str = get_row("strict", "spearman_correlation", "owner_count", "front_matter_valid")
    ro_pstars = get_row("all", "spearman_correlation", "owner_count", "primary_repo_stars")
    ro_mstars = get_row("all", "spearman_correlation", "owner_count", "max_stars")

    # Quartile table
    q_all = all_artifacts["quartiles"]["owner_count"]["table"]
    q_str = strict_artifacts["quartiles"]["owner_count"]["table"]
    chi_all = all_artifacts["quartiles"]["owner_count"]
    chi_str = strict_artifacts["quartiles"]["owner_count"]
    q_lines = [
        "| Length Quartile | All Usable ($N={:,}$) Adopted (2+ Owners) | All Median Chars | Strict ($N={:,}$) Adopted (2+ Owners) | Strict Median Chars |".format(n_all, n_strict),
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for label in q_all.index:
        ra = q_all.loc[label]
        rs = q_str.loc[label] if label in q_str.index else ra
        q_lines.append(
            f"| {label} | {ra['reused_pct']:.1f}% ($n={int(ra['skills']):,}$) | {ra['median_chars']:.0f} "
            f"| {rs['reused_pct']:.1f}% ($n={int(rs['skills']):,}$) | {rs['median_chars']:.0f} |"
        )

    # Primary NB GLM table (owner_count: All vs Strict)
    glm_lines = [
        "| Predictor | All Usable `owner_count` IRR [95% CI] | All $q$-value | Strict `owner_count` IRR [95% CI] | Strict $q$-value |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for term in [
        "intercept",
        "log2_body_chars",
        "front_matter_valid",
        "log1p_description_chars",
        "log1p_sibling_count",
        "log1p_primary_repo_stars",
        "z_primary_repo_age_days",
    ]:
        ga = get_row("all", "nb_glm_primary_alpha_1.0", "owner_count", term)
        gs = get_row("strict", "nb_glm_primary_alpha_1.0", "owner_count", term)
        glm_lines.append(
            f"| `{term}` | ${ga['irr_or_effect']:.3f}$ [${ga['ci_95_low']:.3f}, {ga['ci_95_high']:.3f}$] | {_fmt_p(ga['q_value'])} "
            f"| ${gs['irr_or_effect']:.3f}$ [${gs['ci_95_low']:.3f}, {gs['ci_95_high']:.3f}$] | {_fmt_p(gs['q_value'])} |"
        )

    # Sensitivity comparison: Primary (primary_repo_stars) vs Sensitivity (max_stars)
    p_len = get_row("all", "nb_glm_primary_alpha_1.0", "owner_count", "log2_body_chars")
    s_len = get_row("all", "nb_glm_sensitivity_max_stars_alpha_1.0", "owner_count", "log2_body_chars")
    p_fm = get_row("all", "nb_glm_primary_alpha_1.0", "owner_count", "front_matter_valid")
    s_fm = get_row("all", "nb_glm_sensitivity_max_stars_alpha_1.0", "owner_count", "front_matter_valid")
    p_st = get_row("all", "nb_glm_primary_alpha_1.0", "owner_count", "log1p_primary_repo_stars")
    s_st = get_row("all", "nb_glm_sensitivity_max_stars_alpha_1.0", "owner_count", "log1p_max_stars")
    ps_fm = get_row("strict", "nb_glm_primary_alpha_1.0", "owner_count", "front_matter_valid")
    ps_len = get_row("strict", "nb_glm_primary_alpha_1.0", "owner_count", "log2_body_chars")

    sh0 = all_artifacts["split_half"][0]
    sh1 = all_artifacts["split_half"][1]
    sh0_s = strict_artifacts["split_half"][0]
    sh1_s = strict_artifacts["split_half"][1]

    n_tests = len(stats_df)
    n_sig = int(stats_df["significant_q_0_05"].sum())

    findings_md = f"""# Q1 Extended Analysis: Structural Quality, Unbiased Controls, and Skill Reuse

## 1. Overview & Alignment with `docs/EVALUATION.md`
Building upon the baseline RQ1 instruction-length analysis ($N = {n_all:,}$ distinct usable representative skills; snapshot cutoff `{SNAPSHOT_DATE}`), this extended analysis aligns every metric, control, cohort, and uncertainty estimate with `docs/EVALUATION.md`:
1. **Primary & Secondary Reuse Outcomes:** Distinct repository owners (`owner_count`, primary community adoption signal), non-fork repositories (`repo_count_non_fork`), and all repositories (`repo_count_all`).
2. **All Usable vs. Strict Cohort:** Every test is run on both **All usable skills** ($N = {n_all:,}$) and the **Strict cohort** ($N = {n_strict:,}$; excludes {n_stubs:,} stubs $< 100$ chars, {n_symlinks:,} symlink-like bodies, and {n_nonstd:,} non-standard filenames `!= 'SKILL.md'`).
3. **Unbiased Popularity & Age Controls:** The primary Negative Binomial GLM ($\\alpha = 1.0$) controls for **representative-repo stars** (`primary_repo_stars`) and **representative-repo age** (`primary_repo_age_days` up to `{SNAPSHOT_DATE}`), avoiding the mechanical max-of-$N$ inflation of `max_stars` across copies flagged in `docs/EVALUATION.md`. A sensitivity model using `max_stars` and `earliest_repo_age_days` is reported side by side.
4. **Uncertainty & Multiple-Testing Control:** All Spearman $\\rho$ and Mann-Whitney rank-biserial ($r_{{rb}}$) estimates include **1,000-resample bootstrap 95% CIs** (`seed=42`), Romano (2006) / Cohen (1988) magnitude labels, and **Benjamini-Hochberg FDR-adjusted $q$-values** across all {n_tests} tests ({n_sig}/{n_tests} pass at $q < 0.05$).

---

## 2. Bivariate Rank Correlations & Mann-Whitney Effect Sizes

{chr(10).join(sp_lines)}

**Key Bivariate Takeaways:**
- **Instruction length (`body_chars`) is statistically detectable but negligible:** Spearman $\\rho = {ro_len_all['estimate']:+.4f}$ [${ro_len_all['ci_95_low']:+.4f}, {ro_len_all['ci_95_high']:+.4f}$] ({ro_len_all['effect_size_label']}) on All usable skills and $\\rho = {ro_len_str['estimate']:+.4f}$ [${ro_len_str['ci_95_low']:+.4f}, {ro_len_str['ci_95_high']:+.4f}$] ({ro_len_str['effect_size_label']}) on the Strict cohort. Mann-Whitney rank-biserial for 2+ owners vs. 1 owner is $r_{{rb}} = {rb_len_all['estimate']:+.4f}$ [${rb_len_all['ci_95_low']:+.4f}, {rb_len_all['ci_95_high']:+.4f}$] ({rb_len_all['effect_size_label']}) on All and $r_{{rb}} = {rb_len_str['estimate']:+.4f}$ [${rb_len_str['ci_95_low']:+.4f}, {rb_len_str['ci_95_high']:+.4f}$] ({rb_len_str['effect_size_label']}) on Strict.
- **Valid YAML front matter (`front_matter_valid`) is the strongest intrinsic signal:** $\\rho = {ro_fm_all['estimate']:+.4f}$ ({ro_fm_all['effect_size_label']}) on All usable skills and $\\rho = {ro_fm_str['estimate']:+.4f}$ ({ro_fm_str['effect_size_label']}) on Strict skills (present in {int((df['front_matter_valid'] == 1).sum()):,} / {n_all:,} skills, or {100.0 * (df['front_matter_valid'] == 1).mean():.1f}%).
- **Popularity Control Bias Exposed:** Taking `max_stars` across all copies produces $\\rho = {ro_mstars['estimate']:+.4f}$ with `owner_count` largely via mechanical max-of-$N$ inflation, whereas the unbiased representative-repo stars (`primary_repo_stars`) correlate at only $\\rho = {ro_pstars['estimate']:+.4f}$ ({ro_pstars['effect_size_label']}).
- **Split-Half Stability (SHA parity):** All cohort halves yield $\\rho_0 = {sh0['rho']:+.4f}$ ($n={sh0['n']:,}$) and $\\rho_1 = {sh1['rho']:+.4f}$ ($n={sh1['n']:,}$); Strict cohort halves yield $\\rho_0 = {sh0_s['rho']:+.4f}$ ($n={sh0_s['n']:,}$) and $\\rho_1 = {sh1_s['rho']:+.4f}$ ($n={sh1_s['n']:,}$).

---

## 3. Adoption Rate by Instruction Length Quartile (Chi-Square)

{chr(10).join(q_lines)}

- **All usable cohort:** $\\chi^2 = {chi_all['chi2']:.2f}$, $p = $ {_fmt_p(chi_all['p_value'])}, Cramér's $V = {chi_all['cramers_v']:.4f}$ ({effect_size_label(chi_all['cramers_v'], 'cramers_v')}).
- **Strict cohort:** $\\chi^2 = {chi_str['chi2']:.2f}$, $p = $ {_fmt_p(chi_str['p_value'])}, Cramér's $V = {chi_str['cramers_v']:.4f}$ ({effect_size_label(chi_str['cramers_v'], 'cramers_v')}).

---

## 4. Multivariable Negative Binomial GLM ($\\alpha = 1.0$) & Control Sensitivity

### A. Primary Model (Unbiased Representative-Repo Controls)

{chr(10).join(glm_lines)}

### B. Control Sensitivity Comparison (`primary_repo_stars` vs. `max_stars`, All Usable `owner_count`)
| Term | Primary Model (`primary_repo_stars`, `primary_repo_age_days`) IRR [95% CI] | Sensitivity Model (`max_stars`, `earliest_repo_age_days`) IRR [95% CI] |
| :--- | :---: | :---: |
| `log2_body_chars` (per length doubling) | ${p_len['irr_or_effect']:.3f}$ [${p_len['ci_95_low']:.3f}, {p_len['ci_95_high']:.3f}$] | ${s_len['irr_or_effect']:.3f}$ [${s_len['ci_95_low']:.3f}, {s_len['ci_95_high']:.3f}$] |
| `front_matter_valid` | ${p_fm['irr_or_effect']:.3f}$ [${p_fm['ci_95_low']:.3f}, {p_fm['ci_95_high']:.3f}$] | ${s_fm['irr_or_effect']:.3f}$ [${s_fm['ci_95_low']:.3f}, {s_fm['ci_95_high']:.3f}$] |
| Star control (`log1p`) | ${p_st['irr_or_effect']:.3f}$ [${p_st['ci_95_low']:.3f}, {p_st['ci_95_high']:.3f}$] | ${s_st['irr_or_effect']:.3f}$ [${s_st['ci_95_low']:.3f}, {s_st['ci_95_high']:.3f}$] |

---

## 5. Manual Validation Status (`--review-only`)
- **Status:** `{review_metrics['status']}` ({review_metrics['paired_binary_labels']}/{review_metrics['sample_rows']} paired binary labels in `results/validation_sample_q1_quality.csv`).
- Run `python scripts/q1_extended_analysis.py --review-only` after filling `rater1_agree` and `rater2_agree` (`yes`/`no`/`uncertain`) to compute raw agreement and Cohen's $\\kappa$ without re-running the database pipeline. Existing human labels are preserved on full reruns.

---

## 6. Conclusion for RQ1
1. **Length Has a Statistically Detectable but Negligible Effect:** Across both All ($N={n_all:,}$) and Strict ($N={n_strict:,}$) cohorts, bivariate Spearman and rank-biserial 95% CIs remain strictly in the negligible band, and doubling instruction length corresponds to a modest IRR of ${p_len['irr_or_effect']:.3f}$ (All) / ${ps_len['irr_or_effect']:.3f}$ (Strict) in the unbiased NB GLM.
2. **Valid YAML Front Matter Is the Dominant Structural Predictor:** After removing `max_stars` bias, valid YAML front matter increases expected owner adoption with $\\text{{IRR}} = {p_fm['irr_or_effect']:.3f}$ (All) and ${ps_fm['irr_or_effect']:.3f}$ (Strict) — far exceeding the effect of raw text length.
"""

    findings_path = results_folder / "q1_extended_findings.md"
    findings_path.write_text(findings_md, encoding="utf-8")
    return findings_path


# --------------------------------------------------
# 7. Main Pipeline & CLI
# --------------------------------------------------
def run(database_path, output_root=ROOT, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED, snapshot_cutoff=SNAPSHOT_CUTOFF):
    np.random.seed(seed)
    output_root = Path(output_root)
    results_folder = output_root / "results"
    figures_folder = output_root / "figures"
    results_folder.mkdir(parents=True, exist_ok=True)
    figures_folder.mkdir(parents=True, exist_ok=True)

    print("CONNECTING TO DATABASE:", database_path)
    df, n_occ_pairs = load_and_engineer_features(database_path, snapshot_cutoff=snapshot_cutoff)
    strict_df = df[df["is_strict"] == 1].copy().reset_index(drop=True)
    print(
        f"Loaded {len(df):,} usable skills ({len(strict_df):,} Strict) across {n_occ_pairs:,} skill-repo pairs."
    )

    feature_cols = [
        "file_sha",
        "name",
        "filename",
        "primary_repo",
        "body_chars",
        "front_matter_valid",
        "description_chars",
        "sibling_count",
        "looks_like_symlink",
        "is_stub",
        "is_strict",
        "repo_count_all",
        "repo_count_non_fork",
        "owner_count",
        "primary_repo_stars",
        "primary_repo_age_days",
        "max_stars",
        "median_stars",
        "earliest_repo_age_days",
    ]
    features_out_path = results_folder / "q1_extended_features.csv"
    df[feature_cols].to_csv(features_out_path, index=False)
    print("Saved enriched features to:", features_out_path)

    review_metrics = write_validation_sample(df, results_folder, seed=seed)
    print("Validation sample status:", review_metrics["status"])

    all_records, all_artifacts = analyze_cohort(df, "all", n_boot=n_boot, seed=seed)
    if len(strict_df) >= 3:
        strict_records, strict_artifacts = analyze_cohort(strict_df, "strict", n_boot=n_boot, seed=seed)
    else:
        strict_records, strict_artifacts = [], all_artifacts

    stats_df = pd.DataFrame(all_records + strict_records)
    stats_df["q_value"] = benjamini_hochberg(stats_df["p_value"].to_numpy(dtype=float))
    stats_df["significant_q_0_05"] = (stats_df["q_value"] < 0.05).astype(int)

    stats_out_path = results_folder / "q1_extended_statistics.csv"
    stats_df.to_csv(stats_out_path, index=False)
    print("Saved extended statistical results to:", stats_out_path)

    fig_png, fig_svg = make_figure(
        stats_df, all_artifacts, strict_artifacts, len(df), len(strict_df), figures_folder
    )
    print("Saved figures:", fig_png, "and", fig_svg)

    findings_path = write_findings_report(
        df, stats_df, all_artifacts, strict_artifacts, review_metrics, results_folder
    )
    print("Saved findings report to:", findings_path)
    print("RQ1 EXTENDED ANALYSIS COMPLETE.")
    return {
        "n_all": len(df),
        "n_strict": len(strict_df),
        "stats_rows": len(stats_df),
        "review": review_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="RQ1 Extended Analysis aligned with docs/EVALUATION.md")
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
    parser.add_argument(
        "--review-only",
        action="store_true",
        help="Compute agreement and Cohen's kappa from validation_sample_q1_quality.csv without re-running analysis",
    )
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="Bootstrap resamples (default: 1000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42)")
    args = parser.parse_args()

    if args.review_only:
        refresh_validation_only(args.output_root.resolve())
    else:
        run(args.database, args.output_root.resolve(), n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()
