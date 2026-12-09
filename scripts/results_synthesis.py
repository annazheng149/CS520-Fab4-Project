"""
Results synthesis for the final report (Sections 4 and 5).

Reads the committed outputs of the RQ1, RQ2 and RQ3 analyses (no database
needed) and produces:

    results/final/headline_results.csv       every number quoted in Section 4,
                                             with its test, N and source file
    results/final/rq2_precision_by_band.csv  human-judged precision of the
                                             near-duplicate detector per
                                             Jaccard band (Wilson 95% CI)
    results/final/rq2_high_precision_rate.csv near-copy rates at each
                                             threshold next to the precision
                                             observed at or above it
    results/final/rq2_precision_by_owner.csv same, split by whether the two
                                             copies have different owners
    results/final/manual_agreement.csv       agreement and Cohen's kappa for
                                             both manual audits
    figures/final_rq2_precision_by_band.png
    figures/report_rq1.png, report_rq2.png, report_rq3.png
                                             compact two-panel figures used as
                                             Figures 1 to 3 of the report

Run after the RQ scripts:
    python scripts/results_synthesis.py
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BANDS = [(0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.0001)]
SNAPSHOT = "2026-07-23"


def wilson_interval(successes, n, z=1.959964):
    """95% Wilson score interval for a proportion. Returns (low, high)."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def consensus_labels(frame, col_1, col_2):
    """Keep rows where both raters gave the same yes/no label.

    Returns a Series of 1 (yes) / 0 (no). Uncertain or disagreeing rows are dropped.
    """
    a = frame[col_1].astype(str).str.strip().str.lower()
    b = frame[col_2].astype(str).str.strip().str.lower()
    keep = a.isin(["yes", "no"]) & (a == b)
    return (a[keep] == "yes").astype(int)


def cohens_kappa(frame, col_1, col_2):
    """Agreement statistics over rows where both raters gave a yes/no label."""
    a = frame[col_1].astype(str).str.strip().str.lower()
    b = frame[col_2].astype(str).str.strip().str.lower()
    both = a.isin(["yes", "no"]) & b.isin(["yes", "no"])
    a, b = a[both], b[both]
    n = len(a)
    if n == 0:
        return {"paired_labels": 0, "raw_agreement": float("nan"), "cohens_kappa": float("nan")}
    observed = (a == b).mean()
    p_yes_a, p_yes_b = (a == "yes").mean(), (b == "yes").mean()
    expected = p_yes_a * p_yes_b + (1 - p_yes_a) * (1 - p_yes_b)
    kappa = 1.0 if expected == 1 else (observed - expected) / (1 - expected)
    return {"paired_labels": n, "raw_agreement": observed, "cohens_kappa": kappa}


def precision_by_band(review, bands=BANDS):
    """Human-judged precision of near-duplicate pairs in each Jaccard band."""
    labels = consensus_labels(review, "rater1_is_clone", "rater2_is_clone")
    labelled = review.loc[labels.index].assign(is_copy=labels)
    rows = []
    for low, high in bands:
        part = labelled[(labelled["jaccard_exact"] >= low) & (labelled["jaccard_exact"] < high)]
        n, yes = len(part), int(part["is_copy"].sum())
        ci_low, ci_high = wilson_interval(yes, n)
        rows.append({"band": f"{low:.2f}-{min(high, 1.0):.2f}", "jaccard_low": low,
                     "labelled_pairs": n, "true_modified_copies": yes,
                     "precision": yes / n if n else float("nan"),
                     "ci_95_low": ci_low, "ci_95_high": ci_high})
    n, yes = len(labelled), int(labelled["is_copy"].sum())
    ci_low, ci_high = wilson_interval(yes, n)
    rows.append({"band": "all >= 0.80", "jaccard_low": 0.80, "labelled_pairs": n,
                 "true_modified_copies": yes, "precision": yes / n if n else float("nan"),
                 "ci_95_low": ci_low, "ci_95_high": ci_high})
    return pd.DataFrame(rows), labelled


def precision_at_or_above(labelled, threshold):
    part = labelled[labelled["jaccard_exact"] >= threshold]
    n, yes = len(part), int(part["is_copy"].sum())
    ci_low, ci_high = wilson_interval(yes, n)
    return n, yes, (yes / n if n else float("nan")), ci_low, ci_high

BLUE, ORANGE, INK, MUTED, GRID = "#3f6fb0", "#d9823b", "#1f1f1f", "#5c5c5c", "#e3e3e3"


def kaplan_meier(durations, events):
    """Kaplan-Meier survival curve as an array of (time, survival) steps."""
    d = pd.Series(durations, dtype=float).to_numpy()
    e = pd.Series(events, dtype=int).to_numpy()
    steps, survival = [(0.0, 1.0)], 1.0
    for t in sorted(set(d[e == 1])):
        at_risk = (d >= t).sum()
        survival *= 1 - ((d == t) & (e == 1)).sum() / at_risk
        steps.append((t, survival))
    return pd.DataFrame(steps, columns=["days", "survival"])


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def report_figures(figures, q1, adoption, bands, high, summary, metrics, q3):
    """Compact two-panel figures, one per RQ, sized for a 6.5-inch report column."""
    plt.rcParams.update({"font.size": 8})

    # RQ1: adoption by length quartile, and model effects (All vs Strict)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.5), dpi=300, gridspec_kw={"width_ratios": [1, 1.25]})
    share = adoption.groupby("quartile", observed=True)["owner_count"].apply(lambda v: (v > 1).mean() * 100)
    a.bar(range(4), share.values, color=BLUE, width=0.6)
    for i, v in enumerate(share.values):
        a.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8, color=INK)
    a.set_xticks(range(4), ["Q1\nshortest", "Q2", "Q3", "Q4\nlongest"])
    a.set_ylim(0, 28)
    a.set_ylabel("Adopted by 2+ owners (%)", fontsize=8, color=MUTED)
    a.set_title("A. Adoption by length quartile", loc="left", fontsize=9)
    a.text(0.02, 0.97, "chi2 = 65.3, Cramer's V = 0.07", transform=a.transAxes, fontsize=7, color=MUTED, va="top")
    _style(a)
    terms = [("log2_body_chars", "Length doubled"), ("front_matter_valid", "Valid YAML front matter"),
             ("log1p_primary_repo_stars", "Repo stars (log)")]
    for offset, cohort, color, marker in [(0.15, "all", BLUE, "o"), (-0.15, "strict", ORANGE, "s")]:
        sel = q1[(q1["cohort"] == cohort) & (q1["analysis_type"] == "nb_glm_primary_alpha_1.0")
                 & (q1["outcome"] == "owner_count")].set_index("predictor")
        for i, (term, _) in enumerate(terms):
            r = sel.loc[term]
            b.errorbar(r.irr_or_effect, i + offset, xerr=[[r.irr_or_effect - r.ci_95_low], [r.ci_95_high - r.irr_or_effect]],
                       fmt=marker, color=color, ms=4, capsize=2, lw=1, label=f"{cohort.title()}" if i == 0 else None)
            b.text(r.ci_95_high + 0.04, i + offset, f"{r.irr_or_effect:.2f}x", va="center", fontsize=7, color=color)
    b.axvline(1, color=MUTED, lw=0.8, ls="--")
    b.set_yticks(range(3), [t[1] for t in terms])
    b.set_xlim(0.8, 2.9)
    b.set_xlabel("IRR on # adopting owners (95% CI)", fontsize=8, color=MUTED)
    b.set_title("B. Negative binomial model", loc="left", fontsize=9)
    b.legend(fontsize=7, frameon=False, loc="lower right")
    _style(b)
    b.grid(axis="x", color=GRID, linewidth=0.6)
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(figures / "report_rq1.png")
    plt.close(fig)

    # RQ2: raw vs verified reuse, and human precision by band
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.5), dpi=300, gridspec_kw={"width_ratios": [1.2, 1]})
    exact = summary["reuse"]["multi_repo_all"] / summary["data_quality"]["usable_representatives"] * 100
    rows = [("Exact copy in\n2+ repos", exact, BLUE)]
    for t in [0.80, 0.85, 0.90]:
        r = high[abs(high["jaccard_threshold"] - t) < 1e-9].iloc[0]
        rows.append((f"Near-dup\nJ >= {t:.2f}", r.share_of_assessed * 100, ORANGE))
    a.bar(range(len(rows)), [r[1] for r in rows], color=[r[2] for r in rows], width=0.6)
    for i, (_, v, _) in enumerate(rows):
        label = f"{v:.1f}%"
        if i > 0:
            r = high.iloc[[1, 2, 3][i - 1]]
            label += f"\nprec. {int(r.true_copies_at_or_above)}/{int(r.labelled_pairs_at_or_above)}"
        a.text(i, v + 0.5, label, ha="center", fontsize=7, color=INK)
    a.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
    a.set_ylim(0, 27)
    a.set_ylabel("Share of skills (%)", fontsize=8, color=MUTED)
    a.set_title("A. Exact vs near-duplicate reuse", loc="left", fontsize=9)
    _style(a)
    plot = bands[bands["band"] != "all >= 0.80"]
    err = [(plot["precision"] - plot["ci_95_low"]).clip(lower=0) * 100,
           (plot["ci_95_high"] - plot["precision"]).clip(lower=0) * 100]
    b.bar(range(len(plot)), plot["precision"] * 100, color=ORANGE, width=0.6)
    b.errorbar(range(len(plot)), plot["precision"] * 100, yerr=err, fmt="none", ecolor=MUTED, capsize=3, lw=0.8)
    for i, r in enumerate(plot.itertuples()):
        b.text(i, r.ci_95_high * 100 + 3, f"{r.true_modified_copies}/{r.labelled_pairs}", ha="center", fontsize=7, color=INK)
    b.set_xticks(range(len(plot)), [x.replace("-", "-\n") for x in plot["band"]], fontsize=7)
    b.set_ylim(0, 118)
    b.set_ylabel("Confirmed modified copies (%)", fontsize=8, color=MUTED)
    b.set_xlabel("Jaccard band", fontsize=8, color=MUTED)
    b.set_title("B. Human precision by band", loc="left", fontsize=9)
    _style(b)
    fig.tight_layout()
    fig.savefig(figures / "report_rq2.png")
    plt.close(fig)

    # RQ3: survival by adoption and by stars
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), dpi=300, sharey=True)
    for ax, flag, names, key, title in [
        (axes[0], "is_adopted_2plus_owners", ("2+ owners", "1 owner"), "adopted_2plus_owners_vs_single_owner", "A. By adoption"),
        (axes[1], "is_popular_stars", (">= 2 stars", "< 2 stars"), "popular_stars_ge_2_vs_rest", "B. By repository stars"),
    ]:
        for value, name, color in [(1, names[0], ORANGE), (0, names[1], BLUE)]:
            part = metrics[metrics[flag] == value]
            curve = kaplan_meier(part["duration_days"], part["event"])
            ax.step(curve["days"], curve["survival"] * 100, where="post", color=color, lw=1.3,
                    label=f"{name} (n={len(part):,})")
        km = q3[(q3["cohort"] == "all_history_skills") & (q3["analysis_type"] == "kaplan_meier_logrank_90d")
                & (q3["comparison_or_predictor"] == key)].iloc[0]
        ax.text(0.97, 0.04, f"log-rank p = {km.p_value:.1g}", transform=ax.transAxes, ha="right", fontsize=7, color=MUTED)
        ax.set_xlim(0, 150)
        ax.set_ylim(0, 102)
        ax.set_xlabel("Maintenance duration (days)", fontsize=8, color=MUTED)
        ax.set_title(title, loc="left", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        _style(ax)
    axes[0].set_ylabel("Not yet inactive 90+ days (%)", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(figures / "report_rq3.png")
    plt.close(fig)


def main(project_folder=None):
    root = Path(project_folder) if project_folder else Path(__file__).resolve().parent.parent
    results = root / "results"
    out = results / "final"
    figures = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(exist_ok=True)

    rows = []

    def add(rq, claim, value, ci_low=None, ci_high=None, test="", n=None, source="", note=""):
        rows.append({"rq": rq, "claim": claim, "value": value, "ci_95_low": ci_low,
                     "ci_95_high": ci_high, "test": test, "n": n, "source": source, "note": note})

    # ---------------- RQ1 ----------------
    q1 = pd.read_csv(results / "q1_extended_statistics.csv")

    def q1_row(cohort, analysis, outcome, predictor):
        sel = q1[(q1["cohort"] == cohort) & (q1["analysis_type"] == analysis)
                 & (q1["outcome"] == outcome) & (q1["predictor"] == predictor)]
        if len(sel) != 1:
            raise ValueError(f"Expected one RQ1 row for {cohort}/{analysis}/{outcome}/{predictor}, got {len(sel)}")
        return sel.iloc[0]

    src = "results/q1_extended_statistics.csv"
    for cohort in ["all", "strict"]:
        r = q1_row(cohort, "spearman_correlation", "owner_count", "body_chars")
        add("RQ1", f"Spearman length vs owner_count ({cohort})", r.estimate, r.ci_95_low, r.ci_95_high,
            "Spearman, 1,000-resample bootstrap CI", int(r.n_obs), src, r.effect_size_label)
        r = q1_row(cohort, "mann_whitney_u", "owner_count", "body_chars")
        add("RQ1", f"Rank-biserial length, 2+ owners vs 1 ({cohort})", r.irr_or_effect, r.ci_95_low,
            r.ci_95_high, "Mann-Whitney U", int(r.n_obs), src, r.effect_size_label)
        for predictor, label in [("log2_body_chars", "IRR per doubling of length"),
                                 ("front_matter_valid", "IRR valid YAML front matter"),
                                 ("log1p_primary_repo_stars", "IRR representative-repo stars (log)")]:
            r = q1_row(cohort, "nb_glm_primary_alpha_1.0", "owner_count", predictor)
            add("RQ1", f"{label} ({cohort})", r.irr_or_effect, r.ci_95_low, r.ci_95_high,
                "Negative binomial GLM, alpha = 1.0", int(r.n_obs), src, f"q = {r.q_value:.2g}")
    r = q1_row("all", "nb_glm_sensitivity_max_stars_alpha_1.0", "owner_count", "log2_body_chars")
    add("RQ1", "IRR per doubling of length, max_stars controls (all)", r.irr_or_effect, r.ci_95_low,
        r.ci_95_high, "Negative binomial GLM sensitivity", int(r.n_obs), src)
    r = q1_row("all", "nb_glm_sensitivity_max_stars_alpha_1.0", "owner_count", "front_matter_valid")
    add("RQ1", "IRR valid YAML front matter, max_stars controls (all)", r.irr_or_effect, r.ci_95_low,
        r.ci_95_high, "Negative binomial GLM sensitivity", int(r.n_obs), src)
    for predictor in ["max_stars", "primary_repo_stars"]:
        r = q1_row("all", "spearman_correlation", "owner_count", predictor)
        add("RQ1", f"Spearman {predictor} vs owner_count (all)", r.estimate, r.ci_95_low, r.ci_95_high,
            "Spearman", int(r.n_obs), src, r.effect_size_label)
    for cohort in ["all", "strict"]:
        sel = q1_row(cohort, "chi_square_length_quartiles", "owner_count", "body_chars_quartile")
        add("RQ1", f"Chi-square adoption across length quartiles ({cohort})", sel.stat_value, test="Chi-square",
            n=int(sel.n_obs), source=src, note=f"Cramer's V = {sel.irr_or_effect:.3f}, p = {sel.p_value:.2g}")
        for half in [0, 1]:
            r = q1_row(cohort, f"split_half_{half}_spearman", "owner_count", "body_chars")
            add("RQ1", f"Split-half {half} Spearman length vs owner_count ({cohort})", r.estimate,
                test="Spearman", n=int(r.n_obs), source=src)
    adoption = pd.read_csv(results / "q1_extended_features.csv")
    adoption = adoption[adoption["body_chars"] > 0].copy()
    adoption["quartile"] = pd.qcut(adoption["body_chars"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    for quartile, share in adoption.groupby("quartile", observed=True)["owner_count"].apply(lambda s: (s > 1).mean()).items():
        add("RQ1", f"Share adopted by 2+ owners, length {quartile} (all)", share,
            n=int((adoption["quartile"] == quartile).sum()), source="results/q1_extended_features.csv")

    # ---------------- RQ2 ----------------
    summary = json.loads((results / "q2_summary.json").read_text())
    quality = summary["data_quality"]
    exact = summary["exact_baselines"][0]
    add("RQ2", "Redundant file occurrences beyond one per hash",
        exact["redundant_occurrences"] / exact["file_occurrences"], n=exact["file_occurrences"],
        source="results/q2_summary.json", note=f"{exact['redundant_occurrences']:,} of {exact['file_occurrences']:,}")
    usable = quality["usable_representatives"]
    for key, label in [("multi_repo_all", "Usable skills in 2+ repositories"),
                       ("multi_owner_all", "Usable skills in 2+ owners")]:
        add("RQ2", label, summary["reuse"][key] / usable, n=usable, source="results/q2_summary.json",
            note=f"{summary['reuse'][key]:,} of {usable:,}")
    sensitivity = pd.read_csv(results / "q2_threshold_sensitivity.csv")
    for row in sensitivity.itertuples():
        add("RQ2", f"Skills with a cross-repo near-duplicate, J >= {row.jaccard_threshold:.2f} ({row.population})",
            row.cross_repo_near_duplicate_pct / 100, n=int(row.skills_assessed),
            test="MinHash/LSH candidates, exact Jaccard", source="results/q2_threshold_sensitivity.csv",
            note=f"{int(row.cross_repo_near_duplicate_skills)} skills, {int(row.cross_repo_pairs)} cross-repo pairs")
    audit = summary["retrieval_audit"]
    add("RQ2", "Retrieval audit: exact-threshold matches found by LSH", audit["observed_retrieval_fraction"],
        n=audit["exact_matches"], test="Brute-force check of 16 anchors", source="results/q2_summary.json",
        note=f"{audit['missed_matches']} missed in {audit['comparisons']:,} comparisons")

    review = pd.read_csv(results / "validation_sample_q2_duplicates.csv", keep_default_na=False)
    review["jaccard_exact"] = review["jaccard_exact"].astype(float)
    bands, labelled = precision_by_band(review)
    bands.to_csv(out / "rq2_precision_by_band.csv", index=False)
    for band in bands.itertuples():
        add("RQ2", f"Human precision, Jaccard {band.band}", band.precision, band.ci_95_low, band.ci_95_high,
            "Two-rater consensus, Wilson CI", int(band.labelled_pairs), "results/validation_sample_q2_duplicates.csv",
            f"{band.true_modified_copies} of {band.labelled_pairs} are modified copies")

    owner_rows = []
    for flag, label in [(True, "different owners"), (False, "same owner")]:
        part = labelled[labelled["cross_owner_all"].astype(str).str.lower() == str(flag).lower()]
        n, yes = len(part), int(part["is_copy"].sum())
        ci_low, ci_high = wilson_interval(yes, n)
        owner_rows.append({"owner_relation": label, "labelled_pairs": n, "true_modified_copies": yes,
                           "precision": yes / n if n else float("nan"), "ci_95_low": ci_low, "ci_95_high": ci_high})
        add("RQ2", f"Human precision, pairs across {label}", yes / n if n else float("nan"), ci_low, ci_high,
            "Two-rater consensus, Wilson CI", n, "results/validation_sample_q2_duplicates.csv",
            f"{yes} of {n} are modified copies")
    pd.DataFrame(owner_rows).to_csv(out / "rq2_precision_by_owner.csv", index=False)

    high = []
    eligible = sensitivity[sensitivity["population"] == "eligible"]
    for row in eligible.itertuples():
        # The review sample only covers pairs at J >= 0.80, so no precision below that.
        if row.jaccard_threshold < 0.80 - 1e-9:
            n, yes, precision, ci_low, ci_high = 0, 0, float("nan"), float("nan"), float("nan")
        else:
            n, yes, precision, ci_low, ci_high = precision_at_or_above(labelled, row.jaccard_threshold)
        high.append({"jaccard_threshold": row.jaccard_threshold,
                     "skills_with_cross_repo_near_duplicate": int(row.cross_repo_near_duplicate_skills),
                     "share_of_assessed": row.cross_repo_near_duplicate_pct / 100,
                     "labelled_pairs_at_or_above": n, "true_copies_at_or_above": yes,
                     "precision_at_or_above": precision, "precision_ci_low": ci_low,
                     "precision_ci_high": ci_high})
    high = pd.DataFrame(high)
    high.to_csv(out / "rq2_high_precision_rate.csv", index=False)

    # ---------------- Manual audits ----------------
    agreement = []
    q1_review = pd.read_csv(results / "validation_sample_q1_quality.csv", keep_default_na=False)
    for name, frame, c1, c2, path in [
        ("RQ1 parser audit (50 skills)", q1_review, "rater1_agree", "rater2_agree", "results/validation_sample_q1_quality.csv"),
        ("RQ2 near-duplicate review (50 pairs)", review, "rater1_is_clone", "rater2_is_clone",
         "results/validation_sample_q2_duplicates.csv"),
    ]:
        stats = cohens_kappa(frame, c1, c2)
        yes = consensus_labels(frame, c1, c2)
        stats.update({"audit": name, "consensus_yes": int(yes.sum()), "consensus_labelled": len(yes), "source": path})
        agreement.append(stats)
        add("RQ1" if name.startswith("RQ1") else "RQ2", f"{name}: Cohen's kappa", stats["cohens_kappa"],
            test="Cohen's kappa", n=stats["paired_labels"], source=path,
            note=f"consensus yes {stats['consensus_yes']} of {stats['consensus_labelled']}")
    pd.DataFrame(agreement)[["audit", "paired_labels", "raw_agreement", "cohens_kappa",
                             "consensus_yes", "consensus_labelled", "source"]].to_csv(
        out / "manual_agreement.csv", index=False)

    # ---------------- RQ3 ----------------
    metrics = pd.read_csv(results / "q3_maintenance_metrics.csv")
    msrc = "results/q3_maintenance_metrics.csv"
    add("RQ3", "Skills with a single commit", (metrics["total_commits"] == 1).mean(), n=len(metrics), source=msrc)
    add("RQ3", "Median skill age (days)", metrics["days_since_first_commit"].median(), n=len(metrics),
        source=msrc, note=f"snapshot {SNAPSHOT}")
    eligible90 = metrics[metrics["eligible_90d"] == 1]
    add("RQ3", "Inactive >= 90 days among skills aged >= 90 days", eligible90["is_abandoned_90d"].mean(),
        n=len(eligible90), source=msrc)
    q3 = pd.read_csv(results / "q3_statistics.csv")
    qsrc = "results/q3_statistics.csv"
    groups = {"adopted_2plus_owners_vs_single_owner": "adopted (2+ owners)",
              "popular_stars_ge_2_vs_rest": "starred (>= 2 stars)"}
    for key, label in groups.items():
        chi = q3[(q3["cohort"] == "chi2_all_90d") & (q3["comparison_or_predictor"] == key)].iloc[0]
        add("RQ3", f"90-day inactive: {label} vs others", chi.group1_mean, test="Chi-square",
            n=int(chi.group1_n + chi.group0_n), source=qsrc,
            note=f"others {chi.group0_mean:.3f}; chi2 = {chi.stat_value:.2f}, p = {chi.p_value:.2g}")
        km = q3[(q3["cohort"] == "all_history_skills") & (q3["analysis_type"] == "kaplan_meier_logrank_90d")
                & (q3["comparison_or_predictor"] == key)].iloc[0]
        add("RQ3", f"Kaplan-Meier log-rank: {label} vs others", km.stat_value, test="Log-rank",
            n=int(km.group1_n + km.group0_n), source=qsrc, note=f"p = {km.p_value:.2g}")
        mw = q3[(q3["cohort"] == "all_history_skills") & (q3["analysis_type"] == "mann_whitney_u")
                & (q3["comparison_or_predictor"] == key) & (q3["outcome"] == "update_rate_per_30d")].iloc[0]
        add("RQ3", f"Rank-biserial update rate: {label} vs others", mw.effect_size, mw.ci_95_low, mw.ci_95_high,
            "Mann-Whitney U", int(mw.group1_n + mw.group0_n), qsrc, mw.effect_size_label)
        ps = q3[(q3["cohort"] == "all_history_skills") & (q3["analysis_type"] == "partial_spearman_age_controlled")
                & (q3["comparison_or_predictor"] == ("owner_count" if key.startswith("adopted") else "primary_repo_stars"))
                & (q3["outcome"] == "update_rate_per_30d")].iloc[0]
        add("RQ3", f"Age-controlled partial Spearman, {label.split(' ')[0]} vs update rate", ps.effect_size,
            ps.ci_95_low, ps.ci_95_high, "Partial Spearman (age)", int(ps.n_total), qsrc, ps.effect_size_label)

    pd.DataFrame(rows).to_csv(out / "headline_results.csv", index=False)

    # ---------------- Figure ----------------
    plot = bands[bands["band"] != "all >= 0.80"]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    x = range(len(plot))
    errors = [(plot["precision"] - plot["ci_95_low"]).clip(lower=0),
              (plot["ci_95_high"] - plot["precision"]).clip(lower=0)]
    ax.bar(x, plot["precision"] * 100, color="#2a78d6", width=0.6)
    ax.errorbar(x, plot["precision"] * 100, yerr=[e * 100 for e in errors], fmt="none",
                ecolor="#52514e", capsize=4, linewidth=1)
    for i, row in enumerate(plot.itertuples()):
        ax.text(i, row.ci_95_high * 100 + 2, f"{row.true_modified_copies}/{row.labelled_pairs}",
                ha="center", va="bottom", fontsize=10, color="#0b0b0b")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"J {b}" for b in plot["band"]])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Pairs judged true modified copies (%)", color="#52514e")
    ax.set_xlabel("Exact Jaccard similarity band (cross-repository pairs)", color="#52514e")
    ax.set_title("RQ2: near-duplicate precision rises sharply above J = 0.85", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figures / "final_rq2_precision_by_band.png")
    plt.close(fig)

    report_figures(figures, q1, adoption, bands, high, summary, metrics, q3)

    print(f"Wrote {len(rows)} headline results to {out / 'headline_results.csv'}")
    print(bands.to_string(index=False))
    print(high.to_string(index=False))
    print(pd.DataFrame(agreement).to_string(index=False))
    return rows


if __name__ == "__main__":
    main()
