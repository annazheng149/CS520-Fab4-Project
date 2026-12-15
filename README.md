# CS520-Fab4-Project

Final project repository for **CS 520 (MSR Mining Challenge 2027 — GitSkills)**.  
We study **AI agent skill (`SKILL.md`) structure, reuse, duplication, and maintenance** using the [GitSkills sample dataset](https://github.com/giuseppedestefanis/gitskills-sample) (`29,786` file occurrences, `13,000` distinct `file_sha` skills, `12,999` usable skills, `12,611` Strict cohort skills, and `3,010` skills with fetched Git commit history; unified snapshot cutoff `2026-07-23`).

---

## Research Questions & Summary of Findings

| RQ | Question | Key Verified Findings (Sample DB, `seed=42`, cutoff `2026-07-23`) | Report & Figure |
| :--- | :--- | :--- | :--- |
| **RQ1 (Baseline & Extended)** | Is instruction length (and structural quality) associated with reuse across repositories? | Instruction length has a statistically detectable but **negligible** association with reuse: Spearman $\rho = +0.0654$ $[+0.0487, +0.0824]$ (`owner_count`), rank-biserial $r_{rb} = +0.0945$ $[+0.0695, +0.1192]$, length-doubling NB GLM $\text{IRR} = 1.057$ (All) / $1.077$ (Strict) after unbiased representative-repo controls (`primary_repo_stars`, `primary_repo_age_days`). **Valid YAML front matter** is the dominant structural signal ($\text{IRR} = 2.064$ All / $2.213$ Strict). Manual 2-rater quality audit: 47/50 (94.0%) parser accurate ($\kappa = 1.000$). | [`results/q1_findings.md`](results/q1_findings.md), [`results/q1_extended_findings.md`](results/q1_extended_findings.md), [`figures/q1_extended_effects.png`](figures/q1_extended_effects.png) |
| **RQ2** | Are developers creating new skills, or copying and slightly modifying existing ones? | **56.36%** (`16,786 / 29,786`) of file occurrences are redundant exact copies beyond one per `file_sha`, and **21.96%** (`2,854 / 12,999`) of usable distinct skills appear in 2+ repositories (`2,391` in 2+ owners). Exact 3-word-shingle Jaccard $\ge 0.80$ detects **664 verified pairs** (**478** cross-repo, involving **4.29%** of assessed skills; lower bound due to hash-level sampling). Manual 2-rater review (48/50 binary pairs, $\kappa = 1.000$) found **16/48 (33.3%)** true modified copies vs. **32/48 (66.7%)** shared templates. | [`results/q2_findings.md`](results/q2_findings.md), [`docs/RQ2.md`](docs/RQ2.md), [`figures/q2_duplication_breakdown.png`](figures/q2_duplication_breakdown.png) |
| **RQ3** | Do popular skills continue to improve over time, or do developers stop maintaining them? | **67.4%** of skills have only 1 commit (median age **86 days**), and **86.3%** of skills aged $\ge 90$d ($N = 1,428$) are inactive. Representative-repo stars ($\ge 2\star$) show negligible maintenance differences (KM log-rank $p = 0.197$). Adopted skills (`owner_count >= 2`) show higher observed 90-day inactivity (**97.3% vs. 82.4%**, $\chi^2 = 50.57, p = 1.15 \times 10^{-12}$; KM log-rank $\chi^2 = 82.17, p = 1.25 \times 10^{-19}$), consistent across All ($N=3,010$) and Strict non-bot ($N=2,872$) cohorts and age-controlled partial Spearman. **Caveat:** commit history covers only the representative copy (`dedup_primary = 1`), which may be a vendored copy rather than the upstream repo. | [`results/q3_findings.md`](results/q3_findings.md), [`figures/q3_survival_and_commits.png`](figures/q3_survival_and_commits.png) |

See [`docs/EVALUATION.md`](docs/EVALUATION.md) for the shared statistical standards (bootstrap 95% CIs, Benjamini-Hochberg FDR $q$-values, Romano/Cohen effect-size thresholds, and All vs. Strict cohort definitions).

---

## Repository Structure

```text
CS520-Fab4-Project/
├── docs/
│   ├── EVALUATION.md                # Shared metrics, statistical tests, and sanity checks
│   └── RQ2.md                       # Detailed RQ2 methodology and verification notes
├── scripts/
│   ├── inspect_data.py              # Database schema & basic count verification
│   ├── q1_structure_reuse.py        # RQ1 baseline extraction (body_chars vs. repo_count)
│   ├── q1_statistical_analysis.py   # RQ1 baseline Spearman & Mann-Whitney U
│   ├── q1_visualizations.py         # RQ1 baseline boxplot & scatterplot
│   ├── q1_extended_analysis.py      # RQ1 extended (All/Strict, NB GLM, bootstrap, BH-FDR, --review-only)
│   ├── q2_duplication_clustering.py # RQ2 MinHash/LSH + exact Jaccard verification & --review-only
│   ├── q3_maintenance_analysis.py   # RQ3 90d/180d/365d inactivity, partial Spearman, KM survival
│   ├── eval_sanity_checks.py        # Cross-RQ data quality & evaluation sanity checks
│   └── results_synthesis.py         # Final results tables, headline statistics, and RQ2 precision figure
├── tests/
│   ├── test_q1_extended.py          # 7 tests for RQ1 extended
│   ├── test_q2.py                   # 10 tests for RQ2
│   ├── test_q3.py                   # 7 tests for RQ3
│   └── test_results_synthesis.py    # 6 tests for final results synthesis
├── results/                         # Computed CSVs, validation samples, and Markdown reports
│   ├── eval/                        # Cross-RQ evaluation and sanity check outputs
│   └── final/                       # Final results tables and headline statistics
├── figures/                         # Publication figures (.png and .svg)
├── requirements.txt                 # Python dependencies
└── data/                            # Local-only (gitignored): place agent_skills_sample.db here
```

---

## Setup & Dataset

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/annazheng149/CS520-Fab4-Project.git
cd CS520-Fab4-Project
pip install -r requirements.txt
```

### 2. Download the Dataset (Local Only)
The database is ignored by Git and must be downloaded separately by each member:
1. Visit the [GitSkills sample repository](https://github.com/giuseppedestefanis/gitskills-sample).
2. Download `agent_skills_sample.zip` and extract `agent_skills_sample.db`.
3. Place it at:
   ```text
   data/agent_skills_sample.db
   ```
4. Verify your setup:
   ```bash
   python scripts/inspect_data.py
   ```

---

## Reproducing All Analyses & Tests

All scripts are deterministic (`seed=42`) and can be run from the repository root (on Windows, replace `python` with `py` if needed):

### Run the Full Regression Test Suite (No Database Required)
```bash
python -m unittest discover -s tests -v
```
Runs all **30 unit tests** across `test_q1_extended.py`, `test_q2.py`, `test_q3.py`, and `test_results_synthesis.py` using lightweight temporary fixtures.

### Run Each Analysis Pipeline
```bash
# RQ1 Baseline
python scripts/q1_structure_reuse.py
python scripts/q1_statistical_analysis.py
python scripts/q1_visualizations.py

# RQ1 Extended (All & Strict cohorts, unbiased NB GLM, bootstrap CIs, BH-FDR)
python scripts/q1_extended_analysis.py
python scripts/q1_extended_analysis.py --review-only

# RQ2 Exact Reuse & Verified Near-Duplicate Clustering
python scripts/q2_duplication_clustering.py
python scripts/q2_duplication_clustering.py --review-only

# RQ3 Maintenance, Partial Spearman & Kaplan-Meier Survival
python scripts/q3_maintenance_analysis.py

# Cross-RQ Evaluation Sanity Checks
python scripts/eval_sanity_checks.py

# Final Results Synthesis
python scripts/results_synthesis.py
```

The final results synthesis script combines the analysis outputs to regenerate the final results tables, headline statistics, and RQ2 precision figure used in the final report.

### Manual Validation

The completed manual validation labels are included in the repository:

- `results/validation_sample_q1_quality.csv`
- `results/validation_sample_q2_duplicates.csv`

These files contain the recorded human reviewer labels used to calculate parser accuracy, near-duplicate precision, reviewer agreement, and Cohen's kappa.

Existing reviewer labels are preserved when the analysis pipelines are rerun. The `--review-only` commands allow validation statistics to be recalculated without repeating the manual review.

---

## Final Report Outputs

The generated results and figures used to support the final report are located in the following files:

| Report Component | Source |
| :--- | :--- |
| Final headline statistics and table values | [`results/final/headline_results.csv`](results/final/headline_results.csv) |
| RQ1 statistical results | [`results/q1_extended_statistics.csv`](results/q1_extended_statistics.csv) |
| RQ1 extracted features | [`results/q1_extended_features.csv`](results/q1_extended_features.csv) |
| RQ1 adoption and structural effects | [`figures/q1_extended_effects.png`](figures/q1_extended_effects.png) |
| RQ1 baseline scatterplot | [`figures/q1_scatterplot.png`](figures/q1_scatterplot.png) |
| RQ1 baseline boxplot | [`figures/q1_boxplot.png`](figures/q1_boxplot.png) |
| RQ2 exact duplication results | [`results/q2_exact_baseline.csv`](results/q2_exact_baseline.csv) |
| RQ2 threshold sensitivity | [`results/q2_threshold_sensitivity.csv`](results/q2_threshold_sensitivity.csv) |
| RQ2 precision by similarity band | [`results/final/rq2_precision_by_band.csv`](results/final/rq2_precision_by_band.csv) |
| RQ2 duplication figure | [`figures/q2_duplication_breakdown.png`](figures/q2_duplication_breakdown.png) |
| RQ2 final precision figure | [`figures/final_rq2_precision_by_band.png`](figures/final_rq2_precision_by_band.png) |
| RQ3 statistical results | [`results/q3_statistics.csv`](results/q3_statistics.csv) |
| RQ3 maintenance metrics | [`results/q3_maintenance_metrics.csv`](results/q3_maintenance_metrics.csv) |
| RQ3 survival and maintenance figure | [`figures/q3_survival_and_commits.png`](figures/q3_survival_and_commits.png) |
| Manual validation agreement | [`results/final/manual_agreement.csv`](results/final/manual_agreement.csv) |

All committed results can be inspected without downloading the original database. To regenerate the final synthesis outputs from the committed analysis results, run:

```bash
python scripts/results_synthesis.py
```

---

## Sharing Changes (Team Workflow)

Before starting new work, pull the latest `main` and create a feature branch:
```bash
git checkout main
git pull
git checkout -b feat/your-topic
```
Stage only the files you changed, run `python -m unittest discover -s tests -v`, commit, push, and open a Pull Request. Do **not** commit `data/`, `.db` files, or dataset ZIPs.
