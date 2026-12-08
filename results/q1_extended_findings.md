# Q1 Extended Analysis: Structural Quality, Unbiased Controls, and Skill Reuse

## 1. Overview & Alignment with `docs/EVALUATION.md`
Building upon the baseline RQ1 instruction-length analysis ($N = 12,999$ distinct usable representative skills; snapshot cutoff `2026-07-23`), this extended analysis aligns every metric, control, cohort, and uncertainty estimate with `docs/EVALUATION.md`:
1. **Primary & Secondary Reuse Outcomes:** Distinct repository owners (`owner_count`, primary community adoption signal), non-fork repositories (`repo_count_non_fork`), and all repositories (`repo_count_all`).
2. **All Usable vs. Strict Cohort:** Every test is run on both **All usable skills** ($N = 12,999$) and the **Strict cohort** ($N = 12,611$; excludes 144 stubs $< 100$ chars, 59 symlink-like bodies, and 237 non-standard filenames `!= 'SKILL.md'`).
3. **Unbiased Popularity & Age Controls:** The primary Negative Binomial GLM ($\alpha = 1.0$) controls for **representative-repo stars** (`primary_repo_stars`) and **representative-repo age** (`primary_repo_age_days` up to `2026-07-23`), avoiding the mechanical max-of-$N$ inflation of `max_stars` across copies flagged in `docs/EVALUATION.md`. A sensitivity model using `max_stars` and `earliest_repo_age_days` is reported side by side.
4. **Uncertainty & Multiple-Testing Control:** All Spearman $\rho$ and Mann-Whitney rank-biserial ($r_{rb}$) estimates include **1,000-resample bootstrap 95% CIs** (`seed=42`), Romano (2006) / Cohen (1988) magnitude labels, and **Benjamini-Hochberg FDR-adjusted $q$-values** across all 154 tests (149/154 pass at $q < 0.05$).

---

## 2. Bivariate Rank Correlations & Mann-Whitney Effect Sizes

| Feature / Control | `owner_count` $\rho$ [95% CI] | Label | $q$-value (BH) | `repo_count_non_fork` $\rho$ [95% CI] | Label | $q$-value (BH) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `body_chars` | $+0.0654$ [$+0.0487, +0.0824$] | negligible | $2.19 \times 10^{-13}$ | $+0.0410$ [$+0.0244, +0.0588$] | negligible | $4.46 \times 10^{-6}$ |
| `front_matter_valid` | $+0.1139$ [$+0.1028, +0.1263$] | small | $3.45 \times 10^{-38}$ | $+0.0337$ [$+0.0177, +0.0480$] | negligible | $1.58 \times 10^{-4}$ |
| `description_chars` | $+0.0263$ [$+0.0103, +0.0423$] | negligible | $0.0032$ | $-0.0225$ [$-0.0383, -0.0060$] | negligible | $0.0118$ |
| `sibling_count` | $-0.0495$ [$-0.0651, -0.0327$] | negligible | $3.28 \times 10^{-8}$ | $-0.0612$ [$-0.0773, -0.0454$] | negligible | $6.55 \times 10^{-12}$ |
| `primary_repo_stars` | $+0.0223$ [$+0.0036, +0.0395$] | negligible | $0.0124$ | $+0.0210$ [$+0.0024, +0.0375$] | negligible | $0.0185$ |
| `primary_repo_age_days` | $-0.0926$ [$-0.1110, -0.0761$] | negligible | $1.26 \times 10^{-25}$ | $-0.0435$ [$-0.0625, -0.0256$] | negligible | $1.21 \times 10^{-6}$ |
| `max_stars` | $+0.4920$ [$+0.4797, +0.5048$] | medium | $< 10^{-300}$ | $+0.4703$ [$+0.4565, +0.4838$] | medium | $< 10^{-300}$ |
| `earliest_repo_age_days` | $+0.3662$ [$+0.3521, +0.3791$] | medium | $< 10^{-300}$ | $+0.3982$ [$+0.3835, +0.4117$] | medium | $< 10^{-300}$ |

**Key Bivariate Takeaways:**
- **Instruction length (`body_chars`) is statistically detectable but negligible:** Spearman $\rho = +0.0654$ [$+0.0487, +0.0824$] (negligible) on All usable skills and $\rho = +0.0663$ [$+0.0496, +0.0839$] (negligible) on the Strict cohort. Mann-Whitney rank-biserial for 2+ owners vs. 1 owner is $r_{rb} = +0.0945$ [$+0.0695, +0.1192$] (negligible) on All and $r_{rb} = +0.0953$ [$+0.0704, +0.1226$] (negligible) on Strict.
- **Valid YAML front matter (`front_matter_valid`) is the strongest intrinsic signal:** $\rho = +0.1139$ (small) on All usable skills and $\rho = +0.1075$ (small) on Strict skills (present in 11,290 / 12,999 skills, or 86.9%).
- **Popularity Control Bias Exposed:** Taking `max_stars` across all copies produces $\rho = +0.4920$ with `owner_count` largely via mechanical max-of-$N$ inflation, whereas the unbiased representative-repo stars (`primary_repo_stars`) correlate at only $\rho = +0.0223$ (negligible).
- **Split-Half Stability (SHA parity):** All cohort halves yield $\rho_0 = +0.0585$ ($n=6,470$) and $\rho_1 = +0.0723$ ($n=6,529$); Strict cohort halves yield $\rho_0 = +0.0579$ ($n=6,273$) and $\rho_1 = +0.0749$ ($n=6,338$).

---

## 3. Adoption Rate by Instruction Length Quartile (Chi-Square)

| Length Quartile | All Usable ($N=12,999$) Adopted (2+ Owners) | All Median Chars | Strict ($N=12,611$) Adopted (2+ Owners) | Strict Median Chars |
| :--- | :---: | :---: | :---: | :---: |
| Q1 shortest | 16.7% ($n=3,250$) | 1107 | 16.9% ($n=3,154$) | 1162 |
| Q2 | 15.5% ($n=3,250$) | 3132 | 15.5% ($n=3,153$) | 3159 |
| Q3 | 18.6% ($n=3,249$) | 6133 | 18.8% ($n=3,151$) | 6173 |
| Q4 longest | 22.7% ($n=3,250$) | 13155 | 23.1% ($n=3,153$) | 13174 |

- **All usable cohort:** $\chi^2 = 65.34$, $p = $ $4.25 \times 10^{-14}$, Cramér's $V = 0.0709$ (negligible).
- **Strict cohort:** $\chi^2 = 67.46$, $p = $ $1.49 \times 10^{-14}$, Cramér's $V = 0.0731$ (negligible).

---

## 4. Multivariable Negative Binomial GLM ($\alpha = 1.0$) & Control Sensitivity

### A. Primary Model (Unbiased Representative-Repo Controls)

| Predictor | All Usable `owner_count` IRR [95% CI] | All $q$-value | Strict `owner_count` IRR [95% CI] | Strict $q$-value |
| :--- | :---: | :---: | :---: | :---: |
| `intercept` | $0.689$ [$0.582, 0.815$] | $2.14 \times 10^{-5}$ | $0.539$ [$0.446, 0.652$] | $3.77 \times 10^{-10}$ |
| `log2_body_chars` | $1.057$ [$1.043, 1.072$] | $8.94 \times 10^{-15}$ | $1.077$ [$1.061, 1.094$] | $8.95 \times 10^{-21}$ |
| `front_matter_valid` | $2.064$ [$1.771, 2.404$] | $4.03 \times 10^{-20}$ | $2.213$ [$1.891, 2.591$] | $1.54 \times 10^{-22}$ |
| `log1p_description_chars` | $0.931$ [$0.906, 0.958$] | $1.26 \times 10^{-6}$ | $0.922$ [$0.896, 0.949$] | $7.42 \times 10^{-8}$ |
| `log1p_sibling_count` | $1.030$ [$1.005, 1.055$] | $0.0212$ | $1.030$ [$1.005, 1.056$] | $0.0220$ |
| `log1p_primary_repo_stars` | $0.940$ [$0.928, 0.952$] | $4.22 \times 10^{-21}$ | $0.938$ [$0.926, 0.950$] | $2.84 \times 10^{-22}$ |
| `z_primary_repo_age_days` | $0.962$ [$0.940, 0.986$] | $0.0020$ | $0.962$ [$0.939, 0.985$] | $0.0020$ |

### B. Control Sensitivity Comparison (`primary_repo_stars` vs. `max_stars`, All Usable `owner_count`)
| Term | Primary Model (`primary_repo_stars`, `primary_repo_age_days`) IRR [95% CI] | Sensitivity Model (`max_stars`, `earliest_repo_age_days`) IRR [95% CI] |
| :--- | :---: | :---: |
| `log2_body_chars` (per length doubling) | $1.057$ [$1.043, 1.072$] | $1.032$ [$1.017, 1.046$] |
| `front_matter_valid` | $2.064$ [$1.771, 2.404$] | $1.525$ [$1.305, 1.781$] |
| Star control (`log1p`) | $0.940$ [$0.928, 0.952$] | $1.215$ [$1.203, 1.227$] |

---

## 5. Manual Validation Status (`--review-only`)
- **Status:** `complete` (50/50 paired binary labels in `results/validation_sample_q1_quality.csv`).
- **Agreement & Parser Accuracy:** Raw agreement = **1.000** (100.0%), Cohen's $\kappa$ = **1.000**, with **47/50 (94.0%)** `yes` (parser accurate) and **3/50 (6.0%)** `no` (edge-case parser discrepancies) from both Rater 1 and Rater 2.
- Run `python scripts/q1_extended_analysis.py --review-only` to verify raw agreement and Cohen's $\kappa$ without re-running the database pipeline. Existing human labels are preserved on full reruns.

---

## 6. Conclusion for RQ1
1. **Length Has a Statistically Detectable but Negligible Effect:** Across both All ($N=12,999$) and Strict ($N=12,611$) cohorts, bivariate Spearman and rank-biserial 95% CIs remain strictly in the negligible band, and doubling instruction length corresponds to a modest IRR of $1.057$ (All) / $1.077$ (Strict) in the unbiased NB GLM.
2. **Valid YAML Front Matter Is the Dominant Structural Predictor:** After removing `max_stars` bias, valid YAML front matter increases expected owner adoption with $\text{IRR} = 2.064$ (All) and $2.213$ (Strict) — far exceeding the effect of raw text length.
