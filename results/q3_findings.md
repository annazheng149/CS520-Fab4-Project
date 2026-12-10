# Q3: Do Popular AI Agent Skills Continue to Improve Over Time, or Do Developers Stop Maintaining Them?

## 1. Methodology & Alignment with `docs/EVALUATION.md`
We analyzed all $N = 3,010$ representative skills in `agent_skills_sample.db` with fetched Git commit history (`history_fetched = 1`) using the unified snapshot cutoff **`2026-07-23`** (latest commit timestamp `2026-07-23T09:41:24Z`), matching `docs/EVALUATION.md`:
- **Ecosystem Maturity & Single-Commit Dominance:** 67.4% of skills have only a single commit, and median skill age is **86 days**.
- **Primary Abandonment Window (90 Days):** Because the ecosystem is young, **90-day inactivity** (`days_since_last_commit >= 90` among skills aged $\ge 90$ days; **$N = 1,428$** eligible in All, **$N = 1,353$** in Strict non-bot) is elevated as the primary window, alongside **180-day** ($N = 149$ eligible) and **365-day** ($N = 1$ eligible) sensitivity checks.
- **Maintenance Metrics:** `total_commits`, `active_lifespan_days`, `unique_authors` (excluding `Bot`-typed accounts; 36 skills have any bot commit, 33 have a bot last commit), and age-normalized **`update_rate_per_30d`** $= (\text{total\_commits} - 1) / \max(1, \text{skill\_age\_days} / 30.0)$.
- **Cohorts & Popularity Dimensions:** All analyses are reported on both **All history skills ($N = 3,010$)** and **Strict non-bot skills ($N = 2,872$)**, explicitly comparing **popularity by adoption** (`owner_count >= 2` primary; `repo_count_non_fork > 1` secondary) vs. **popularity by attention** (representative-repo stars `primary_repo_stars >= 2`, top third vs. rest).
- **Uncertainty & Multiple-Testing Control:** All raw Spearman, age-controlled partial Spearman (controlling for `days_since_first_commit`), and Mann-Whitney rank-biserial estimates include **1,000-resample bootstrap 95% CIs** (`seed=42`), Romano (2006) / Cohen (1988) magnitude labels, and **Benjamini-Hochberg FDR-adjusted $q$-values** across all 323 primary tests (253/323 pass at $q < 0.05$).

---

## 2. Adoption vs. Representative-Repo Stars (All History Skills, $N = 3,010$)

| Popularity Dimension | Metric | Raw Spearman $\rho$ [95% CI] | Age-Controlled Partial $\rho$ [95% CI] | Rank-Biserial $r_{rb}$ [95% CI] | Label | BH $q$-value (MW) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Adoption (`owner_count >= 2`) | `total_commits` | $-0.195$ [$-0.221, -0.166$] | $-0.211$ [$-0.236, -0.181$] | $-0.219$ [$-0.251, -0.184$] | small | $4.32 \times 10^{-24}$ |
| Adoption (`owner_count >= 2`) | `active_lifespan_days` | $-0.197$ [$-0.223, -0.168$] | $-0.218$ [$-0.244, -0.188$] | $-0.222$ [$-0.254, -0.187$] | small | $1.26 \times 10^{-24}$ |
| Adoption (`owner_count >= 2`) | `update_rate_per_30d` | $-0.210$ [$-0.234, -0.183$] | $-0.210$ [$-0.234, -0.183$] | $-0.238$ [$-0.267, -0.205$] | small | $4.30 \times 10^{-28}$ |
| Reuse (`repo_count_non_fork > 1`) | `total_commits` | $-0.206$ [$-0.232, -0.177$] | $-0.221$ [$-0.247, -0.193$] | $-0.217$ [$-0.248, -0.185$] | small | $1.96 \times 10^{-26}$ |
| Reuse (`repo_count_non_fork > 1`) | `active_lifespan_days` | $-0.206$ [$-0.233, -0.177$] | $-0.228$ [$-0.254, -0.200$] | $-0.219$ [$-0.250, -0.187$] | small | $1.02 \times 10^{-26}$ |
| Reuse (`repo_count_non_fork > 1`) | `update_rate_per_30d` | $-0.221$ [$-0.246, -0.195$] | $-0.221$ [$-0.246, -0.195$] | $-0.236$ [$-0.265, -0.206$] | small | $8.93 \times 10^{-31}$ |
| Rep-Repo Stars (`>= 2`) | `total_commits` | $+0.140$ [$+0.101, +0.177$] | $+0.134$ [$+0.097, +0.171$] | $+0.096$ [$+0.059, +0.131$] | negligible | $1.92 \times 10^{-7}$ |
| Rep-Repo Stars (`>= 2`) | `active_lifespan_days` | $+0.146$ [$+0.110, +0.182$] | $+0.138$ [$+0.101, +0.174$] | $+0.103$ [$+0.067, +0.138$] | negligible | $2.24 \times 10^{-8}$ |
| Rep-Repo Stars (`>= 2`) | `update_rate_per_30d` | $+0.127$ [$+0.089, +0.165$] | $+0.131$ [$+0.093, +0.167$] | $+0.084$ [$+0.047, +0.120$] | negligible | $5.06 \times 10^{-6}$ |

**Key Findings:**
- **Age Does Not Confound the Result:** Age-controlled partial Spearman correlations are nearly identical to raw Spearman correlations across both adoption and representative-repo stars.
- **Popularity by Representative-Repo Stars Shows Negligible Association:** Top-third starred repos ($\ge 2$ stars) have only negligible rank-biserial differences in commits, active lifespan, and 30-day update rate ($|r_{rb}| < 0.147$).
- **Popularity by Adoption Shows a Consistent Negative (Small) Association:** Skills held by $2+$ owners (or $2+$ non-fork repos) exhibit lower commit counts, shorter active lifespans, and lower update rates than single-owner skills.

---

## 3. 90-Day Inactivity (Primary) & Sensitivity Windows (180d / 365d)

| Cohort & Window | Popularity Split | Popular / Adopted Inactive % | Others Inactive % | $\chi^2$ | $p$-value | BH $q$-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| All 90d ($N=1,428$) | Adoption (`owner_count >= 2`) | **97.3%** ($n=374$) | **82.4%** ($n=1,054$) | 50.57 | $1.15 \times 10^{-12}$ | $2.77 \times 10^{-12}$ |
| Strict Non-Bot 90d ($N=1,353$) | Adoption (`owner_count >= 2`) | **97.5%** ($n=362$) | **82.1%** ($n=991$) | 51.57 | $6.92 \times 10^{-13}$ | $1.72 \times 10^{-12}$ |
| All 90d ($N=1,428$) | Reuse (`repo_count_non_fork > 1`) | **96.8%** ($n=436$) | **81.8%** ($n=992$) | 56.80 | $4.83 \times 10^{-14}$ | $1.36 \times 10^{-13}$ |
| All 90d ($N=1,428$) | Rep Stars (`>= 2`) | **82.4%** ($n=607$) | **89.3%** ($n=821$) | 13.55 | $2.32 \times 10^{-4}$ | $3.32 \times 10^{-4}$ |
| Strict Non-Bot 90d ($N=1,353$) | Rep Stars (`>= 2`) | **82.2%** ($n=562$) | **89.1%** ($n=791$) | 12.70 | $3.66 \times 10^{-4}$ | $5.14 \times 10^{-4}$ |
| All 180d Sensitivity ($N=149$) | Adoption (`owner_count >= 2`) | **90.1%** ($n=111$) | **42.1%** ($n=38$) | 35.07 | $3.18 \times 10^{-9}$ | $6.75 \times 10^{-9}$ |

- **Overall 90-Day Inactivity:** 86.3% of 1,428 eligible skills (Strict non-bot: 86.3% of 1,353).
- **180-Day Sensitivity:** 77.9% of 149 eligible skills.
- **365-Day Sensitivity:** Only 1 skill(s) in the sample have age $\ge 365$ days before `2026-07-23` (100.0% inactive), confirming why 90 days is the most informative primary window.

---

## 4. Kaplan-Meier Survival Analysis (90-Day Event, $T \ge 1$ Day)
- **By Adoption (`owner_count >= 2` vs. 1 owner):**
  - **All history ($N = 3,010$):** 30-day survival $S(30\text{d}) = 45.0\%$ (2+ owners) vs. $64.4\%$ (1 owner); log-rank $\chi^2 = 82.17$, $p = $ $1.25 \times 10^{-19}$.
  - **Strict non-bot ($N = 2,872$):** 30-day survival $S(30\text{d}) = 44.4\%$ vs. $65.0\%$; log-rank $\chi^2 = 90.52$, $p = $ $1.83 \times 10^{-21}$.
  - **By Reuse (`repo_count_non_fork > 1`):** All history log-rank $\chi^2 = 92.46$, $p = $ $6.85 \times 10^{-22}$.
  - **180-Day Sensitivity (Uncensored 180d, $N = 149$):** Log-rank $\chi^2 = 34.20$, $p = $ $4.96 \times 10^{-9}$.
- **By Representative-Repo Stars (`primary_repo_stars >= 2` vs. rest):**
  - **All history ($N = 3,010$):** 30-day survival $S(30\text{d}) = 59.4\%$ vs. $60.6\%$; log-rank $\chi^2 = 1.66$, $p = $ $0.1971$ (no meaningful survival advantage).
  - **Strict non-bot ($N = 2,872$):** 30-day survival $S(30\text{d}) = 60.1\%$ vs. $60.7\%$; log-rank $\chi^2 = 0.85$, $p = $ $0.3575$.

---

## 5. Exploratory Sensitivity Check: High-Star Threshold (`primary_repo_stars >= 100`)
> **Exploratory Status:** This threshold (`primary_repo_stars >= 100` vs. `< 100`) is **exploratory and was chosen after seeing the primary results** (where the pre-specified top-third cutoff fell at only `2` stars). All 44 tests below are adjusted with Benjamini-Hochberg FDR as a **separate exploratory family** (24/44 pass at $q < 0.05$) so primary estimates, raw $p$-values, and primary $q$-values remain completely unchanged.

### A. Maintenance Metrics (Mann-Whitney U, Bootstrap 95% CIs)
| Cohort | Group Sizes ($\ge 100\star$ vs. $< 100\star$) | Metric | Mean ($\ge 100\star$ vs. $< 100\star$) | Rank-Biserial $r_{rb}$ [95% CI] | Label | Raw $p$-value | Exploratory BH $q$-value |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| All history ($N=3,010$) | $n=173$ vs. $n=2,837$ | `total_commits` | 3.83 vs. 1.96 | $+0.308$ [$+0.223, +0.393$] | small | $2.48 \times 10^{-16}$ | $5.45 \times 10^{-15}$ |
| All history ($N=3,010$) | $n=173$ vs. $n=2,837$ | `active_lifespan_days` | 23.77 vs. 8.73 | $+0.301$ [$+0.217, +0.386$] | small | $1.49 \times 10^{-15}$ | $1.64 \times 10^{-14}$ |
| All history ($N=3,010$) | $n=173$ vs. $n=2,837$ | `update_rate_per_30d` | 1.22 vs. 0.42 | $+0.290$ [$+0.211, +0.376$] | small | $1.49 \times 10^{-14}$ | $1.10 \times 10^{-13}$ |
| All history ($N=3,010$) | $n=173$ vs. $n=2,837$ | `unique_authors` | 1.05 vs. 1.03 | $+0.013$ [$-0.023, +0.057$] | negligible | $0.4341$ | $0.5618$ |
| Strict non-bot ($N=2,872$) | $n=157$ vs. $n=2,715$ | `total_commits` | 4.04 vs. 1.95 | $+0.326$ [$+0.237, +0.414$] | small | $1.04 \times 10^{-16}$ | $4.59 \times 10^{-15}$ |
| Strict non-bot ($N=2,872$) | $n=157$ vs. $n=2,715$ | `active_lifespan_days` | 25.56 vs. 8.58 | $+0.320$ [$+0.232, +0.405$] | small | $4.36 \times 10^{-16}$ | $6.40 \times 10^{-15}$ |
| Strict non-bot ($N=2,872$) | $n=157$ vs. $n=2,715$ | `update_rate_per_30d` | 1.32 vs. 0.42 | $+0.308$ [$+0.219, +0.395$] | small | $5.82 \times 10^{-15}$ | $5.12 \times 10^{-14}$ |
| Strict non-bot ($N=2,872$) | $n=157$ vs. $n=2,715$ | `unique_authors` | 1.06 vs. 1.04 | $+0.016$ [$-0.016, +0.053$] | negligible | $0.3170$ | $0.4649$ |

### B. 90-Day & 180-Day Inactivity ($\chi^2$)
| Cohort & Window | $\ge 100\star$ Inactive % ($n$) | $< 100\star$ Inactive % ($n$) | $\chi^2$ | Raw $p$-value | Exploratory BH $q$-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| All 90d ($N=1,428$) | **71.7%** ($n=99$) | **87.4%** ($n=1,329$) | 17.99 | $2.22 \times 10^{-5}$ | $6.10 \times 10^{-5}$ |
| Strict Non-Bot 90d ($N=1,353$) | **69.0%** ($n=87$) | **87.4%** ($n=1,266$) | 21.90 | $2.87 \times 10^{-6}$ | $9.02 \times 10^{-6}$ |
| All 180d ($N=149$) | **45.5%** ($n=11$) | **80.4%** ($n=138$) | 5.34 | $0.0208$ | $0.0398$ |
| Strict Non-Bot 180d ($N=144$) | **45.5%** ($n=11$) | **79.7%** ($n=133$) | 4.95 | $0.0262$ | $0.0480$ |

### C. Kaplan-Meier Survival & Log-Rank Tests ($T \ge 1$ Day)
- **All history (90d event, $n=173$ vs. $n=2,837$):** 30-day survival $S(30\text{d}) = 62.0\%$ vs. $60.0\%$; log-rank $\chi^2 = 0.07$, $p = $ $0.7845$, exploratory BH $q = $ $0.8419$.
- **Strict non-bot (90d event, $n=157$ vs. $n=2,715$):** 30-day survival $S(30\text{d}) = 65.1\%$ vs. $60.2\%$; log-rank $\chi^2 = 0.84$, $p = $ $0.3601$, exploratory BH $q = $ $0.4951$.
- **All history (180d event, $n=173$ vs. $n=2,837$):** 30-day survival $S(30\text{d}) = 97.1\%$ vs. $96.1\%$; log-rank $\chi^2 = 0.47$, $p = $ $0.4926$, exploratory BH $q = $ $0.5920$.
- **Strict non-bot (180d event, $n=157$ vs. $n=2,715$):** 30-day survival $S(30\text{d}) = 96.8\%$ vs. $96.1\%$; log-rank $\chi^2 = 0.21$, $p = $ $0.6437$, exploratory BH $q = $ $0.7144$.

---

## 6. Methodological Caveat: Representative-Copy Commit History
> **Important Caveat (Representative-Copy Sampling):** In `agent_skills_sample.db`, Git commit history (`history_fetched = 1`) is recorded **only for the single representative copy (`dedup_primary = 1`)** of each distinct `file_sha`, not across every repository holding that hash. For a widely copied skill (`owner_count >= 2` or `repo_count_non_fork > 1`), the selected representative is frequently a **vendored downstream copy** that was checked in once and never modified locally, rather than the upstream author's canonical repository. Consequently, the strong negative association between adoption and maintenance ("copy-and-freeze" / 97.3% vs. 82.4% 90-day inactivity) reflects both genuine vendoring behavior in downstream repositories **and** this measurement boundary on where commit history was sampled.

---

## 7. Conclusion for RQ3
1. **Most Skills Are Static After Creation:** 67.4% of skills have only 1 commit and 86.3% of skills aged $\ge 90$ days have had no updates in the 90 days prior to `2026-07-23`.
2. **Star-Based Popularity Depends on the Threshold:** At the pre-specified top-third cutoff (`primary_repo_stars >= 2`), representative-repo stars exhibit negligible effect sizes on commits, lifespan, and update rate and no statistically significant difference in Kaplan-Meier survival. By contrast, the post-hoc exploratory high-star threshold (`primary_repo_stars >= 100`, $n = 173$ All / $n = 157$ Strict non-bot) isolates a small high-visibility subset with higher commit/update activity ($r_{rb} = +0.290$, small) and lower 90-day inactivity (71.7% vs. 87.4%, exploratory $q = $ $6.10 \times 10^{-5}$), though with still no statistically significant difference in Kaplan-Meier survival (log-rank $\chi^2 = 0.07$, exploratory $q = $ $0.8419$). Because this threshold was chosen after seeing the primary results, it is hypothesis-generating rather than confirmatory.
3. **Widely Adopted Skills Show Higher Observed Inactivity — With the Representative-Copy Caveat:** Both All and Strict non-bot cohorts confirm significantly lower update rates and faster drop-off in Kaplan-Meier survival among adopted skills, consistent with "copy-and-freeze" vendoring, while recognizing that upstream maintenance outside the sampled representative repository is unobserved.
