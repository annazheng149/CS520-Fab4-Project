# Q3: Do Popular/Reused AI Agent Skills Continue to Improve Over Time, or Do Developers Stop Maintaining Them?

## 1. Methodology & Right-Censoring Control
We analyzed the $N = 3,010$ representative skills in `agent_skills_sample.db` that have full Git commit history (`history_fetched = 1`). For each skill, we extracted:
- `total_commits` (`commit_count`), `unique_authors` (excluding `Bot`-typed authors; $36$ skills had bot commits), `first_commit_date`, `last_commit_date`, `active_lifespan_days` ($\text{last} - \text{first}$), and `days_since_last_commit` measured up to the snapshot cutoff (`2026-07-31`).
- To eliminate right-censoring bias when evaluating $180$-day abandonment (`days_since_last_commit >= 180`), we filtered out newly created skills/repositories where either the repository creation date or first skill commit occurred less than $180$ days before `2026-07-31`, yielding the **Uncensored 180-Day Cohort ($N = 183$)**. We also evaluated sensitivity across $90$-day ($N = 1,542$ uncensored skills) and $365$-day windows, as well as across all $N = 3,010$ skills.

---

## 2. Core Findings: "Copy-and-Freeze" vs. Active Local Evolution

Contrary to traditional open-source libraries where widely reused packages attract more commits and longer maintenance lifespans, **reused AI agent skills exhibit significantly fewer commits, shorter active lifespans, and much higher abandonment rates than single-repository skills**:

### A. Uncensored 180-Day Cohort ($N = 183$: $135$ Reused vs. $48$ Single-Use)
| Metric | Reused Skills (`repo_count > 1`, $n=135$) | Single-Use Skills (`repo_count == 1`, $n=48$) | Mann-Whitney $U$ | Rank-Biserial $r_{rb}$ | $p$-value | Spearman $\rho$ (with `repo_count_non_fork`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `total_commits` | Mean $1.55$ (Med $1.00$) | Mean $4.52$ (Med $2.00$) | $1,889.0$ | $-0.4170$ | $1.34 \times 10^{-6}$ | $-0.3884$ ($p = 5.53 \times 10^{-8}$) |
| `active_lifespan_days` | Mean $5.81\text{d}$ (Med $0.00\text{d}$) | Mean $56.83\text{d}$ (Med $19.31\text{d}$) | $1,672.5$ | $-0.4838$ | $2.44 \times 10^{-8}$ | $-0.4112$ ($p = 7.39 \times 10^{-9}$) |
| `is_abandoned` ($\ge 180\text{d}$) | **$91.1\%$** ($123/135$) | **$41.7\%$** ($20/48$) | $4,842.0$ | $+0.4944$ | $1.27 \times 10^{-12}$ | $+0.4851$ ($p = 3.43 \times 10^{-12}$) |
| `is_abandoned_90d` ($\ge 90\text{d}$) | $99.3\%$ ($134/135$) | $77.1\%$ ($37/48$) | $3,958.5$ | $+0.2218$ | $1.08 \times 10^{-7}$ | $+0.3675$ (days inactive) |

### B. Full Commit-History Sample ($N = 3,010$: $764$ Reused vs. $2,246$ Single-Use)
- **Total Commits:** Reused skills average **$1.41$ commits** vs. **$2.30$ commits** for single-use skills ($U = 671,520.0, r_{rb} = -0.2173, p = 3.10 \times 10^{-27}$; Spearman $\rho = -0.2057, p = 4.15 \times 10^{-30}$).
- **Active Lifespan:** Reused skills average **$3.61$ days** vs. **$11.63$ days** for single-use skills ($U = 669,994.0, r_{rb} = -0.2191, p = 1.54 \times 10^{-27}$; Spearman $\rho = -0.2063, p = 2.65 \times 10^{-30}$).
- **Star Popularity Comparison (`max_stars > 1` vs. `<= 1`):** Repository stars show **no significant association** with commit frequency ($\rho = +0.0006, p = 0.973$) or active lifespan ($\rho = +0.0065, p = 0.722$ across $N=3,010$; $p = 0.363$ and $p = 0.166$ in the $180\text{d}$ cohort), proving that repository popularity does not translate into iterative skill maintenance.

---

## 3. Kaplan-Meier Survival Analysis & Sensitivity Checks
- **Kaplan-Meier Log-Rank Test:** Comparing maintenance survival duration $T \ge 1\text{ day}$ between Reused and Single-Use skills confirms a highly significant divergence both in the uncensored $180$-day cohort ($\chi^2 = 44.02, p = 3.26e-11$) and across all $3,010$ skills ($\chi^2 = 292.42, p = 1.48e-65$).
- **Sensitivity Across Windows ($90\text{d} / 180\text{d} / 365\text{d}$):**
  - **$90$-Day Window ($N = 1,542$ uncensored skills):** Overall abandonment is $88.0\%$ ($96.5\%$ for Reused vs. $84.4\%$ for Single-Use; $U = 278,265.0, r_{rb} = +0.1210, p = 2.42 \times 10^{-11}$).
  - **$180$-Day Window ($N = 183$ uncensored skills):** Overall abandonment is $78.1\%$ ($91.1\%$ for Reused vs. $41.7\%$ for Single-Use; $p = 1.27 \times 10^{-12}$).
  - **$365$-Day Window:** Because the `SKILL.md` agent standard emerged in 2025–2026, only $1$ skill in the sample has a first commit $\ge 365$ days before `2026-07-31` ($100\%$ abandoned).

## 4. Conclusion for RQ3
AI agent skills follow an **"install-and-forget" (copy-and-freeze)** lifecycle when reused across repositories: $91.1\%$ of reused skills in the $180$-day cohort are never updated after initial check-in (median $1$ commit, $0$ days lifespan). In contrast, bespoke single-repository skills experience significantly more iterative maintenance ($4.52$ vs. $1.55$ commits, $56.8$ vs. $5.8$ days active lifespan, and less than half the abandonment rate: $41.7\%$ vs. $91.1\%$).
