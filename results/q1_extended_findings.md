# Q1 Extended Analysis: Structural Quality, Repository Exposure Controls, and Skill Reuse

## 1. Overview & Motivation
Building upon the baseline RQ1 instruction-length analysis ($N = 12,999$ distinct representative skills), we extended the investigation along three dimensions:
1. **Refined Reuse Proxies:** Total repositories (`repo_count_all`), non-fork repositories (`repo_count_non_fork`), and distinct repository owners (`owner_count`) to separate cross-organization reuse from single-owner multi-repo duplication.
2. **Rich Structural & Documentation Features:** Instruction body length (`body_chars`), valid YAML front matter (`front_matter_valid`, present in 11,290 / 12,999 skills, or 86.9%), front-matter description length (`description_chars`, median = 183 chars), and bundled resource files in `artifact_siblings` (`sibling_count`, present in 4,460 skills, or 34.3%).
3. **Repository Exposure Controls:** Maximum stars (`max_stars`), median stars (`median_stars`), and earliest hosting repository age (`earliest_repo_age_days` up to `2026-07-31`).

---

## 2. Bivariate Spearman Rank Correlations

| Feature / Control | `repo_count_non_fork` ($\rho$) | `repo_count_non_fork` ($p$-value) | `owner_count` ($\rho$) | `owner_count` ($p$-value) |
| :--- | :---: | :---: | :---: | :---: |
| `body_chars` | $+0.0410$ | $2.87 \times 10^-6$ | $+0.0654$ | $8.74 \times 10^-14$ |
| `front_matter_valid` | $+0.0337$ | $1.22 \times 10^-4$ | $+0.1139$ | $8.29 \times 10^-39$ |
| `description_chars` | $-0.0225$ | $1.04 \times 10^-2$ | $+0.0263$ | $2.69 \times 10^-3$ |
| `sibling_count` | $-0.0612$ | $2.89 \times 10^-12$ | $-0.0495$ | $1.68 \times 10^-8$ |
| `max_stars` (control) | $+0.4703$ | $< 10^-300$ | $+0.4920$ | $< 10^-300$ |
| `median_stars` (control) | $+0.2027$ | $1.20 \times 10^-120$ | $+0.2161$ | $3.58 \times 10^-137$ |
| `earliest_repo_age_days` (control) | $+0.3982$ | $< 10^-300$ | $+0.3662$ | $< 10^-300$ |

**Key Bivariate Insight:**
- While intrinsic text features have weak bivariate rank correlations with reuse ($|\rho| \le 0.114$), **valid YAML front matter shows a 3.4x stronger correlation with distinct owner reuse** ($\rho = +0.1139, p = 8.29 \times 10^-39$) than with raw repository count ($\rho = +0.0337$).
- Bundled sibling files (`sibling_count`) are slightly negatively correlated with reuse ($\rho = -0.0612, p = 2.89 \times 10^-12$), indicating that self-contained single-file `SKILL.md` artifacts are easier to copy across repositories than multi-file skill bundles.
- Repository popularity (`max_stars`, $\rho = +0.4703$) and repository age (`earliest_repo_age_days`, $\rho = +0.3982$) are an order of magnitude stronger predictors of reuse than intrinsic text length.

---

## 3. Multivariable Negative Binomial GLM ($\alpha = 1.0$)

Controlling simultaneously for all structural features and repository exposure controls:

| Predictor | Outcome: `repo_count_non_fork` $\beta$ (SE) | IRR [95% CI] | $p$-value | Outcome: `owner_count` $\beta$ (SE) | IRR [95% CI] | $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `intercept` | $-0.3853$ ($0.0871$) | $0.680$ [$0.573, 0.807$] | $9.76 \times 10^-6$ | $-0.5091$ ($0.0883$) | $0.601$ [$0.506, 0.715$] | $8.23 \times 10^-9$ |
| `log1p(body_chars)` | $+0.0442$ ($0.0103$) | $1.045$ [$1.024, 1.067$] | $1.88 \times 10^-5$ | $+0.0455$ ($0.0105$) | $1.047$ [$1.025, 1.068$] | $1.37 \times 10^-5$ |
| `front_matter_valid` | $+0.3650$ ($0.0780$) | $1.441$ [$1.236, 1.679$] | $2.90 \times 10^-6$ | $+0.4223$ ($0.0792$) | $1.525$ [$1.306, 1.782$] | $9.74 \times 10^-8$ |
| `log1p(description_chars)` | $-0.0566$ ($0.0145$) | $0.945$ [$0.919, 0.972$] | $9.16 \times 10^-5$ | $-0.0531$ ($0.0147$) | $0.948$ [$0.921, 0.976$] | $2.95 \times 10^-4$ |
| `log1p(sibling_count)` | $+0.0088$ ($0.0130$) | $1.009$ [$0.983, 1.035$] | $0.5003$ | $+0.0137$ ($0.0131$) | $1.014$ [$0.988, 1.040$] | $0.2961$ |
| `log1p(max_stars)` | $+0.1973$ ($0.0050$) | $1.218$ [$1.206, 1.230$] | $< 10^-300$ | $+0.1949$ ($0.0050$) | $1.215$ [$1.203, 1.227$] | $< 10^-300$ |
| `z(earliest_repo_age_days)` | $+0.1332$ ($0.0100$) | $1.143$ [$1.120, 1.165$] | $2.74 \times 10^-40$ | $+0.1287$ ($0.0101$) | $1.137$ [$1.115, 1.160$] | $3.38 \times 10^-37$ |

## 4. Conclusion for RQ1
1. **Valid YAML Front Matter Matters:** Even after controlling for stars, repo age, and description length, having valid YAML front matter increases expected non-fork repository reuse by **44.1%** ($\text{IRR} = 1.441, p = 2.90 \times 10^{-6}$) and distinct owner adoption by **52.5%** ($\text{IRR} = 1.525, p = 9.74 \times 10^{-8}$).
2. **Instruction Length Has a Modest Positive Effect:** Each log-unit increase in `body_chars` is associated with a **4.5%** increase in expected non-fork reuse ($\text{IRR} = 1.045, p = 1.88 \times 10^{-5}$), while overly verbose front-matter descriptions slightly reduce reuse ($\text{IRR} = 0.945$) once `front_matter_valid` is accounted for.
3. **Ecosystem Visibility Dominates:** Repository popularity (`log1p(max_stars)`, $z = +39.68$) and time-in-ecosystem (`earliest_repo_age_days`, $z = +13.29$) remain the strongest drivers of skill propagation.
