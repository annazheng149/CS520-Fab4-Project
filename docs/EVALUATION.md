# Evaluation Guide: Metrics and Tests per RQ

This guide lists the metrics and statistical tests each RQ owner can choose from, what each one tells us, and which combination the sanity checks on the sample data support best. It does not replace anyone's analysis: pick from these options when testing and drawing conclusions.

All numbers below come from `scripts/eval_sanity_checks.py` on `data/agent_skills_sample.db` (outputs in `results/eval/`, figures in `figures/eval_*.png`).

> **Note:** The "Sanity check evidence" numbers in this guide are exploratory trial runs used to choose metrics and tests. Some differ from the final results (for example, these trials estimate the negative binomial dispersion, while the final RQ1 model fixes it at 1.0). For reported results, see `results/q1_extended_findings.md`, `results/q2_findings.md`, `results/q3_findings.md` and `results/RESULTS_AND_DISCUSSION.md`.

## How to read a result (applies to every RQ)

| Rule | Why |
|---|---|
| Report the **effect size** with a 95% confidence interval, not only the p-value | With n = 13,000 skills almost everything is "significant": 30 of our 31 trial tests pass after correction, including effects too small to matter |
| Effect size labels: rank-biserial / Cliff's delta < 0.147 negligible, < 0.33 small, < 0.474 medium, else large (Romano et al. 2006, "Appropriate statistics for ordinal level data"); Spearman rho < 0.1 negligible, < 0.3 small, < 0.5 medium ([Cohen 1988](https://en.wikipedia.org/wiki/Effect_size#Pearson_r_or_correlation_coefficient)) | Gives a fixed, agreed meaning to "a meaningful relationship" before we look at results |
| Use **rank-based** tests (Spearman, Mann-Whitney) for counts and lengths | Reuse counts and lengths are heavily skewed (most skills sit in 1 repo, a few in 100+), so mean-based tests (Pearson, t-test) are misleading |
| Correct for many tests with [Benjamini-Hochberg](https://en.wikipedia.org/wiki/False_discovery_rate#Benjamini%E2%80%93Hochberg_procedure) | We run dozens of tests; this keeps the share of false discoveries at 5% |
| Check the result holds on the **Strict** population too (no stubs < 100 chars, no symlink bodies, filename exactly `SKILL.md`) | Makes sure noise rows don't drive the finding |
| "No meaningful relationship" is a valid conclusion | A tight confidence interval around zero is a finding, not a failure |

## Data quality checks (all RQs)

| Check | Result | Meaning |
|---|---|---|
| Each `file_sha` has exactly one representative | 0 violations | Exact-copy reuse counts are correct |
| Content matches its git hash | 100% | Text we analyze is what was on GitHub |
| Unusable length | 1 skill | Excluded everywhere |
| Stubs (< 100 chars) / symlink-like bodies / non-standard filename | 145 / 59 / 237 | Removed in the Strict population (12,611 skills left) |
| Valid YAML front matter | 86.9% | Usable as a structure feature |
| Bundled-file listing truncated | 13.5% | `sibling_count` is undercounted for these; treat with care |
| Sample share of full dataset | 0.69% of distinct skills | Near-duplicate pairs are only visible if both copies were sampled, so RQ2 near-dup rates are **lower bounds** |
| Skills with commit history (RQ3) | 3,010, 33 maintained by bots | RQ3 uses only this subset; flag bots |
| Snapshot date | 2026-07-23 | Latest commit in the sample; used for "days since last commit" |

---

## RQ1: Is instruction length associated with reuse across repositories?

Existing RQ1 work: `body_chars`, `repository_count`, Spearman, Mann-Whitney U with rank-biserial. Those stay. The additions below make the conclusion stronger.

### Metrics
| Metric | Definition | Link to RQ1 | What it helps us achieve | Formula |
|---|---|---|---|---|
| Instruction length (existing) | `body_chars`: characters in the body, front matter excluded | The "length" in RQ1 | How much guidance the author wrote | n/a |
| Repository count (existing) | Distinct repos holding the identical skill (`file_sha`) | The "reuse" in RQ1 | How widely the exact skill was copied | n/a |
| **Owner count** (added) | Distinct repo owners holding the skill | Reuse by **other developers** | Separates real community adoption from one person copying a skill into their own repos; a skill picked by 5 different people shows developer preference | n/a |
| **Reuse rate by length quartile** (added) | % of skills adopted by 2+ owners in each length quarter | Turns the correlation into something readable | One chart that shows whether longer skills get picked more often, and where | [Quantile](https://en.wikipedia.org/wiki/Quartile) |
| **Incidence rate ratio per doubling** (added) | exp(coefficient of log2 length) from the regression | Size of the length effect after controls | Plain-language effect: "doubling length goes with x% more adopters" | [IRR](https://en.wikipedia.org/wiki/Poisson_regression#Interpretation) |

### Tests
| Test | Use it to | Why it fits | Formula |
|---|---|---|---|
| Spearman rank correlation (existing) | Check if longer skills tend to have higher reuse | No normality needed; works on skewed counts | [Spearman](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient) |
| Mann-Whitney U + rank-biserial (existing) | Compare lengths of reused vs non-reused skills, and get how big the gap is | Rank-based; rank-biserial is the effect size on a -1..1 scale | [Mann-Whitney](https://en.wikipedia.org/wiki/Mann%E2%80%93Whitney_U_test), [rank-biserial](https://en.wikipedia.org/wiki/Mann%E2%80%93Whitney_U_test#Rank-biserial_correlation) |
| **Bootstrap 95% CI** (added) | Show the effect size range | If the whole interval is below 0.1, "negligible" is a firm conclusion, not luck | [Bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)) |
| **Chi-square test across quartiles** (added) | Check if reuse rate differs between length bands | Works on the quartile table directly | [Chi-square](https://en.wikipedia.org/wiki/Pearson%27s_chi-squared_test) |
| **Negative binomial regression** (added) | Estimate the length effect while holding popularity and repo age fixed | Popular, older repos get copied more regardless of length; NB fits over-dispersed counts (alpha = 9.8, AIC 21,626 vs Poisson 50,762) | [NB regression](https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.NegativeBinomial.html), [AIC](https://en.wikipedia.org/wiki/Akaike_information_criterion) |
| **Split-half replication** (added) | Rerun on two random halves (by hash parity) | Same sign and size in both halves = stable result | n/a |

### Sanity check evidence
| Check | Result |
|---|---|
| Spearman length vs repo count | 0.041 [0.024, 0.059], negligible |
| Spearman length vs owner count | 0.065 [0.047, 0.083], negligible (CI stays below 0.1) |
| Rank-biserial, reused by 2+ owners vs not | 0.095 [0.070, 0.120], negligible |
| Reuse rate by length quartile | 16.7%, 15.5%, 18.6%, 22.7% (chi-square p < 0.001): only the longest quarter stands out |
| NB regression, length doubling (All / Strict) | IRR 1.10 [1.06, 1.13] / 1.19 [1.14, 1.23] |
| NB regression, valid front matter (All / Strict) | IRR 3.9 [3.2, 4.7] / 4.8 [3.9, 6.0]: the strongest structural signal |
| Split halves | 0.059 and 0.072: consistent |
| Popularity control check | `max_stars` over all copies correlates 0.47 with repo count, but **0.36 of that appears even with randomly shuffled stars** (more copies = more chances at a high max). Stars of the skill's own repo correlate only 0.02. **Use the representative repo's stars as the control, not the max across copies.** |

### Recommended combination
Owner count as primary outcome (repo count as secondary), Spearman + rank-biserial with bootstrap CIs, quartile chart for the slide, NB regression with representative-repo stars and age as controls. Expected conclusion: length has a statistically detectable but negligible association with reuse; valid front matter matters much more.

---

## RQ2: Are developers creating new skills, or copying and slightly modifying existing ones?

### Metrics
| Metric | Definition | Link to RQ2 | What it helps us achieve | Formula |
|---|---|---|---|---|
| Exact copy rate | (file occurrences - distinct skills) / file occurrences | "Copying" without changes | How much of the ecosystem is pure copy-paste | [Proportion CI](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval) |
| Cross-owner copy rate | % of distinct skills held by 2+ owners | Copying **from other developers** | Separates borrowing from others vs reusing your own work | n/a |
| Within-owner copy share | % of multi-repo skills that never leave one owner | Self-reuse | Shows how much "copying" is just one developer's habit | n/a |
| Near-duplicate rate | % of skills with a very similar but not identical twin (similarity >= threshold) | "Slightly modifying" | How often developers copy and then tweak | [Jaccard](https://en.wikipedia.org/wiki/Jaccard_index) |
| Modification size | % of lines changed between near-duplicate pairs (1 - line diff ratio) | How "slight" the modification is | Distinguishes small tweaks from real rewrites | [SequenceMatcher.ratio](https://docs.python.org/3/library/difflib.html#difflib.SequenceMatcher.ratio) |
| Originality rate | 100% - exact copies - near-duplicates | "Creating new" | Share of genuinely new skills | n/a |
| Detector precision | Of pairs flagged as modified copies, % a human agrees are the same skill | Trust in the near-dup rate | Tells us the near-dup rate isn't inflated by false matches | [Precision](https://en.wikipedia.org/wiki/Precision_and_recall) |
| Detector recall | Of known same-skill variants, % the detector catches | Coverage of the near-dup rate | Tells us how much copying we miss | [Recall](https://en.wikipedia.org/wiki/Precision_and_recall) |

### Tests
| Test | Use it to | Why it fits | Formula |
|---|---|---|---|
| Word 3-shingle Jaccard similarity (MinHash for scale) | Decide if two skills are near-duplicates | Measures shared phrases, so it is strict about wording: right for "slight modification" | [w-shingling](https://en.wikipedia.org/wiki/W-shingling), [MinHash](https://en.wikipedia.org/wiki/MinHash) |
| TF-IDF cosine similarity | Find related variants of the same skill | Weights distinctive words, robust to reordering and added sections | [TF-IDF](https://en.wikipedia.org/wiki/Tf%E2%80%93idf), [cosine](https://en.wikipedia.org/wiki/Cosine_similarity) |
| Line diff ratio | Measure modification size of a near-duplicate pair | Counts changed lines, easy to explain | [difflib](https://docs.python.org/3/library/difflib.html) |
| Separation AUC (same-name vs random pairs) | Choose the similarity measure | Higher AUC = better at telling related skills from unrelated ones | [ROC AUC](https://en.wikipedia.org/wiki/Receiver_operating_characteristic#Area_under_the_curve) |
| Threshold sweep (0.7 / 0.8 / 0.9) | Show the conclusion doesn't depend on one cut-off | Reports the rate at each threshold | n/a |
| Binomial test vs 50% | Check the project plan's "about 50% duplication" claim | Exact test for a proportion | [Binomial test](https://en.wikipedia.org/wiki/Binomial_test) |
| Cohen's kappa (2 raters, 50 pairs) | Confirm raters agree on what a "modified copy" is | Needs >= 0.6 (substantial agreement) before trusting manual precision | [Cohen's kappa](https://en.wikipedia.org/wiki/Cohen%27s_kappa) |

### Sanity check evidence
| Check | Result |
|---|---|
| Exact copy rate | 56.4% [55.8, 56.9] of file occurrences; above 50% (binomial p < 0.001) |
| Skills copied to 2+ repos / by 2+ owners | 22.0% / 18.4% |
| Multi-repo copies that stay within one owner | 16.2% |
| Names shared by 2+ different contents | 549 names, 3,277 pairs scored |
| Separation AUC: TF-IDF cosine / Jaccard 3-shingle / line diff | **0.93** / 0.80 / 0.63 |
| False positives on 3,000 random unrelated pairs at 0.8 | 0% for all three |
| Skills with a same-name near-duplicate (Jaccard 0.7 / 0.8 / 0.9) | 2.3% / 1.9% / 1.4% (lower bound) |
| Median modification size of near-duplicates | 3.7% of lines changed: the tweaks really are slight |

### Recommended combination
Exact copy rate + cross-owner rate for "copying"; Jaccard 3-shingle at 0.8 for "slight modification" (strict, 0% false positives), TF-IDF cosine to find looser variants (best separation); modification size from line diff; manual 50-pair check with Cohen's kappa for precision and same-name pairs for recall. State that near-duplicate rates are lower bounds because of sampling.

---

## RQ3: Do popular skills continue to improve over time, or do developers stop maintaining them?

### Metrics
| Metric | Definition | Link to RQ3 | What it helps us achieve | Formula |
|---|---|---|---|---|
| Popularity: repo stars | Stars of the skill's own repo (top third vs rest) | "Popular" as attention | Are visible skills maintained more? | n/a |
| Popularity: adoption | Skill held by 2+ owners | "Popular" as use | Are widely used skills maintained more? | n/a |
| Commit count | Commits to the skill file | "Continue to improve" | How many times developers edited it | n/a |
| Active lifespan | Last commit - first commit (days) | How long improvement lasted | Long lifespan = sustained work | n/a |
| Update rate | (commits - 1) per 30 days of age | Improvement adjusted for age | Fair comparison between young and old skills | n/a |
| Inactive flag | No commit in the last 90 days before the snapshot (only skills older than 90 days) | "Stop maintaining" | Share of skills developers abandoned | n/a |

### Tests
| Test | Use it to | Why it fits | Formula |
|---|---|---|---|
| Spearman (raw and age-controlled partial) | Check if more popular skills get more updates | Rank-based; partial version removes the effect of skill age | [Partial correlation](https://en.wikipedia.org/wiki/Partial_correlation) |
| Mann-Whitney U + rank-biserial | Compare maintenance of popular vs other skills | Effect size of the gap | [Mann-Whitney](https://en.wikipedia.org/wiki/Mann%E2%80%93Whitney_U_test) |
| Chi-square on inactive % | Simple abandonment comparison for the slide | "X% of popular vs Y% of others abandoned" | [Chi-square](https://en.wikipedia.org/wiki/Pearson%27s_chi-squared_test) |
| Kaplan-Meier + log-rank | Compare time until abandonment | Keeps skills too young to judge as [censored](https://en.wikipedia.org/wiki/Censoring_(statistics)) instead of dropping them | [Kaplan-Meier](https://en.wikipedia.org/wiki/Kaplan%E2%80%93Meier_estimator), [log-rank](https://en.wikipedia.org/wiki/Logrank_test) |

### Sanity check evidence
| Check | Result |
|---|---|
| Skills with a single commit | 67.4%: commit count has little spread, so it can't be the main metric |
| Median skill age | 86 days: the ecosystem is young |
| Eligible skills per window (60 / 90 / 180 days) | 1,950 / 1,428 / 149: 180 days leaves too few, **90 days is the best window** |
| Inactive at 90 days | 86.3% of eligible skills |
| Stars top third cutoff | only 2 stars: a weak popularity signal in this sample |
| Stars vs maintenance | rank-biserial 0.08 to 0.10 (negligible); log-rank p = 0.21 (no difference) |
| Adoption (2+ owners) vs maintenance | rank-biserial -0.22 to -0.24 (small, negative); inactive 97.3% vs 82.4%; log-rank p < 0.001 |
| Age-controlled vs raw Spearman | nearly identical: age is not driving the result |

Caveat: commit history covers the representative copy only. For a widely copied skill this copy is often a vendored one (added once, never edited), so "adopted skills are abandoned" may partly reflect where the history was measured, not the original author.

### Recommended combination
Inactive flag (90 days) + Kaplan-Meier with log-rank as the primary measure; update rate and lifespan with rank-biserial as secondary; popularity measured both by adoption (primary) and stars. Report the representative-copy caveat.

---

## Running the checks

```
pip install -r requirements.txt
python scripts/eval_sanity_checks.py
```

Takes under a minute. Output is deterministic (seed 42), so reruns give identical CSVs.
