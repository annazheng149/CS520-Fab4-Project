# Final Report: Sections 4 and 5

Every number below comes from the committed result files and can be traced through `results/final/headline_results.csv` (one row per claim, with its test, N and source file). That table and the RQ2 precision tables are produced by `python scripts/results_synthesis.py`, which needs no database.

**Data.** GitSkills sample (`agent_skills_sample.db`): 29,786 file occurrences, 13,000 distinct contents, 12,999 usable skills. The snapshot cutoff is 2026-07-23 and the seed is 42. **All** means every usable skill. **Strict** (12,611 skills) removes stubs and symlink-like files. RQ3 uses the 3,010 skills that have commit history (2,872 in the Strict non-bot cohort).

**Reporting rules.** These follow the evaluation plan in `docs/EVALUATION.md`.
- Effect sizes come with bootstrap 95% CIs.
- p-values are Benjamini-Hochberg adjusted within each RQ (q-values).
- An effect is called *negligible*, *small* or *medium* by standard thresholds. For Spearman's rho these are |rho| < 0.1, < 0.3 and < 0.5. For rank-biserial r they are < 0.147, < 0.33 and < 0.474.
- With N in the thousands nearly everything is "significant", so the effect size carries the conclusion, not the p-value.

---

## 4. Results

### RQ1. Does skill length relate to reuse?

**Answer: barely.** Longer skills are adopted slightly more often, but the effect is negligible. Having valid YAML front matter matters far more: such skills are reused about twice as often as skills without it, all else equal.

**Table 1. Length and structure versus adoption (outcome: number of distinct owners holding the skill).**

| Measure | All (N = 12,999) | Strict (N = 12,611) | Size or reading |
|---|---|---|---|
| Spearman rho, length vs owners | 0.065 [0.049, 0.082] | 0.066 [0.050, 0.084] | negligible |
| Rank-biserial, length: 2+ owners vs 1 owner | 0.095 [0.070, 0.119] | 0.095 [0.070, 0.123] | negligible |
| Share adopted by 2+ owners, length quartiles Q1 to Q4 | 16.7%, 15.5%, 18.6%, 22.7% | | chi2 = 65.3, V = 0.071 |
| NB GLM IRR per doubling of length | 1.057 [1.043, 1.072] | 1.077 [1.061, 1.094] | +6 to 8% per doubling |
| NB GLM IRR, valid YAML front matter | **2.06 [1.77, 2.40]** | **2.21 [1.89, 2.59]** | about 2x |
| NB GLM IRR, representative-repo stars (log) | 0.940 [0.928, 0.952] | 0.938 [0.926, 0.950] | −6% per log unit |

The negative binomial model (NB GLM) also controls for description length, sibling-file count and representative-repo age. All terms shown have q < 1e-14. The model fixes the dispersion at alpha = 1.0.

![RQ1 effects](../figures/q1_extended_effects.png)

*Figure 1. RQ1 effect sizes with 95% CIs, All and Strict cohorts.*

**How to read it.** Length and adoption have a rank correlation of 0.065, which explains well under 1% of the variation in adoption. The quartile table shows the only visible pattern: the longest quarter of skills is adopted 6 to 7 points more often than the rest. The rank-based tests are confirmed by the model, which holds everything else fixed. Doubling a skill's length multiplies the expected number of adopting owners by only 1.06. Valid YAML front matter (the `name`/`description` header the agent runtime reads) doubles it. Reuse therefore tracks whether a skill is well-formed much more than how long it is.

**How we know it makes sense.**
1. **Two cohorts agree.** Removing stubs and symlink-like files (Strict) changes the correlations by less than 0.002. It moves the model estimates slightly up (front matter IRR from 2.06 to 2.21), so the stubs, if anything, dilute the effect.
2. **Split-half replication.** Splitting the skills by hash parity gives rho = 0.059 and 0.072, the same conclusion in two disjoint halves.
3. **Popularity was not allowed to leak in.** The "max stars over all repositories holding a skill" correlates with adoption at rho = 0.49. That is mechanical: a skill copied into more repositories has more chances to land in a starred one. The evaluation checks found this. Using the stars of a single representative repository instead drops the correlation to 0.022. The main model uses representative-repo stars. The sensitivity model with max-stars controls keeps the same direction for length and front matter (IRR 1.03 and 1.52).
4. **The parser was checked by hand.** Two raters audited 50 random skills. The extracted front matter, description and sibling counts were correct for 47 of 50 (Cohen's kappa = 1.0).
5. **Multiple testing.** 149 of 154 RQ1 tests pass BH at q < 0.05. That count is a reminder of sample size, not of importance. Only front matter and the max-stars artefact reach a meaningful size.

### RQ2. How much duplication and copy-and-modify reuse is there?

**Answer: duplication is dominated by verbatim copying. Genuine copy-and-modify is rare.** More than half of all skill files are byte-identical copies, and 22% of distinct skills appear in two or more repositories. Only about 1.5 to 2% of skills have a modified cross-repository copy that a human confirms as such.

**Table 2. Exact and near duplication (12,999 usable skills; 12,851 long enough for near-duplicate detection).**

| Measure | Value |
|---|---|
| File occurrences that are redundant exact copies | 16,786 / 29,786 (**56.4%**) |
| Distinct skills in 2+ repositories (exact copies) | 2,854 / 12,999 (**22.0%**) |
| Distinct skills in 2+ owners (exact copies) | 2,391 / 12,999 (18.4%) |
| Skills with a cross-repo near-duplicate, Jaccard ≥ 0.80 | 551 / 12,851 (4.3%) |
| Same, at Jaccard 0.75 / 0.85 / 0.90 / 0.95 | 5.9% / 2.2% / 1.5% / 0.8% |
| Skills with no cross-repository match at all | 74.8% |
| LSH retrieval audit (16 anchors, brute force) | 16 / 16 exact matches found, 0 missed |

Near-duplicates were found with MinHash/LSH (128 permutations, 32 bands) and every candidate was re-scored with exact 3-word-shingle Jaccard. The Strict cohort gives the same rates to within 0.1 points (4.4% at 0.80).

**Table 3. Human precision of the near-duplicate detector (50 random cross-repository pairs at J ≥ 0.80; 48 with a consensus label).**

| Jaccard band | Confirmed modified copies | Precision [Wilson 95% CI] |
|---|---|---|
| 0.80 to 0.85 | 4 / 34 | 12% [5%, 27%] |
| 0.85 to 0.90 | 3 / 5 | 60% [23%, 88%] |
| 0.90 to 0.95 | 4 / 4 | 100% [51%, 100%] |
| 0.95 to 1.00 | 5 / 5 | 100% [57%, 100%] |
| **All ≥ 0.80** | **16 / 48** | **33% [22%, 47%]** |
| Pairs across different owners | 16 / 23 | 70% [49%, 84%] |
| Pairs within the same owner | 0 / 25 | 0% [0%, 13%] |

![RQ2 precision by band](../figures/final_rq2_precision_by_band.png)

*Figure 2. Share of reviewed pairs judged true modified copies, by similarity band. Labels show confirmed/reviewed; bars show Wilson 95% CIs.*

**How to read it.** The headline near-duplicate rate (4.3% at J ≥ 0.80) overstates copy-and-modify reuse. Two thirds of the pairs at the 0.80 threshold are not copies of each other. They are siblings within one owner's repositories that share boilerplate, and none of the 25 same-owner pairs was judged a copy. Precision rises sharply above J = 0.85 (12 of 14 pairs) and is perfect above 0.90 (9 of 9). At those thresholds 2.2% and 1.5% of skills have a cross-repository near-duplicate, so about 1.5 to 2% of skills show human-verified copy-and-modify. That is roughly a tenth of the exact-copy rate (22%). When skills are reused, they are copied as-is.

**How we know it makes sense.**
1. **Threshold sweep.** The near-duplicate rate falls smoothly from 5.9% to 0.8% as the threshold rises from 0.75 to 0.95. There is no cliff that a single threshold choice could hide.
2. **The detector does not miss matches it should find.** For 16 anchor skills we compared each against all 12,851 eligible skills by brute force (205,480 comparisons). LSH found all 16 exact-threshold matches.
3. **The detector's false positives are explained.** A human review measured precision per band rather than assuming it, and the errors have one clear cause (same-owner boilerplate).
4. **Exact counts need no estimation.** Byte-identical reuse is counted from content hashes, so the 22% figure carries no detector error.

### RQ3. Are skills maintained, and does popularity predict maintenance?

**Answer: most skills are not maintained after creation.**
- Stars have at most a weak link to upkeep (no difference in survival).
- Widely adopted skills are the *least* maintained copies (a small effect, but the strongest one in RQ3).

**Table 4. Maintenance (3,010 skills with commit history; 1,428 at least 90 days old).**

| Measure | Value |
|---|---|
| Skills with a single commit | 67.4% |
| Median skill age at snapshot | 86 days |
| Inactive ≥ 90 days (among skills aged ≥ 90 days) | **86.3%** of 1,428 |
| 90-day inactive: adopted (2+ owners) vs single owner | **97.3% vs 82.4%** (chi2 = 50.6, q < 1e-11) |
| 90-day inactive: ≥ 2 stars vs fewer | 82.4% vs 89.3% (chi2 = 13.6, p = 2e-4) |
| Kaplan-Meier, adopted vs not: still active at 30 days | 45.0% vs 64.4% (log-rank chi2 = 82.2, p = 1e-19) |
| Kaplan-Meier, ≥ 2 stars vs fewer: still active at 30 days | 59.4% vs 60.6% (log-rank p = 0.20, n.s.) |
| Rank-biserial, update rate: adopted vs not | −0.24 [−0.27, −0.20], small |
| Rank-biserial, update rate: ≥ 2 stars vs fewer | 0.08 [0.05, 0.12], negligible |

![RQ3 survival](../figures/q3_survival_and_commits.png)

*Figure 3. Kaplan-Meier curves for time to 90 days without a commit, and commit-count distribution.*

**How to read it.** Two thirds of skills were committed once and never touched again. Of those old enough to judge, 86% had no commit in the last 90 days.

Popularity by *attention* (stars) has only a weak link to upkeep. Starred skills are slightly less often inactive in the cross-sectional test (82% vs 89%), and stars correlate weakly with update rate (age-controlled rho = 0.13). But the gap disappears in survival analysis (p = 0.20), and the rank-biserial effect is negligible.

Popularity by *adoption* goes the other way. Skills that other owners have taken up are inactive 97% of the time, and their survival curve drops faster. Combined with RQ2, the picture is that a skill is copied into a repository and then left alone there.

**How we know it makes sense.**
1. **Age is not the explanation.** Older skills have had more time both to be adopted and to go quiet. Age-controlled partial Spearman correlations are nearly identical to the raw ones (for example, owners vs update rate: −0.21 partial).
2. **Bots and stubs are not the explanation.** The Strict non-bot cohort (2,872 skills) gives the same results: 97.5% vs 82.1% inactive for adopted vs not, log-rank chi2 = 90.5. Stars stay non-significant (p = 0.36).
3. **The window choice is not the explanation.** The 90-day window was chosen because the ecosystem is young: only 149 skills are 180 days old and 1 is 365 days old. On those 149 skills the 180-day window gives the same direction for adoption (90% vs 42% inactive, p = 3e-9). There, starred skills look better maintained (66% vs 86% inactive, p = 0.007), but this subset is too small to overturn the 90-day survival result for stars.
4. **Survival handles censoring.** Kaplan-Meier uses every skill, including those too young for the 90-day test. It agrees with the chi-square on the eligible subset.
5. **Multiple testing.** 253 of 323 RQ3 tests pass BH at q < 0.05. As in RQ1, we interpret effect sizes, and only the adoption contrasts reach "small".

---

## 5. Discussion and Threats to Validity

### 5.1 What the results mean

The three answers describe one ecosystem pattern: **copy and freeze**.

- Skills spread by verbatim copying (RQ2: 22% exact reuse vs about 2% verified modified reuse).
- Copies are almost never updated afterwards (RQ3: 86% inactive at 90 days, 97% for adopted skills).
- What gets copied is well-formed skills, not long ones (RQ1: front matter IRR ≈ 2, length negligible).

**For skill authors:** a skill is consumed as a unit, so the version an adopter copies is the version they keep. Getting the front matter right matters more for uptake than adding content. Fixes published later are unlikely to reach existing copies.

**For tool and platform builders:**
- The ecosystem behaves like vendored code without a package manager.
- The 56% of files that are redundant copies are update-propagation debt. A registry, version pinning, or a "this skill has a newer upstream" signal would target the main reuse path.
- Content-hash deduplication alone captures most reuse. Near-duplicate detection is worth adding only at high thresholds (J ≥ 0.85); below that it mostly finds shared boilerplate.

**For researchers:**
- Repository stars are a poor proxy for skill quality or care. They predict maintenance only weakly, and not at all in survival analysis.
- Aggregating stars over every repository holding a skill (max stars) creates a spurious medium-sized correlation with adoption. Future studies should use per-repository popularity.

### 5.2 Threats to validity and how we addressed them

**Construct validity: are we measuring the right thing?**

*Reuse.* We measure reuse as the same content hash appearing in several repositories or owners. This misses reuse by reference: installing a skill from a central location without committing it.
- **Mitigation:** we report owners as the primary measure, so that one owner's many repositories do not count as adoption, and non-fork repositories as a secondary measure.
- **Remaining threat:** the reuse rates are lower bounds.

*Copy-and-modify.* Text similarity is a proxy for modification, and the review showed it can confuse shared boilerplate with copying.
- **Mitigation:** we measured precision by hand per similarity band and report the verified rate (about 1.5 to 2%) next to the raw rate (4.3%), instead of the raw rate alone.

*Abandonment.* "No commit in 90 days" may mean finished rather than abandoned. A short skill that works does not need edits.
- **Mitigation:** we call the outcome "inactive", not "abandoned", and test 90/180/365-day windows.
- **Remaining threat:** the interpretation of inactivity as neglect remains a judgment.

**Internal validity: could something else explain the relationships?**

*Representative-copy history.* Commit history exists only for one representative copy of each content hash. For widely copied skills this is often a downstream copy that was checked in once. The 97% inactivity of adopted skills is therefore partly a measurement boundary: upstream maintenance by the original author is unobserved.
- **Mitigation:** we state this caveat with the RQ3 result rather than presenting it as proof that popular skills are neglected.
- **Remaining threat:** this is the largest open threat to RQ3.

*Confounding by age and repository popularity.* Older skills have more time to be copied and to go quiet. Popular repositories attract more copies.
- **Mitigation:** RQ1 models control for representative-repo age and stars. RQ3 uses age-controlled partial correlations and Kaplan-Meier with censoring. The results did not change.

*The max-stars artefact.* This was found during evaluation design and replaced with representative-repo stars in all primary analyses. The max-stars model is kept only as a sensitivity check.

*Model choice.* The NB model fixes dispersion at alpha = 1.0. In an exploratory run with dispersion estimated from the data (alpha ≈ 9.8), the direction stayed the same and the IRRs were larger (length about 1.10, front matter about 3.9). The conclusion "front matter matters, length barely" is therefore conservative under the fixed-alpha model.

*Renames and moves.* These can reset file history and make a maintained skill look young or inactive. This is not corrected. Given that 67% of skills have a single commit, it is unlikely to reverse the result.

**External validity: does it generalise?**

*Sample.*
- We analysed the public sample, which is 13,000 content hashes selected by hash, out of about 1.88 million skills in the full dataset. Hash-based selection is close to random with respect to content.
- **Remaining threat:** RQ2's near-duplicate rate is a lower bound, since a similar version with a different hash may not be in the sample. Exact-copy groups are complete because they share the hash.
- The full dataset was not processed in the project timeframe.

*Time.* The ecosystem is young (median skill age 86 days) and the data is a single snapshot from July 2026. Maintenance patterns may change as skills mature. The 365-day window has only one eligible skill, so we make no long-term maintenance claim.

*Platform.* The data covers public GitHub repositories found by code search. Private and enterprise skills, and skills distributed outside GitHub, are not represented.

**Conclusion validity: are the statistical conclusions sound?**

*Large N makes everything significant.*
- **Mitigation:** we interpret effect sizes with stated thresholds, give bootstrap CIs, and apply Benjamini-Hochberg correction per RQ. Several significant results are explicitly called negligible (length in RQ1, the stars rank-biserial in RQ3).

*Small manual samples.* The two human audits have 50 items each, so per-band precision has wide intervals (for example, 3/5 gives 23% to 88%).
- **Mitigation:** we report Wilson intervals. The main RQ2 conclusion rests on the clear jump between the lowest band (4/34) and the bands above 0.90 (9/9), not on any single band estimate.

*Perfect inter-rater agreement.*
- Both audits show Cohen's kappa = 1.0. In RQ2, the raters agreed on 48 of 50 pairs, and the 2 others were marked "uncertain" by one rater and excluded.
- Perfect agreement is unusual. It may reflect clear-cut items, or labels that were reconciled before recording.
- The kappa values should be read as agreement on the final recorded labels, not as a measure of independent labelling difficulty.

*Non-independence.* Copies of one skill are not independent observations.
- **Mitigation:** all analyses use one row per distinct content (not per file occurrence), and RQ2 makes no significance claims over clustered occurrences.

**Reliability: can someone else get the same numbers?**
- All scripts use a fixed seed (42) and snapshot cutoff, and record the database SHA-256.
- 29 unit tests cover the parsing, matching, statistics and synthesis code.
- We re-ran every analysis script from a clean checkout. The regenerated result files matched the committed ones up to floating-point rounding.
- Every number in Section 4 is listed with its source file in `results/final/headline_results.csv`.

---

## Appendix: Individual contribution (Anshuman Agarwal)

- Designed the evaluation framework in `docs/EVALUATION.md`. For each research question it gives the metrics and statistical tests, effect-size thresholds, the All/Strict cohort split, bootstrap CIs, Benjamini-Hochberg correction and split-half replication. The RQ1-extended, RQ2 and RQ3 analyses adopted it.
- Wrote `scripts/eval_sanity_checks.py`:
  - a data-quality audit plus trial runs of the candidate tests;
  - found that max-stars inflates the popularity-adoption correlation, which led the team to switch to representative-repo stars;
  - chose the 90-day inactivity window for RQ3 from the age distribution;
  - produced the `eval_*` figures.
- Prepared the evaluation slides and speaker notes for the mid-project presentation.
- Wrote Section 4 (Results) and Section 5 (Discussion and Threats to Validity) of the final report.
- Wrote `scripts/results_synthesis.py` and its tests:
  - the human-precision analysis of RQ2 by similarity band and owner relation;
  - the verified copy-and-modify rate;
  - the cross-RQ traceability table `results/final/headline_results.csv`.
- Prepared the Results part of the final presentation.
