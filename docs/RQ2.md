# Running and presenting RQ2

RQ2 asks whether developers create new skills or copy and modify existing ones.
This implementation measures exact reuse and detectable near-duplicates. It does
not establish copying intent or prove that unmatched skills are original.

## Run

Use Python 3.11 or newer. From the repository root:

```powershell
py -m pip install -r requirements.txt
py scripts/inspect_data.py
py scripts/q2_duplication_clustering.py
py -m unittest discover -s tests -p "test_q2*.py"
```

The dataset belongs in `data/agent_skills_sample.db`, as described in README.md.
It is ignored by Git. The analysis opens it read-only and checks representative
uniqueness before computing results. A missing path does not create an empty DB.
Custom paths are supported:

```powershell
py scripts/q2_duplication_clustering.py --database path/to/sample.db --output-root path/to/output
```

This is the completed **sample-data pipeline**. It keeps texts in memory and is
not a claim that the full dataset has been processed or will fit in memory.

## Method and connection to teammates' work

- Anna's RQ1 uses one usable representative per exact `file_sha`, positive
  `body_chars`, and distinct repository counts. RQ2 retains that baseline cohort
  and adds exact-versus-near-duplicate evidence.
- Rahul's initial implementation (72f0ff1) supplied the 128-permutation MinHash /
  32-band LSH approach. This revision retains candidate generation, then verifies
  candidates with **exact** Jaccard over normalized three-word shingle sets.
- Anshuman's evaluation guide motivated strict-population checks, threshold
  sensitivity and two-rater validation. Descriptive rates are reported without
  treating dependent file copies as independent binomial trials.

The primary exact-reuse metric is the proportion of usable distinct contents
found in multiple repositories. A separate occurrence metric counts redundant
files beyond one per hash. Their denominators differ and must remain separate.
Known non-fork counts never include unknown metadata or fall back to all repos.
Known owner counts use recorded repository owners; missing owners are not invented.

Near-duplicate assessment requires at least 100 body characters and three words.
Jaccard uses full file text, including front matter, after lowercasing and
whitespace normalization. Only LSH candidates are verified, so the final search
is approximate even though every reported pair score is exact. A set-size bound
rejects mathematically impossible matches; character-length ratios and estimated
similarities do not decide edges. The primary threshold is 0.80; sensitivity runs
at 0.75, 0.80, 0.85, 0.90 and 0.95. Strict analysis retains standard `SKILL.md`
filenames and excludes symlink-like bodies. Cluster chaining is explicitly allowed;
membership does not mean every pair in the component passes the threshold.

Cross-repository near-duplicates require both contents to have repository
locations and at least one choice of different hosting repositories. The output
also distinguishes cross-owner and known-non-fork evidence. This distinguishes
within-repository variants from evidence relevant to reuse across repositories.

## Outputs

| File in results/ | Purpose |
| --- | --- |
| q2_exact_baseline.csv | Occurrence-level exact redundancy, all and known non-forks |
| q2_near_duplicate_pairs.csv | Exact scores and repository/owner scope flags for candidate pairs >= 0.75 |
| q2_near_duplicate_clusters.csv | Per-content counts, assessment flags, clusters and disjoint categories |
| q2_threshold_sensitivity.csv | Eligible and strict cohort results at every threshold |
| q2_duplication_categories.csv | Categories that sum to one stated denominator per scope |
| q2_summary.json | Database checksum, configuration, retrieval audit and actual reviewer status |
| q2_findings.md | Findings generated from the computed results |
| validation_sample_q2_duplicates.csv | Deterministic 50-pair manual review sheet |

The figure is `figures/q2_duplication_breakdown.png` (and SVG). The private/local
review page at `data/q2_manual_review.html` displays complete escaped snapshot
texts side by side; live repository links may differ from that snapshot. It stays
ignored along with the database. Presentation materials are outside the repo.

## Human validation: the remaining team task

1. Open `data/q2_manual_review.html` in a browser, and open
   `results/validation_sample_q2_duplicates.csv` in a spreadsheet editor.
2. Two people independently enter `yes`, `no` or `uncertain` in their own rater
   column. Use `review_notes` to record ambiguity and template-only matches.
3. `yes`: substantially shared task instructions, including formatting-only
   variants. `no`: generic template wording only, or materially different tasks.
   Neither label proves copying or its direction. Review full text, not previews.
4. Discuss disagreements after independent ratings; keep the original ratings.
   Do not silently count `uncertain` as yes or no.
5. Refresh the status without rerunning the whole search:

```powershell
py scripts/q2_duplication_clustering.py --review-only
```

Metrics include paired binary-label count, raw agreement, Cohen's kappa when
defined, and each rater's yes fraction. No human labels are fabricated. Pending
review is legitimate at the midpoint. Rerunning preserves existing labels by hash
pair; labeled pairs that leave the current sample are archived separately.

The review sample covers detected cross-repository candidate pairs, so it assesses
their precision under the rubric, not recall. The separate retrieval audit checks
16 mixed random/positive-enriched anchors against all eligible texts; it is a
limited candidate-retrieval check, not a population recall estimate.

## Presentation wording

Use the numbers in `results/q2_findings.md`. State that they describe the sample.
Exact matching is more common in these measurements than detected near-duplicate
variation, but the two rates use different units and overlap. The sample contains
complete exact-content groups, while a modified different-hash version may not
have been sampled. Shared templates and candidate-search misses also limit the
near-duplicate result. Avoid claiming an originality percentage or that text
similarity proves developer copying.

The previous branch's 665 / 5.17% near-duplicate result used estimated similarity
and did not require cross-repository pairs. It should not be mixed with this
revision's exact-verified, repository-aware counts. Read the current findings.
