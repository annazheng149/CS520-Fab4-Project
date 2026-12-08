# RQ2: exact reuse and near-duplicate skills

**Status: sample-data pipeline completed; human validation pending.**

## Data and method

Source: [GitSkills sample](https://github.com/giuseppedestefanis/gitskills-sample). Database SHA-256: `683888c923a51952fb66f83f21351ed5bf1127ddddf380e517592ae27c367658`.
There are 29,786 occurrences and 13,000 distinct contents. Following the baseline RQ1 cohort, 12,999 have usable text and positive body length; 1 representative(s) are excluded. Near-duplicate detection assesses 12,851 contents with at least 100 body characters and three words. The strict check uses exact filename SKILL.md and excludes symlink-like bodies (12,611 contents).

Exact reuse groups byte-identical file_sha values. All-repository counts are primary, matching Anna's RQ1; known-non-fork counts and known owner counts are secondary. Unknown fork or owner metadata is reported, never replaced by all-repository counts or an invented owner.

Candidates use Rahul's 128-permutation MinHash and 32 bands of four rows, seed 42. Final edges use exact set Jaccard over lowercase whitespace-normalized three-word shingles of the full file, including front matter. A shingle-count size bound filters impossible matches. No MinHash-estimate cutoff or character-length cutoff decides final similarity. Connected components group verified edges; not every pair in a component necessarily passes the threshold.

## Computed results

- Redundant file occurrences beyond one per hash: **16,786/29,786 (56.36%)**. This includes repeated paths within a repository and is not a count of developer copying actions.
- Usable distinct contents in multiple repositories: **2,854/12,999 (21.96%)**.
- Usable contents in multiple known non-fork repositories: **2,851**; in multiple known owners: **2,391**.
- At exact Jaccard >= 0.80: **664 verified pairs**, **243 non-singleton clusters**, **660 member contents**.
- Of those pairs, **478** span distinct repositories, involving **551/12,851 (4.29%)** assessed contents. Near-duplicate membership may overlap exact reuse.

### Disjoint categories (all usable contents, all repositories)

| Category | Contents | Share |
| --- | ---: | ---: |
| Exact reuse across repositories | 2,854 | 21.96% |
| Near duplication not assessed | 125 | 0.96% |
| Near-duplicate match only | 303 | 2.33% |
| No cross-repository match detected | 9,717 | 74.75% |

### Threshold sensitivity

| Population | Threshold | Assessed | Cross-repo near-duplicate contents | Share |
| --- | ---: | ---: | ---: | ---: |
| eligible | 0.75 | 12,851 | 764 | 5.95% |
| eligible | 0.80 | 12,851 | 551 | 4.29% |
| eligible | 0.85 | 12,851 | 283 | 2.20% |
| eligible | 0.90 | 12,851 | 195 | 1.52% |
| eligible | 0.95 | 12,851 | 109 | 0.85% |
| strict | 0.75 | 12,611 | 761 | 6.03% |
| strict | 0.80 | 12,611 | 550 | 4.36% |
| strict | 0.85 | 12,611 | 283 | 2.24% |
| strict | 0.90 | 12,611 | 195 | 1.55% |
| strict | 0.95 | 12,611 | 109 | 0.86% |

## Validation and interpretation

A retrieval audit compares 16 mixed random/positive-enriched anchor skills against all eligible skills (205,480 comparisons). It found 16 exact-threshold matches; LSH retrieved 16, missing 0. This is a limited retrieval check, not population recall or human precision.

Human review status: **pending**; 48/50 pairs have two binary ratings. Use the CSV and ignored data/q2_manual_review.html. Reruns preserve labels. Agreement and Cohen's kappa are calculated only from real paired yes/no ratings and saved in q2_summary.json.

The sample is selected by content hash. Exact-content occurrence groups are complete, but a similar, different-hash version may be absent. LSH can miss pairs; templates can create false positives. These are descriptive sample results, not estimates of copying intent, provenance or full-ecosystem originality. Do not interpret no match as original, or infer which repository copied which. Unknown metadata and unassessed short texts remain explicit. Cluster chaining and front-matter/template similarity need manual review. No independent-file binomial significance claim is made for clustered occurrences.

## Contribution and reproducibility

Uses Anna's RQ1 representative cohort, adapts Rahul's initial MinHash/LSH approach (commit 72f0ff1), and includes threshold, strict-cohort and two-rater checks discussed in Anshuman's evaluation guide. This version adds exact verification, cross-repository evidence, consistent missing-metadata handling, computed reporting, repeatable tests and review artifacts.

Run `py scripts/q2_duplication_clustering.py` and `py -m unittest discover -s tests -p test_q2*.py`. The sample run does not require RQ3 or changes to RQ1. See docs/RQ2.md for details.
