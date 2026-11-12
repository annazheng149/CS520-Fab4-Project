# Q2: Are Developers Creating New AI Agent Skills, or Mostly Copying and Slightly Modifying Existing Skills?

## 1. Methodology
To distinguish verbatim reuse from "copy-and-tweak" cloning, we conducted a two-stage duplication analysis across the GitSkills sample dataset ($29,786$ total skill occurrences across $11,841$ repositories and $10,786$ distinct owners):
1. **Exact Duplication Baseline:** We grouped all $29,786$ occurrences by exact content hash (`file_sha`) across all repositories, non-fork repositories (`repos.is_fork = 0`), and distinct repository owners (`repos.owner`).
2. **Near-Duplicate Clustering via MinHash + LSH:** From the $12,999$ valid representative skills, we filtered out $144$ trivial stubs (`body_chars < 100`), leaving $12,855$ substantive skills. Each skill was tokenized into normalized whitespace 3-word shingles and indexed with a 128-permutation universal MinHash (`seed=42`) and Locality-Sensitive Hashing (LSH). Candidate pairs within $\pm 30\%$ character length were linked across a sensitivity grid of Jaccard similarity thresholds $J \in [0.75, 0.80, 0.85, 0.90, 0.95]$ and grouped via connected components (`scipy.sparse.csgraph.connected_components`).

---

## 2. Exact Duplication Baseline Results
- **File Occurrence Level ($N = 29,786$):** Exactly **$16,786$ occurrences ($56.36\%$)** are verbatim, unmodified copies of an existing `file_sha` ($16,723$ across non-fork repositories, or $56.27\%$).
- **Distinct Skill Level ($N = 12,999$):**
  - **$2,854$ distinct skills ($21.96\%$)** are reused verbatim across multiple repositories ($2,851$ excluding the 3 null-metadata single-repo skills).
  - **$2,469$ distinct skills ($18.99\%$)** are reused verbatim across multiple **distinct repository owners**, showing that $86.5\%$ of multi-repo exact reuse crosses organizational/user boundaries rather than merely staying within one developer's own repositories.

---

## 3. Near-Duplicate Clustering & Threshold Sensitivity

| Jaccard Threshold ($J$) | Near-Duplicate Clusters ($>1$ skill) | Skills in Near-Duplicate Clusters | % of Non-Stub Skills ($N=12,855$) | % of All Valid Skills ($N=12,999$) | Max Cluster Size | Near-Duplicate Pairs |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $0.75$ | $189$ | $915$ | $7.12\%$ | $7.04\%$ | $374$ | $2,331$ |
| **$0.80$ (Primary)** | **$212$** | **$665$** | **$5.17\%$** | **$5.12\%$** | **$36$** | **$731$** |
| $0.85$ | $177$ | $408$ | $3.17\%$ | $3.14\%$ | $17$ | $328$ |
| $0.90$ | $99$ | $222$ | $1.73\%$ | $1.71\%$ | $5$ | $148$ |
| $0.95$ | $58$ | $129$ | $1.00\%$ | $0.99\%$ | $4$ | $84$ |

**Key Findings at Primary Threshold ($J = 0.80$):**
- **Near-Duplicate Modification is Relatively Rare Compared to Exact Copying:** Only **$665$ distinct skills ($5.17\%$ of non-stub skills)** belong to one of the **$212$ near-duplicate clusters** ($731$ clone pairs). Of these $665$ skills, $146$ are *also* reused verbatim in multiple repositories, while $519$ ($3.99\%$ of all skills) appear as single-repo modified clones.
- **Cluster Structure:** Most near-duplicate clusters are small pairs or triplets ($145$ clusters of size 2, $33$ of size 3), with a maximum cluster size of $36$ (template-generated skill variants). Lowering the threshold to $J = 0.75$ triggers single-linkage chaining across shared boilerplate templates (inflating the largest component to $374$), validating $J = 0.80$ as the sharpest elbow point.

---

## 4. Conclusion for RQ2
When developers reuse AI agent skills across GitHub, **they overwhelmingly copy skills verbatim without modification ($56.4\%$ of all file occurrences; $22.0\%$ of distinct skills)** rather than forking and tweaking the text ($5.2\%$ of distinct skills in near-duplicate clusters at $J \ge 0.80$). Conversely, among distinct `file_sha` artifacts, **$74.1\%$ ($9,626 / 12,999$)** are genuinely unique single-repository skills with neither exact multi-repo copies nor near-duplicate clones.
