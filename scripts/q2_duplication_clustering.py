"""RQ2 sample analysis: exact reuse and verified near-duplicate candidates.

Builds on Rahul's 72f0ff1 MinHash/LSH approach and Anna's representative-per-SHA
cohort. Unlike the initial implementation, final edges use exact shingle Jaccard,
all report numbers are computed, and unknown fork metadata is never imputed.
Run from any directory: py scripts/q2_duplication_clustering.py
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import html
from itertools import combinations
import json
from pathlib import Path
import random
import re
import sqlite3
import time
from urllib.parse import quote
import zlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.75, 0.80, 0.85, 0.90, 0.95)
SOURCE = "https://github.com/giuseppedestefanis/gitskills-sample"


def shingles(text):
    """Lowercase, whitespace-normalized three-word phrases; no semantic claims."""
    words = text.lower().split()
    return frozenset(" ".join(words[i:i + 3]) for i in range(len(words) - 2))


def jaccard(left, right):
    if not left or not right:
        return 0.0
    common = len(left & right)
    return common / (len(left) + len(right) - common)


def symlink_like(text):
    body = re.sub(r"\A---\s*\r?\n.*?\r?\n---(?:\r?\n|$)", "", text,
                  count=1, flags=re.S).strip()
    return bool("\n" not in body and len(body) < 200 and re.search(r"[/\\]|\.md$", body))


def load_data(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {path}. See README.md dataset setup.")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as con:
        invalid = con.execute("""
            SELECT COUNT(*) FROM (
                SELECT file_sha FROM artifacts WHERE file_sha IS NOT NULL
                GROUP BY file_sha
                HAVING SUM(CASE WHEN dedup_primary = 1 THEN 1 ELSE 0 END) != 1
            )
        """).fetchone()[0]
        if invalid:
            raise ValueError(f"{invalid} content groups lack exactly one representative")
        occ = pd.read_sql_query("""
            SELECT a.file_sha, a.repo_full_name, a.path, r.owner, r.is_fork
            FROM artifacts a LEFT JOIN repos r ON a.repo_full_name = r.full_name
        """, con)
        reps = pd.read_sql_query("""
            SELECT file_sha, name, filename, repo_full_name, path, body_chars, content
            FROM artifacts WHERE dedup_primary = 1 AND file_sha IS NOT NULL
            ORDER BY file_sha
        """, con)
    usable = reps.content.map(lambda s: isinstance(s, str) and bool(s.strip()))
    usable &= pd.to_numeric(reps.body_chars, errors="coerce").fillna(0) > 0
    skills = reps.loc[usable].copy().reset_index(drop=True)
    if skills.empty:
        raise ValueError("No usable representative texts")
    if skills.file_sha.duplicated().any():
        raise ValueError("Duplicate representatives")
    skills["symlink_like"] = skills.content.map(symlink_like)
    skills["eligible"] = (skills.body_chars >= 100) & skills.content.map(lambda t: len(t.split()) >= 3)
    skills["strict"] = skills.eligible & ~skills.symlink_like & (skills.filename == "SKILL.md")
    memberships = {}
    known = occ[occ.file_sha.notna()]
    for sha, frame in known.groupby("file_sha", sort=True):
        nonfork = frame[frame.is_fork == 0]
        clean = lambda col: frozenset(str(x).casefold() for x in col.dropna() if str(x).strip())
        memberships[sha] = {
            "repos_all": clean(frame.repo_full_name), "owners_all": clean(frame.owner),
            "repos_non_fork": clean(nonfork.repo_full_name),
            "owners_non_fork": clean(nonfork.owner),
        }
    for field, member in [("repo_count_all", "repos_all"), ("owner_count_all", "owners_all"),
                          ("repo_count_non_fork", "repos_non_fork"),
                          ("owner_count_non_fork", "owners_non_fork")]:
        skills[field] = [len(memberships[s][member]) for s in skills.file_sha]
    with path.open("rb") as database_file:
        database_hash = hashlib.file_digest(database_file, "sha256").hexdigest()
    quality = {
        "artifact_rows": len(occ), "missing_hash_rows": int(occ.file_sha.isna().sum()),
        "distinct_contents": int(known.file_sha.nunique()), "representatives": len(reps),
        "usable_representatives": len(skills), "unusable_representatives": len(reps) - len(skills),
        "near_duplicate_eligible": int(skills.eligible.sum()),
        "strict_eligible": int(skills.strict.sum()),
        "excluded_under_100_chars": int((skills.body_chars < 100).sum()),
        "unknown_fork_occurrences": int(occ.is_fork.isna().sum()),
        "missing_owner_occurrences": int(occ.owner.isna().sum()),
        "database_sha256": database_hash,
    }
    baseline = []
    for label, frame in [("all", known), ("known_non_fork", known[known.is_fork == 0])]:
        n, distinct = len(frame), int(frame.file_sha.nunique())
        repo_pairs = frame.dropna(subset=["repo_full_name"]).drop_duplicates(["file_sha", "repo_full_name"])
        baseline.append({
            "population": label, "file_occurrences": n, "distinct_contents": distinct,
            "redundant_occurrences": n - distinct,
            "redundant_occurrence_pct": 100 * (n - distinct) / n if n else 0,
            "distinct_content_repository_pairs": len(repo_pairs),
            "extra_content_repository_pairs": len(repo_pairs) - int(repo_pairs.file_sha.nunique()),
        })
    return skills, memberships, pd.DataFrame(baseline), quality


def signatures(texts, seed=42):
    """Rahul's deterministic 128-permutation candidate signatures, in chunks.

    CRC32 collisions and MinHash approximation affect candidate retrieval only;
    exact string-shingle sets decide all reported similarities.
    """
    prime, maxhash = np.uint64((1 << 61) - 1), np.uint64((1 << 32) - 1)
    rng = np.random.RandomState(seed)
    a = rng.randint(1, prime, size=128, dtype=np.uint64)
    b = rng.randint(0, prime, size=128, dtype=np.uint64)
    result = np.full((len(texts), 128), maxhash, dtype=np.uint32)
    counts = np.zeros(len(texts), dtype=int)
    for i, text in enumerate(texts):
        tokens = shingles(text)
        counts[i] = len(tokens)
        values = np.fromiter((zlib.crc32(t.encode("utf-8")) for t in tokens), dtype=np.uint64)
        for start in range(0, len(values), 2048):
            hashed = ((values[start:start + 2048, None] * a + b) % prime) & maxhash
            result[i] = np.minimum(result[i], hashed.min(axis=0).astype(np.uint32))
        if (i + 1) % 2000 == 0:
            print(f"  Signature {i + 1:,}/{len(texts):,}", flush=True)
    return result, counts


def lsh_candidates(sigs, counts, minimum=0.75):
    candidates = set()
    n = len(sigs)
    for band in range(32):
        buckets = defaultdict(list)
        for i, signature in enumerate(sigs[:, band * 4:(band + 1) * 4]):
            buckets[signature.tobytes()].append(i)
        for bucket in buckets.values():
            for u, v in combinations(bucket, 2):
                # A necessary size bound for exact Jaccard, unlike a character-length cutoff.
                if min(counts[u], counts[v]) >= minimum * max(counts[u], counts[v]):
                    candidates.add(u * n + v)
    return candidates


def crosses(left, right):
    return bool(left and right and len(left | right) > 1)


PAIR_COLUMNS = ["file_sha_1", "file_sha_2", "jaccard_exact", "jaccard_est",
                "cross_repo_all", "cross_repo_non_fork", "cross_owner_all", "cross_owner_non_fork"]


def verify_candidates(skills, members, sigs, candidates):
    texts = skills.content.tolist()
    hashes = skills.file_sha.tolist()
    n = len(skills)

    @lru_cache(maxsize=128)
    def tokens(i):
        return shingles(texts[i])

    rows = []
    for index, code in enumerate(sorted(candidates)):
        u, v = divmod(code, n)
        score = jaccard(tokens(u), tokens(v))
        if score >= min(THRESHOLDS):
            lm, rm = members[hashes[u]], members[hashes[v]]
            rows.append([hashes[u], hashes[v], score, float(np.mean(sigs[u] == sigs[v])),
                         crosses(lm["repos_all"], rm["repos_all"]),
                         crosses(lm["repos_non_fork"], rm["repos_non_fork"]),
                         crosses(lm["owners_all"], rm["owners_all"]),
                         crosses(lm["owners_non_fork"], rm["owners_non_fork"])])
        if (index + 1) % 20000 == 0:
            print(f"  Verified {index + 1:,}/{len(candidates):,} candidates", flush=True)
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def cluster_labels(hashes, edges):
    """Connected components, not an assertion every pair in a cluster passes."""
    parent = {sha: sha for sha in hashes}

    def find(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for left, right in edges:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for sha in hashes:
        groups[find(sha)].append(sha)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), min(g)))
    return {sha: (i, len(group)) for i, group in enumerate(ordered, 1) for sha in group}


def summarize(skills, pairs, primary=0.8):
    sweep = []
    for population, mask in [("eligible", skills.eligible), ("strict", skills.strict)]:
        hashes = set(skills.loc[mask, "file_sha"])
        for threshold in THRESHOLDS:
            keep = pairs[(pairs.jaccard_exact >= threshold) & pairs.file_sha_1.isin(hashes)
                         & pairs.file_sha_2.isin(hashes)]
            labels = cluster_labels(sorted(hashes), keep[["file_sha_1", "file_sha_2"]].itertuples(index=False, name=None))
            sizes = Counter(i for i, size in labels.values() if size > 1)
            cross = keep.loc[keep.cross_repo_all.astype(bool)]
            cross_hashes = set(cross.file_sha_1) | set(cross.file_sha_2)
            sweep.append({"population": population, "jaccard_threshold": threshold,
                          "skills_assessed": len(hashes), "near_duplicate_pairs": len(keep),
                          "near_duplicate_clusters": len(sizes),
                          "skills_in_near_duplicate_clusters": sum(sizes.values()),
                          "max_cluster_size": max((size for _, size in labels.values()), default=0),
                          "cross_repo_pairs": len(cross), "cross_repo_near_duplicate_skills": len(cross_hashes),
                          "cross_repo_near_duplicate_pct": 100 * len(cross_hashes) / len(hashes) if hashes else 0})
    primary_pairs = pairs[pairs.jaccard_exact >= primary]
    labels = cluster_labels(skills.loc[skills.eligible, "file_sha"],
                            primary_pairs[["file_sha_1", "file_sha_2"]].itertuples(index=False, name=None))
    output = skills.drop(columns=["content"]).copy()
    output["cluster_id"] = [labels.get(s, (None, 0))[0] for s in skills.file_sha]
    output["cluster_size"] = [labels.get(s, (None, 0))[1] for s in skills.file_sha]
    categories = []
    for scope, flag, countcol in [("all", "cross_repo_all", "repo_count_all"),
                                  ("known_non_fork", "cross_repo_non_fork", "repo_count_non_fork")]:
        cross = primary_pairs.loc[primary_pairs[flag].astype(bool)]
        near = set(cross.file_sha_1) | set(cross.file_sha_2)
        output[f"cross_repo_near_duplicate_{scope}"] = output.file_sha.isin(near)
        # Disjoint categories on one explicit denominator, including unassessed texts.
        category = np.select(
            [output[countcol] == 0, output[countcol] > 1, output.file_sha.isin(near), ~output.eligible],
            ["No repository in scope", "Exact reuse across repositories",
             "Near-duplicate match only", "Near duplication not assessed"],
            default="No cross-repository match detected")
        output[f"category_{scope}"] = category
        for name, count in sorted(Counter(category).items()):
            categories.append({"scope": scope, "category": name, "skills": count,
                               "denominator": len(output), "pct": 100 * count / len(output)})
    return output, pd.DataFrame(sweep), pd.DataFrame(categories)


def retrieval_audit(skills, pairs, candidates, seed, primary, anchor_count=16):
    """Exhaustive comparisons for a small stated audit, not population recall."""
    n = len(skills)
    rng = random.Random(seed)
    endpoints = sorted(set(pairs.loc[pairs.jaccard_exact >= primary, "file_sha_1"]) |
                       set(pairs.loc[pairs.jaccard_exact >= primary, "file_sha_2"]))
    lookup = {s: i for i, s in enumerate(skills.file_sha)}
    positive = rng.sample(endpoints, min(anchor_count // 2, len(endpoints)))
    anchors = {lookup[s] for s in positive}
    remaining = [i for i in range(n) if i not in anchors]
    anchors.update(rng.sample(remaining, min(max(0, anchor_count - len(anchors)), len(remaining))))
    anchor_sets = {i: shingles(skills.iloc[i].content) for i in sorted(anchors)}
    found = {}
    comparisons = 0
    for v, text in enumerate(skills.content):
        right = shingles(text)
        for u, left in anchor_sets.items():
            if u == v or (v in anchors and u > v):
                continue
            comparisons += 1
            if min(len(left), len(right)) < primary * max(len(left), len(right)):
                continue
            score = jaccard(left, right)
            if score >= primary:
                a, b = sorted((u, v))
                found[a * n + b] = score
    missed = sorted(set(found) - candidates)
    return {"anchor_count": len(anchors), "positive_enriched_anchor_count": len(positive),
            "comparisons": comparisons, "threshold": primary, "exact_matches": len(found),
            "retrieved_matches": len(found) - len(missed), "missed_matches": len(missed),
            "observed_retrieval_fraction": (len(found) - len(missed)) / len(found) if found else None,
            "scope": "Deterministic mixed random/positive-enriched anchors versus all eligible skills; not a population recall estimate",
            "missed_pairs": [[skills.iloc[c // n].file_sha, skills.iloc[c % n].file_sha] for c in missed]}


def write_validation(skills, pairs, result_dir, review_path, primary, seed):
    candidates = pairs.loc[(pairs.jaccard_exact >= primary) & pairs.cross_repo_all.astype(bool)]
    sample = candidates.sample(n=min(50, len(candidates)), random_state=seed).sort_values(["file_sha_1", "file_sha_2"]).copy()
    columns = ["rater1_is_clone", "rater2_is_clone", "review_notes"]
    for col in columns:
        sample[col] = ""
    path = result_dir / "validation_sample_q2_duplicates.csv"
    if path.is_file():
        previous = pd.read_csv(path, keep_default_na=False)
        keys = ["file_sha_1", "file_sha_2"]
        for row in previous.to_dict("records"):
            match = (sample[keys[0]] == row.get(keys[0])) & (sample[keys[1]] == row.get(keys[1]))
            for col in columns:
                sample.loc[match, col] = row.get(col, "")
        # Preserve earlier labeled rows that are no longer in this sample in a separate archive.
        labeled = previous[[c for c in columns if c in previous]].apply(
            lambda col: col.astype(str).str.strip().ne("")).any(axis=1)
        selected = set(zip(sample.file_sha_1, sample.file_sha_2))
        archived = previous.loc[labeled & pd.Series([(a, b) not in selected for a, b in zip(previous.file_sha_1, previous.file_sha_2)])]
        if not archived.empty:
            archive_path = result_dir / "q2_previous_review_labels.csv"
            if archive_path.exists():
                archived = pd.concat([pd.read_csv(archive_path, keep_default_na=False), archived]).drop_duplicates(keys, keep="last")
            archived.to_csv(archive_path, index=False)
    sample.to_csv(path, index=False, float_format="%.8f")
    texts = skills.set_index("file_sha")
    sections = []
    for i, row in enumerate(sample.to_dict("records"), 1):
        panels = []
        for key in ["file_sha_1", "file_sha_2"]:
            skill = texts.loc[row[key]]
            link = "https://github.com/" + quote(skill.repo_full_name, safe="/") + "/blob/HEAD/" + quote(skill.path, safe="/")
            panels.append(f'<article><h3>{html.escape(row[key])}</h3><a href="{html.escape(link)}">Representative location (live)</a>'
                          f'<pre>{html.escape(skill.content)}</pre></article>')
        sections.append(f'<section><h2>Pair {i} | exact Jaccard {row["jaccard_exact"]:.4f}</h2><div class="pair">' + "".join(panels) + "</div></section>")
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>RQ2 review</title>'
                          '<style>body{font:16px system-ui;margin:30px;background:#f3f5f8;color:#152238}'
                          '.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}article{background:white;padding:16px;min-width:0}'
                          'pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}h3{overflow-wrap:anywhere;font-size:13px}'
                          'section{margin-bottom:40px}@media(max-width:800px){.pair{grid-template-columns:1fr}}</style>'
                          '<h1>RQ2: manual review of 50 candidate pairs</h1><p>Snapshot texts, escaped for display. '
                          'Rate independently in validation_sample_q2_duplicates.csv: yes / no / uncertain. '
                          'Yes = substantially shared task instructions, including formatting-only variants; '
                          'no = shared generic template only or different task. This does not prove copying. '
                          'Live repository links may differ from the snapshot. Labels are not saved by this page.</p>'
                          + "".join(sections) + '</html>', encoding="utf-8")
    return validation_metrics(sample)


def validation_metrics(frame):
    a = frame.rater1_is_clone.fillna("").astype(str).str.strip().str.lower()
    b = frame.rater2_is_clone.fillna("").astype(str).str.strip().str.lower()
    allowed = {"", "yes", "no", "uncertain"}
    invalid = set(a) | set(b)
    if invalid - allowed:
        raise ValueError(f"Unexpected reviewer labels: {invalid - allowed}")
    complete = a.isin(["yes", "no"]) & b.isin(["yes", "no"])
    n = int(complete.sum())
    result = {"sample_pairs": len(frame), "rater1_labeled": int(a.ne("").sum()),
              "rater2_labeled": int(b.ne("").sum()), "paired_binary_labels": n,
              "status": "complete" if len(frame) and n == len(frame) else "pending",
              "agreement": None, "cohens_kappa": None,
              "rater1_yes_fraction": None, "rater2_yes_fraction": None}
    if n:
        ac, bc = a[complete], b[complete]
        observed = float((ac == bc).mean())
        expected = sum(float((ac == label).mean() * (bc == label).mean()) for label in ["yes", "no"])
        result.update(agreement=observed, cohens_kappa=(observed - expected) / (1 - expected) if expected < 1 else None,
                      rater1_yes_fraction=float((ac == "yes").mean()), rater2_yes_fraction=float((bc == "yes").mean()))
    return result


def make_figure(categories, sweep, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frame = categories[categories.scope == "all"].copy()
    order = ["Exact reuse across repositories", "Near-duplicate match only", "No cross-repository match detected",
             "Near duplication not assessed", "No repository in scope"]
    frame = frame.set_index("category").reindex([s for s in order if s in set(frame.category)]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    colors = ["#305B91", "#D78332", "#8095AC", "#BFC7D0", "#DDDDDD"]
    bars = axes[0].barh(frame.category, frame.pct, color=colors[:len(frame)])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("Share of usable distinct contents (%)")
    axes[0].set_title("A. Disjoint categories, all repositories", loc="left")
    for bar, (_, row) in zip(bars, frame.iterrows()):
        axes[0].text(row.pct + 0.8, bar.get_y() + bar.get_height() / 2,
                     f"{row.pct:.1f}% ({row.skills:,})", va="center", fontsize=9)
    for population, color in [("eligible", "#305B91"), ("strict", "#D78332")]:
        data = sweep[sweep.population == population]
        axes[1].plot(data.jaccard_threshold, data.cross_repo_near_duplicate_pct,
                     "o-", color=color, label=f"{population} (n={int(data.iloc[0].skills_assessed):,})")
    axes[1].set(xlabel="Exact 3-word-shingle Jaccard threshold",
                ylabel="Skills with cross-repository match (%)",
                title="B. Sensitivity among assessed contents")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.2)
    fig.suptitle("RQ2: exact reuse and detected near-duplicates | GitSkills sample", fontsize=14)
    fig.text(0.02, 0.01, "Near-duplicate membership overlaps exact reuse; panel A gives exact reuse priority. Unmatched does not mean original.", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target.with_suffix(".png"), dpi=180)
    fig.savefig(target.with_suffix(".svg"))
    plt.close(fig)


def write_findings(summary, categories, sweep, path):
    q, reuse, audit = summary["data_quality"], summary["reuse"], summary["retrieval_audit"]
    base = summary["exact_baselines"][0]
    primary = sweep[(sweep.population == "eligible") & (sweep.jaccard_threshold == summary["primary_threshold"])].iloc[0]
    lines = ["# RQ2: exact reuse and near-duplicate skills", "",
             f"**Status: sample-data pipeline completed; human validation {summary['manual_validation']['status']}.**", "",
             "## Data and method", "",
             f"Source: [GitSkills sample]({SOURCE}). Database SHA-256: `{q['database_sha256']}`.",
             f"There are {q['artifact_rows']:,} occurrences and {q['distinct_contents']:,} distinct contents. "
             f"Following the baseline RQ1 cohort, {q['usable_representatives']:,} have usable text and positive body length; "
             f"{q['unusable_representatives']:,} representative(s) are excluded. "
             f"Near-duplicate detection assesses {q['near_duplicate_eligible']:,} contents with at least 100 body characters and three words. "
             f"The strict check uses exact filename SKILL.md and excludes symlink-like bodies ({q['strict_eligible']:,} contents).", "",
             "Exact reuse groups byte-identical file_sha values. All-repository counts are primary, matching Anna's RQ1; "
             "known-non-fork counts and known owner counts are secondary. Unknown fork or owner metadata is reported, "
             "never replaced by all-repository counts or an invented owner.", "",
             "Candidates use Rahul's 128-permutation MinHash and 32 bands of four rows, seed 42. "
             "Final edges use exact set Jaccard over lowercase whitespace-normalized three-word shingles of the full file, "
             "including front matter. A shingle-count size bound filters impossible matches. "
             "No MinHash-estimate cutoff or character-length cutoff decides final similarity. "
             "Connected components group verified edges; not every pair in a component necessarily passes the threshold.", "",
             "## Computed results", "",
             f"- Redundant file occurrences beyond one per hash: **{base['redundant_occurrences']:,}/{base['file_occurrences']:,} "
             f"({base['redundant_occurrence_pct']:.2f}%)**. This includes repeated paths within a repository and is not a count of developer copying actions.",
             f"- Usable distinct contents in multiple repositories: **{reuse['multi_repo_all']:,}/{q['usable_representatives']:,} "
             f"({100 * reuse['multi_repo_all'] / q['usable_representatives']:.2f}%)**.",
             f"- Usable contents in multiple known non-fork repositories: **{reuse['multi_repo_non_fork']:,}**; "
             f"in multiple known owners: **{reuse['multi_owner_all']:,}**.",
             f"- At exact Jaccard >= {summary['primary_threshold']:.2f}: **{int(primary.near_duplicate_pairs):,} verified pairs**, "
             f"**{int(primary.near_duplicate_clusters):,} non-singleton clusters**, "
             f"**{int(primary.skills_in_near_duplicate_clusters):,} member contents**.",
             f"- Of those pairs, **{int(primary.cross_repo_pairs):,}** span distinct repositories, involving "
             f"**{int(primary.cross_repo_near_duplicate_skills):,}/{int(primary.skills_assessed):,} "
             f"({primary.cross_repo_near_duplicate_pct:.2f}%)** assessed contents. Near-duplicate membership may overlap exact reuse.", "",
             "### Disjoint categories (all usable contents, all repositories)", "",
             "| Category | Contents | Share |", "| --- | ---: | ---: |"]
    for row in categories[categories.scope == "all"].itertuples():
        lines.append(f"| {row.category} | {row.skills:,} | {row.pct:.2f}% |")
    lines += ["", "### Threshold sensitivity", "", "| Population | Threshold | Assessed | Cross-repo near-duplicate contents | Share |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for row in sweep.itertuples():
        lines.append(f"| {row.population} | {row.jaccard_threshold:.2f} | {row.skills_assessed:,} | {row.cross_repo_near_duplicate_skills:,} | {row.cross_repo_near_duplicate_pct:.2f}% |")
    lines += ["", "## Validation and interpretation", "",
              f"A retrieval audit compares {audit['anchor_count']} mixed random/positive-enriched anchor skills against all eligible skills "
              f"({audit['comparisons']:,} comparisons). It found {audit['exact_matches']:,} exact-threshold matches; "
              f"LSH retrieved {audit['retrieved_matches']:,}, missing {audit['missed_matches']:,}. "
              "This is a limited retrieval check, not population recall or human precision.", "",
              f"Human review status: **{summary['manual_validation']['status']}**; "
              f"{summary['manual_validation']['paired_binary_labels']}/{summary['manual_validation']['sample_pairs']} pairs have two binary ratings. "
              "Use the CSV and ignored data/q2_manual_review.html. Reruns preserve labels. "
              "Agreement and Cohen's kappa are calculated only from real paired yes/no ratings and saved in q2_summary.json.", "",
              "The sample is selected by content hash. Exact-content occurrence groups are complete, but a similar, "
              "different-hash version may be absent. LSH can miss pairs; templates can create false positives. "
              "These are descriptive sample results, not estimates of copying intent, provenance or full-ecosystem originality. "
              "Do not interpret no match as original, or infer which repository copied which. "
              "Unknown metadata and unassessed short texts remain explicit. Cluster chaining and front-matter/template similarity "
              "need manual review. No independent-file binomial significance claim is made for clustered occurrences.", "",
              "## Contribution and reproducibility", "",
              "Uses Anna's RQ1 representative cohort, adapts Rahul's initial MinHash/LSH approach (commit 72f0ff1), "
              "and includes threshold, strict-cohort and two-rater checks discussed in Anshuman's evaluation guide. "
              "This version adds exact verification, cross-repository evidence, consistent missing-metadata handling, "
              "computed reporting, repeatable tests and review artifacts.", "",
              "Run `py scripts/q2_duplication_clustering.py` and `py -m unittest discover -s tests -p test_q2*.py`. "
              "The sample run does not require RQ3 or changes to RQ1. See docs/RQ2.md for details.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def refresh_validation(output_root):
    """Refresh real reviewer metrics without recomputing the similarity search."""
    folder = output_root / "results"
    path = folder / "q2_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    frame = pd.read_csv(folder / "validation_sample_q2_duplicates.csv", keep_default_na=False)
    summary["manual_validation"] = validation_metrics(frame)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_findings(summary, pd.read_csv(folder / "q2_duplication_categories.csv"),
                   pd.read_csv(folder / "q2_threshold_sensitivity.csv"), folder / "q2_findings.md")
    print(json.dumps(summary["manual_validation"], indent=2))


def run(database, output_root=ROOT, seed=42, primary=0.8):
    start = time.perf_counter()
    result_dir, figure_dir = output_root / "results", output_root / "figures"
    result_dir.mkdir(parents=True, exist_ok=True)
    print("Loading and validating sample...", flush=True)
    skills, members, baseline, quality = load_data(database)
    eligible = skills[skills.eligible].reset_index(drop=True)
    print(f"Building signatures for {len(eligible):,} eligible contents...", flush=True)
    sigs, counts = signatures(eligible.content.tolist(), seed)
    candidates = lsh_candidates(sigs, counts)
    print(f"Exactly verifying {len(candidates):,} LSH candidates...", flush=True)
    pairs = verify_candidates(eligible, members, sigs, candidates)
    clusters, sweep, categories = summarize(skills, pairs, primary)
    print("Auditing candidate retrieval and preparing review...", flush=True)
    audit = retrieval_audit(eligible, pairs, candidates, seed, primary)
    review = write_validation(skills, pairs, result_dir, output_root / "data" / "q2_manual_review.html", primary, seed)
    for frame, name in [(baseline, "q2_exact_baseline.csv"), (pairs, "q2_near_duplicate_pairs.csv"),
                         (clusters, "q2_near_duplicate_clusters.csv"), (sweep, "q2_threshold_sensitivity.csv"),
                         (categories, "q2_duplication_categories.csv")]:
        frame.to_csv(result_dir / name, index=False, float_format="%.8f")
    summary = {"source": SOURCE, "seed": seed, "primary_threshold": primary,
               "thresholds": list(THRESHOLDS), "signature_permutations": 128,
               "lsh_bands": 32, "lsh_rows_per_band": 4, "candidate_pairs": len(candidates),
               "data_quality": quality, "exact_baselines": baseline.to_dict("records"),
               "reuse": {"multi_repo_all": int((skills.repo_count_all > 1).sum()),
                         "multi_repo_non_fork": int((skills.repo_count_non_fork > 1).sum()),
                         "multi_owner_all": int((skills.owner_count_all > 1).sum())},
               "retrieval_audit": audit, "manual_validation": review,
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (result_dir / "q2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_findings(summary, categories, sweep, result_dir / "q2_findings.md")
    make_figure(categories, sweep, figure_dir / "q2_duplication_breakdown")
    print(f"Done in {time.perf_counter() - start:.1f}s. Review {result_dir / 'q2_findings.md'}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ROOT / "data" / "agent_skills_sample.db")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--review-only", action="store_true", help="Refresh metrics after entering real reviewer labels")
    args = parser.parse_args()
    if args.review_only:
        refresh_validation(args.output_root.resolve())
    else:
        run(args.database, args.output_root.resolve())
