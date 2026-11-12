"""Regression tests for RQ2 data handling, exact verification and reporting."""
import contextlib
from contextlib import closing
import hashlib
import importlib.util
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location("q2", Path(__file__).resolve().parents[1] / "scripts" / "q2_duplication_clustering.py")
q2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q2)


def fixture(path):
    base = " ".join(f"word{i}" for i in range(90)) + " <script>alert('text')</script>"
    texts = [base, base + " extra instruction", "unrelated short task instructions",
             " ".join(f"other{i}" for i in range(100)), "bad"]
    hashes = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    with closing(sqlite3.connect(path)) as con, con:
        con.executescript("""
            CREATE TABLE artifacts(file_sha TEXT, name TEXT, filename TEXT,
                repo_full_name TEXT, path TEXT, body_chars INTEGER, content TEXT, dedup_primary INTEGER);
            CREATE TABLE repos(full_name TEXT PRIMARY KEY, owner TEXT, is_fork INTEGER);
            INSERT INTO repos VALUES ('alice/one', 'alice', 0), ('alice/fork', 'alice', 1), ('bob/two', 'bob', 0);
        """)
        rows = [(hashes[0], "base", "SKILL.md", "alice/one", "SKILL.md", len(base), base, 1),
                (hashes[0], None, "SKILL.md", "alice/one", "nested/SKILL.md", None, None, 0),
                (hashes[0], None, "SKILL.md", "alice/fork", "SKILL.md", None, None, 0),
                (hashes[1], "variant", "SKILL.md", "bob/two", "SKILL.md", len(texts[1]), texts[1], 1),
                (hashes[2], "short", "SKILL.md", "alice/one", "short/SKILL.md", 35, texts[2], 1),
                (hashes[3], "unknown", "skill.md", "unknown/one", "SKILL.md", len(texts[3]), texts[3], 1),
                (hashes[3], None, "skill.md", "unknown/two", "SKILL.md", None, None, 0),
                (hashes[4], "bad", "SKILL.md", "alice/one", "bad/SKILL.md", 0, texts[4], 1)]
        con.executemany("INSERT INTO artifacts VALUES (?,?,?,?,?,?,?,?)", rows)
    return hashes


class Q2Tests(unittest.TestCase):
    def test_exact_shingles_and_empty_text(self):
        self.assertEqual(q2.jaccard(q2.shingles("A B C D"), q2.shingles("a\n b c\tD")), 1)
        self.assertEqual(q2.jaccard(q2.shingles("one two"), q2.shingles("one two")), 0)
        self.assertAlmostEqual(q2.jaccard({1, 2, 3}, {2, 3, 4}), .5)

    def test_cross_repository_requires_both_sides(self):
        self.assertFalse(q2.crosses(set(), {"a", "b"}))
        self.assertFalse(q2.crosses({"a"}, {"a"}))
        self.assertTrue(q2.crosses({"a", "b"}, {"a"}))

    def test_cluster_chaining_is_explicit(self):
        labels = q2.cluster_labels(["a", "b", "c", "d"], [("a", "b"), ("b", "c")])
        self.assertEqual(labels["a"], labels["c"])
        self.assertEqual(labels["a"][1], 3)
        self.assertEqual(labels["d"][1], 1)

    def test_missing_database_is_not_created(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "missing.db"
            with self.assertRaises(FileNotFoundError):
                q2.load_data(path)
            self.assertFalse(path.exists())

    def test_missing_metadata_is_not_replaced_by_all_repo_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.db"
            hashes = fixture(path)
            skills, _, baseline, quality = q2.load_data(path)
            frame = skills.set_index("file_sha")
            self.assertEqual(frame.loc[hashes[0], "repo_count_all"], 2)
            self.assertEqual(frame.loc[hashes[0], "repo_count_non_fork"], 1)
            self.assertEqual(frame.loc[hashes[3], "repo_count_all"], 2)
            self.assertEqual(frame.loc[hashes[3], "repo_count_non_fork"], 0)
            self.assertEqual(frame.loc[hashes[3], "owner_count_all"], 0)
            self.assertEqual(quality["unknown_fork_occurrences"], 2)
            self.assertEqual(quality["unusable_representatives"], 1)
            self.assertEqual(baseline.iloc[0].redundant_occurrences, 3)
            self.assertEqual(baseline.iloc[0].extra_content_repository_pairs, 2)

    def test_invalid_representative_invariant_stops_analysis(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.db"
            fixture(path)
            with closing(sqlite3.connect(path)) as con, con:
                con.execute("UPDATE artifacts SET dedup_primary = 0")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                q2.load_data(path)

    def test_estimated_similarity_never_decides_final_match(self):
        skills = pd.DataFrame({"file_sha": ["a", "b", "c"],
                               "content": ["one two three four five six", "ONE TWO THREE FOUR FIVE SIX",
                                           "completely different task with unrelated words"]})
        members = {s: {"repos_all": {s}, "repos_non_fork": {s}, "owners_all": {s}, "owners_non_fork": {s}}
                   for s in skills.file_sha}
        # The genuinely identical normalized pair has a deliberately zero estimate.
        sigs = np.array([[0] * 128, [1] * 128, [0] * 128], dtype=np.uint32)
        pairs = q2.verify_candidates(skills, members, sigs, {1, 2})
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.iloc[0].file_sha_2, "b")
        self.assertEqual(pairs.iloc[0].jaccard_exact, 1)
        self.assertEqual(pairs.iloc[0].jaccard_est, 0)

    def test_validation_does_not_invent_ratings(self):
        empty = pd.DataFrame({"rater1_is_clone": ["", ""], "rater2_is_clone": ["", ""]})
        metrics = q2.validation_metrics(empty)
        self.assertEqual(metrics["status"], "pending")
        self.assertIsNone(metrics["cohens_kappa"])
        rated = pd.DataFrame({"rater1_is_clone": ["yes", "yes", "no", "no"],
                              "rater2_is_clone": ["yes", "no", "yes", "no"]})
        self.assertEqual(q2.validation_metrics(rated)["cohens_kappa"], 0)

    def test_full_run_repeats_preserves_labels_and_escapes_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hashes = fixture(root / "sample.db")
            with contextlib.redirect_stdout(io.StringIO()):
                result = q2.run(root / "sample.db", root)
            categories = pd.read_csv(root / "results/q2_duplication_categories.csv")
            self.assertTrue((categories.groupby("scope").skills.sum() == 4).all())
            review_path = root / "results/validation_sample_q2_duplicates.csv"
            ratings = pd.read_csv(review_path, keep_default_na=False)
            self.assertEqual(len(ratings), 1)
            ratings.loc[0, "rater1_is_clone"] = "yes"
            ratings.to_csv(review_path, index=False)
            before = (root / "results/q2_near_duplicate_pairs.csv").read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                second = q2.run(root / "sample.db", root)
            self.assertEqual(before, (root / "results/q2_near_duplicate_pairs.csv").read_bytes())
            self.assertEqual(second["manual_validation"]["rater1_labeled"], 1)
            self.assertEqual(second["manual_validation"]["rater2_labeled"], 0)
            self.assertEqual(result["retrieval_audit"]["missed_matches"], 0)
            html = (root / "data/q2_manual_review.html").read_text(encoding="utf-8")
            self.assertNotIn("<script>", html)
            self.assertIn("&lt;script&gt;", html)
            clusters = pd.read_csv(root / "results/q2_near_duplicate_clusters.csv")
            short = clusters[clusters.file_sha == hashes[2]].iloc[0]
            self.assertEqual(short.category_all, "Near duplication not assessed")

    def test_no_detected_pairs_or_eligible_texts(self):
        skills = pd.DataFrame({"file_sha": ["a"], "eligible": [False], "strict": [False],
                               "repo_count_all": [1], "repo_count_non_fork": [0], "content": ["short"]})
        pairs = pd.DataFrame(columns=q2.PAIR_COLUMNS)
        _, sweep, categories = q2.summarize(skills, pairs)
        self.assertTrue((sweep.near_duplicate_pairs == 0).all())
        self.assertEqual(categories[categories.scope == "all"].iloc[0].category, "Near duplication not assessed")


if __name__ == "__main__":
    unittest.main()
