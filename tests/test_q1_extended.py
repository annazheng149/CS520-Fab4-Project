"""Regression tests for RQ1 extended analysis (scripts/q1_extended_analysis.py)."""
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

SPEC = importlib.util.spec_from_file_location(
    "q1_ext",
    Path(__file__).resolve().parents[1] / "scripts" / "q1_extended_analysis.py",
)
q1_ext = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q1_ext)


def _sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def build_fixture_db(path):
    """Create a lightweight SQLite fixture covering All vs Strict, stars, and reuse."""
    repos = [
        ("alice/rep_low", "alice", 1, 0, "2025-10-01T00:00:00Z"),
        ("bob/high_star", "bob", 5000, 0, "2024-01-01T00:00:00Z"),
        ("carol/mid_star", "carol", 200, 0, "2025-01-15T00:00:00Z"),
        ("dave/fork_repo", "dave", 10, 1, "2025-06-01T00:00:00Z"),
        ("eve/solo", "eve", 50, 0, "2026-02-01T00:00:00Z"),
        ("frank/solo", "frank", 5, 0, "2026-04-01T00:00:00Z"),
        ("grace/solo", "grace", 120, 0, "2025-09-01T00:00:00Z"),
        ("heidi/solo", "heidi", 0, 0, "2026-05-01T00:00:00Z"),
    ]

    # Build 12 distinct representative skills:
    # - 9 strict skills with varying length, front matter, siblings, and reuse
    # - 1 stub (< 100 chars)
    # - 1 symlink-like body
    # - 1 non-standard filename (skill.md)
    # Plus 1 unusable skill (body_chars = 0) that must be excluded everywhere
    long_body = lambda tag, n: f"---\nname: {tag}\ndescription: Detailed instructions for {tag}.\n---\n" + (f"Step for {tag}. " * n)
    plain_body = lambda tag, n: f"# {tag}\n" + (f"Instruction line for {tag}. " * n)

    skills_spec = [
        # (name, filename, primary_repo, path, body_chars, fm_valid, desc, sib_cnt, content, extra_repos)
        ("s0", "SKILL.md", "alice/rep_low", "s0/SKILL.md", 180, 1, "Desc zero", 0, long_body("s0", 12), ["bob/high_star", "carol/mid_star", "dave/fork_repo"]),
        ("s1", "SKILL.md", "eve/solo", "s1/SKILL.md", 320, 1, "Desc one long", 2, long_body("s1", 20), ["bob/high_star", "carol/mid_star"]),
        ("s2", "SKILL.md", "frank/solo", "s2/SKILL.md", 550, 1, "Desc two", 1, long_body("s2", 35), ["carol/mid_star"]),
        ("s3", "SKILL.md", "grace/solo", "s3/SKILL.md", 900, 1, "Desc three", 3, long_body("s3", 55), ["bob/high_star"]),
        ("s4", "SKILL.md", "heidi/solo", "s4/SKILL.md", 1200, 0, None, 0, plain_body("s4", 60), []),
        ("s5", "SKILL.md", "alice/rep_low", "s5/SKILL.md", 260, 0, None, 4, plain_body("s5", 16), []),
        ("s6", "SKILL.md", "eve/solo", "s6/SKILL.md", 420, 1, "Desc six", 0, long_body("s6", 26), []),
        ("s7", "SKILL.md", "frank/solo", "s7/SKILL.md", 700, 1, "Desc seven", 1, long_body("s7", 42), []),
        ("s8", "SKILL.md", "grace/solo", "s8/SKILL.md", 1500, 1, "Desc eight", 2, long_body("s8", 90), ["alice/rep_low", "bob/high_star"]),
        # Non-strict usable skills:
        ("stub_skill", "SKILL.md", "heidi/solo", "stub/SKILL.md", 50, 0, None, 0, "Short stub text only.", []),
        ("symlink_skill", "SKILL.md", "alice/rep_low", "sym/SKILL.md", 120, 0, None, 0, "../shared/other/SKILL.md", []),
        ("legacy_name", "skill.md", "eve/solo", "legacy/skill.md", 400, 1, "Legacy file", 0, long_body("legacy", 24), []),
        # Unusable skill (must be excluded everywhere):
        ("empty_skill", "SKILL.md", "heidi/solo", "empty/SKILL.md", 0, 0, None, 0, "", []),
    ]

    shas = {}
    artifact_rows = []
    sibling_rows = []
    for name, fname, repo, rel_path, bchars, fm_v, desc, sib_cnt, content, extra_repos in skills_spec:
        sha = _sha(f"{name}:{content}")
        shas[name] = sha
        artifact_rows.append(
            (repo, rel_path, fname, sha, content, fm_v, name, desc, bchars, sib_cnt, 1)
        )
        for j in range(sib_cnt):
            sibling_rows.append((repo, rel_path, f"helper_{j}.py", "file"))
        for idx, extra_r in enumerate(extra_repos):
            artifact_rows.append(
                (extra_r, f"copied/{name}_{idx}/{fname}", fname, sha, None, None, None, None, None, None, 0)
            )

    with closing(sqlite3.connect(path)) as con, con:
        con.executescript(
            """
            CREATE TABLE repos (
                full_name TEXT PRIMARY KEY,
                owner TEXT,
                stars INTEGER,
                is_fork INTEGER,
                created_at TEXT
            );
            CREATE TABLE artifacts (
                repo_full_name TEXT NOT NULL,
                path TEXT NOT NULL,
                filename TEXT,
                file_sha TEXT,
                content TEXT,
                frontmatter_valid INTEGER,
                name TEXT,
                description TEXT,
                body_chars INTEGER,
                sibling_count INTEGER,
                dedup_primary INTEGER,
                PRIMARY KEY (repo_full_name, path)
            );
            CREATE TABLE artifact_siblings (
                repo_full_name TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                entry_name TEXT NOT NULL,
                entry_type TEXT,
                PRIMARY KEY (repo_full_name, artifact_path, entry_name)
            );
            """
        )
        con.executemany("INSERT INTO repos VALUES (?, ?, ?, ?, ?)", repos)
        con.executemany(
            "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            artifact_rows,
        )
        con.executemany(
            "INSERT INTO artifact_siblings VALUES (?, ?, ?, ?)",
            sibling_rows,
        )
    return shas


class Q1ExtendedTests(unittest.TestCase):
    def test_missing_database_raises_without_creating_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.db"
            with self.assertRaises(FileNotFoundError):
                q1_ext.load_and_engineer_features(missing)
            self.assertFalse(missing.exists())

    def test_strict_cohort_filtering_stubs_symlinks_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "sample.db"
            shas = build_fixture_db(db)
            df, _ = q1_ext.load_and_engineer_features(db)
            indexed = df.set_index("file_sha")

            # Unusable body_chars == 0 excluded completely -> 12 usable rows
            self.assertEqual(len(df), 12)
            self.assertNotIn(shas["empty_skill"], indexed.index)

            # Strict excludes stub, symlink, and non-SKILL.md -> 9 strict rows
            self.assertEqual(int(df["is_strict"].sum()), 9)
            self.assertEqual(int(indexed.loc[shas["stub_skill"], "is_stub"]), 1)
            self.assertEqual(int(indexed.loc[shas["stub_skill"], "is_strict"]), 0)
            self.assertEqual(int(indexed.loc[shas["symlink_skill"], "looks_like_symlink"]), 1)
            self.assertEqual(int(indexed.loc[shas["symlink_skill"], "is_strict"]), 0)
            self.assertEqual(int(indexed.loc[shas["legacy_name"], "is_strict"]), 0)
            self.assertEqual(int(indexed.loc[shas["s0"], "is_strict"]), 1)

    def test_representative_repo_stars_vs_max_stars(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "sample.db"
            shas = build_fixture_db(db)
            df, _ = q1_ext.load_and_engineer_features(db)
            row = df.set_index("file_sha").loc[shas["s0"]]

            # s0 primary repo is alice/rep_low (1 star), copied to bob/high_star (5000 stars)
            self.assertEqual(float(row["primary_repo_stars"]), 1.0)
            self.assertEqual(float(row["max_stars"]), 5000.0)
            self.assertEqual(int(row["repo_count_all"]), 4)
            self.assertEqual(int(row["repo_count_non_fork"]), 3)
            self.assertEqual(int(row["owner_count"]), 4)
            # Primary repo age is shorter than earliest copied repo age (2025-10-01 vs 2024-01-01)
            self.assertLess(float(row["primary_repo_age_days"]), float(row["earliest_repo_age_days"]))

    def test_nb_glm_convergence_and_irr_output(self):
        rng = np.random.default_rng(42)
        n = 300
        x1 = rng.normal(0.0, 1.0, n)
        x2 = rng.binomial(1, 0.6, n).astype(float)
        mu = np.exp(0.2 + 0.35 * x1 + 0.5 * x2)
        y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu)) + 1.0
        X = pd.DataFrame({"intercept": 1.0, "x1": x1, "x2": x2})

        res = q1_ext.fit_negative_binomial_glm(y, X, alpha=1.0)
        self.assertEqual(list(res["term"]), ["intercept", "x1", "x2"])
        for row in res.itertuples(index=False):
            self.assertTrue(np.isfinite(row.beta))
            self.assertTrue(np.isfinite(row.irr_exp_beta) and row.irr_exp_beta > 0.0)
            self.assertAlmostEqual(row.irr_exp_beta, np.exp(row.beta), places=8)
            self.assertLessEqual(row.irr_ci_95_low, row.irr_exp_beta)
            self.assertLessEqual(row.irr_exp_beta, row.irr_ci_95_high)
            self.assertTrue(0.0 <= row.p_value <= 1.0)
        # Directionality sanity check
        self.assertGreater(float(res.set_index("term").loc["x1", "irr_exp_beta"]), 1.0)
        self.assertGreater(float(res.set_index("term").loc["x2", "irr_exp_beta"]), 1.0)

    def test_benjamini_hochberg_bounds_and_effect_labels(self):
        p_vals = np.array([0.001, 0.01, 0.04, 0.20, 0.80])
        q_vals = q1_ext.benjamini_hochberg(p_vals)
        self.assertTrue(np.all((q_vals >= 0.0) & (q_vals <= 1.0)))
        self.assertTrue(np.all(q_vals >= p_vals - 1e-12))
        self.assertAlmostEqual(q_vals[0], 0.005, places=8)
        self.assertAlmostEqual(q_vals[1], 0.025, places=8)
        self.assertAlmostEqual(q_vals[-1], 0.80, places=8)

        # Romano (2006) rank-biserial thresholds
        self.assertEqual(q1_ext.effect_size_label(0.10, "rb"), "negligible")
        self.assertEqual(q1_ext.effect_size_label(-0.20, "rb"), "small")
        self.assertEqual(q1_ext.effect_size_label(0.40, "rb"), "medium")
        self.assertEqual(q1_ext.effect_size_label(-0.60, "rb"), "large")
        # Cohen (1988) Spearman thresholds
        self.assertEqual(q1_ext.effect_size_label(0.08, "rho"), "negligible")
        self.assertEqual(q1_ext.effect_size_label(-0.25, "rho"), "small")
        self.assertEqual(q1_ext.effect_size_label(0.45, "rho"), "medium")
        self.assertEqual(q1_ext.effect_size_label(0.55, "rho"), "large")

    def test_review_only_cohens_kappa_and_label_preservation(self):
        # Pending when 0 paired labels
        empty = pd.DataFrame({"rater1_agree": ["", ""], "rater2_agree": ["", ""]})
        m_empty = q1_ext.compute_validation_metrics(empty)
        self.assertEqual(m_empty["status"], "pending")
        self.assertEqual(m_empty["paired_binary_labels"], 0)
        self.assertIsNone(m_empty["cohens_kappa"])

        # Chance agreement -> kappa == 0.0
        chance = pd.DataFrame(
            {"rater1_agree": ["yes", "yes", "no", "no"], "rater2_agree": ["yes", "no", "yes", "no"]}
        )
        m_chance = q1_ext.compute_validation_metrics(chance)
        self.assertEqual(m_chance["status"], "complete")
        self.assertAlmostEqual(m_chance["raw_agreement"], 0.5)
        self.assertAlmostEqual(m_chance["cohens_kappa"], 0.0)

        # Perfect non-degenerate agreement -> kappa == 1.0
        perfect = pd.DataFrame(
            {"rater1_agree": ["yes", "yes", "no", "no"], "rater2_agree": ["yes", "yes", "no", "no"]}
        )
        m_perf = q1_ext.compute_validation_metrics(perfect)
        self.assertAlmostEqual(m_perf["raw_agreement"], 1.0)
        self.assertAlmostEqual(m_perf["cohens_kappa"], 1.0)

        # Invalid label raises ValueError
        bad = pd.DataFrame({"rater1_agree": ["maybe"], "rater2_agree": ["yes"]})
        with self.assertRaises(ValueError):
            q1_ext.compute_validation_metrics(bad)

        # Full run -> label rows -> rerun preserves labels -> --review-only computes kappa
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "sample.db"
            build_fixture_db(db)
            with contextlib.redirect_stdout(io.StringIO()):
                first = q1_ext.run(db, root, n_boot=30, seed=42)
            self.assertEqual(first["review"]["status"], "pending")

            val_path = root / "results" / "validation_sample_q1_quality.csv"
            val_df = pd.read_csv(val_path, keep_default_na=False)
            val_df.loc[0, "rater1_agree"] = "yes"
            val_df.loc[0, "rater2_agree"] = "yes"
            val_df.loc[1, "rater1_agree"] = "no"
            val_df.loc[1, "rater2_agree"] = "no"
            val_df.to_csv(val_path, index=False)

            with contextlib.redirect_stdout(io.StringIO()):
                second = q1_ext.run(db, root, n_boot=30, seed=42)
            self.assertEqual(second["review"]["paired_binary_labels"], 2)
            self.assertAlmostEqual(second["review"]["raw_agreement"], 1.0)
            self.assertAlmostEqual(second["review"]["cohens_kappa"], 1.0)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rev = q1_ext.refresh_validation_only(root)
            self.assertEqual(rev["paired_binary_labels"], 2)
            self.assertAlmostEqual(rev["cohens_kappa"], 1.0)

    def test_full_run_zero_nan_and_inf_csv_invariants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "sample.db"
            build_fixture_db(db)
            with contextlib.redirect_stdout(io.StringIO()):
                out = q1_ext.run(db, root, n_boot=30, seed=42)

            self.assertEqual(out["n_all"], 12)
            self.assertEqual(out["n_strict"], 9)

            for fname in ("q1_extended_features.csv", "q1_extended_statistics.csv"):
                csv_df = pd.read_csv(root / "results" / fname)
                num_df = csv_df.select_dtypes(include=[np.number])
                self.assertEqual(int(num_df.isna().sum().sum()), 0, f"NaNs found in {fname}")
                self.assertTrue(np.isfinite(num_df.to_numpy()).all(), f"Infs found in {fname}")

            stats = pd.read_csv(root / "results" / "q1_extended_statistics.csv")
            self.assertIn("q_value", stats.columns)
            self.assertIn("effect_size_label", stats.columns)
            self.assertEqual(set(stats["cohort"].unique()), {"all", "strict"})
            self.assertTrue(((stats["q_value"] >= 0.0) & (stats["q_value"] <= 1.0)).all())
            self.assertIn("nb_glm_primary_alpha_1.0", set(stats["analysis_type"]))
            self.assertIn("nb_glm_sensitivity_max_stars_alpha_1.0", set(stats["analysis_type"]))
            self.assertIn("chi_square_length_quartiles", set(stats["analysis_type"]))


if __name__ == "__main__":
    unittest.main()
