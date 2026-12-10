"""Regression tests for RQ3 maintenance and survival analysis (scripts/q3_maintenance_analysis.py)."""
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
    "q3_maint",
    Path(__file__).resolve().parents[1] / "scripts" / "q3_maintenance_analysis.py",
)
q3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q3)


def _sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def build_fixture_db(path):
    """Create a lightweight SQLite fixture covering 90d/180d/365d, bots, stars, adoption."""
    repos = [
        ("alice/r1", "alice", 100, 0, "2025-01-01T00:00:00Z"),
        ("bob/r2", "bob", 5, 0, "2025-02-01T00:00:00Z"),
        ("carol/r3", "carol", 0, 0, "2025-03-01T00:00:00Z"),
        ("dave/r4", "dave", 25, 0, "2025-06-01T00:00:00Z"),
        ("eve/r5", "eve", 1, 0, "2026-01-01T00:00:00Z"),
        ("frank/r6", "frank", 250, 0, "2025-05-01T00:00:00Z"),
    ]

    valid_body = lambda tag: f"---\nname: {tag}\n---\n" + (f"Detailed step for {tag}. " * 12)

    # Snapshot cutoff is 2026-07-23T09:41:24Z:
    # - 90 days prior  ~= 2026-04-24
    # - 180 days prior ~= 2026-01-24
    # - 365 days prior ~= 2025-07-23
    rows_spec = [
        # (name, filename, repo, body_chars, content, commits, first_at, last_at, a1, t1, a2, t2, extra_repos)
        # Young (< 90d), active, single owner
        ("young_active", "SKILL.md", "eve/r5", 300, valid_body("young"), 3, "2026-06-15T00:00:00Z", "2026-07-10T00:00:00Z", "eve", "User", "eve", "User", []),
        # 120d old, active 15d ago -> eligible_90d=1, abandoned_90d=0, eligible_180d=0
        ("mid_active", "SKILL.md", "alice/r1", 320, valid_body("mid_act"), 5, "2026-03-20T00:00:00Z", "2026-07-08T00:00:00Z", "alice", "User", "alice2", "User", []),
        # 140d old, single commit 140d ago -> eligible_90d=1, abandoned_90d=1, adopted (3 owners)
        ("mid_abandoned_adopted", "SKILL.md", "bob/r2", 340, valid_body("mid_ab"), 1, "2026-03-01T00:00:00Z", "2026-03-01T00:00:00Z", "bob", "User", "bob", "User", ["alice/r1", "carol/r3"]),
        # 220d old, last commit 200d ago -> eligible_180d=1, abandoned_180d=1, adopted
        ("old_abandoned_adopted", "SKILL.md", "carol/r3", 360, valid_body("old_ab"), 1, "2025-12-10T00:00:00Z", "2025-12-10T00:00:00Z", "carol", "User", "carol", "User", ["dave/r4", "frank/r6"]),
        # 240d old, updated 20d ago -> eligible_180d=1, abandoned_90d=0, single owner, high stars
        ("old_maintained_solo", "SKILL.md", "frank/r6", 380, valid_body("old_m"), 8, "2025-11-20T00:00:00Z", "2026-07-03T00:00:00Z", "frank", "User", "grace", "User", []),
        # 400d old, last commit 380d ago -> eligible_365d=1, abandoned_365d=1, adopted
        ("ancient_abandoned", "SKILL.md", "dave/r4", 350, valid_body("anc"), 2, "2025-06-15T00:00:00Z", "2025-07-05T00:00:00Z", "dave", "User", "dave", "User", ["bob/r2"]),
        # Bot-authored skill (must be flagged & excluded from strict_non_bot)
        ("bot_skill", "SKILL.md", "alice/r1", 310, valid_body("bot"), 4, "2026-02-10T00:00:00Z", "2026-06-01T00:00:00Z", "alice", "User", "dependabot[bot]", "Bot", []),
        # Stub skill (< 100 chars, excluded from strict_non_bot)
        ("stub_skill", "SKILL.md", "carol/r3", 45, "Short stub content only.", 1, "2026-02-01T00:00:00Z", "2026-02-01T00:00:00Z", "carol", "User", "carol", "User", []),
        # Extra rows so every cohort has enough samples for stats & bootstrap
        ("extra_adopted_1", "SKILL.md", "eve/r5", 330, valid_body("ex1"), 1, "2026-01-10T00:00:00Z", "2026-01-10T00:00:00Z", "eve", "User", "eve", "User", ["alice/r1"]),
        ("extra_solo_1", "SKILL.md", "dave/r4", 330, valid_body("ex2"), 4, "2026-01-05T00:00:00Z", "2026-06-20T00:00:00Z", "dave", "User", "dave", "User", []),
    ]

    shas = {}
    artifact_rows = []
    for (
        name, fname, repo, bchars, content, commits, first_at, last_at,
        a1, t1, a2, t2, extra_repos,
    ) in rows_spec:
        sha = _sha(f"{name}:{content}")
        shas[name] = sha
        artifact_rows.append(
            (repo, f"{name}/{fname}", fname, sha, content, name, bchars, 1, 1, commits, first_at, last_at, a1, t1, a2, t2)
        )
        for idx, extra_r in enumerate(extra_repos):
            artifact_rows.append(
                (extra_r, f"vendor/{name}_{idx}/{fname}", fname, sha, None, None, None, 0, 0, None, None, None, None, None, None, None)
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
                name TEXT,
                body_chars INTEGER,
                history_fetched INTEGER,
                dedup_primary INTEGER,
                commit_count INTEGER,
                first_commit_at TEXT,
                last_commit_at TEXT,
                first_commit_author TEXT,
                first_commit_author_type TEXT,
                last_commit_author TEXT,
                last_commit_author_type TEXT,
                PRIMARY KEY (repo_full_name, path)
            );
            """
        )
        con.executemany("INSERT INTO repos VALUES (?, ?, ?, ?, ?)", repos)
        con.executemany(
            "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            artifact_rows,
        )
    return shas


class Q3MaintenanceTests(unittest.TestCase):
    def test_missing_database_raises_without_creating_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.db"
            with self.assertRaises(FileNotFoundError):
                q3.load_and_engineer_maintenance(missing)
            self.assertFalse(missing.exists())

    def test_update_rate_per_30d_formula(self):
        # Young skill (< 30d) clamps denominator to 1.0
        rates = q3.compute_update_rate_per_30d([1, 4, 7, 10], [5.0, 10.0, 90.0, 60.0])
        self.assertAlmostEqual(rates[0], 0.0, places=8)
        self.assertAlmostEqual(rates[1], 3.0, places=8)  # (4-1)/max(1, 10/30) = 3.0
        self.assertAlmostEqual(rates[2], 2.0, places=8)  # (7-1)/max(1, 90/30) = 6/3 = 2.0
        self.assertAlmostEqual(rates[3], 4.5, places=8)  # (10-1)/max(1, 60/30) = 9/2 = 4.5

    def test_censoring_flags_and_bot_flagging(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "sample.db"
            shas = build_fixture_db(db)
            df, _ = q3.load_and_engineer_maintenance(db)
            idx = df.set_index("file_sha")

            # Young active skill (< 90d)
            y = idx.loc[shas["young_active"]]
            self.assertEqual(int(y["eligible_90d"]), 0)
            self.assertEqual(int(y["is_abandoned_90d"]), 0)

            # Mid active (125d old, active 15d ago)
            ma = idx.loc[shas["mid_active"]]
            self.assertEqual(int(ma["eligible_90d"]), 1)
            self.assertEqual(int(ma["eligible_180d"]), 0)
            self.assertEqual(int(ma["is_abandoned_90d"]), 0)
            self.assertEqual(int(ma["unique_authors"]), 2)

            # Mid abandoned adopted (144d old, single commit)
            mab = idx.loc[shas["mid_abandoned_adopted"]]
            self.assertEqual(int(mab["eligible_90d"]), 1)
            self.assertEqual(int(mab["is_abandoned_90d"]), 1)
            self.assertEqual(int(mab["eligible_180d"]), 0)
            self.assertEqual(int(mab["is_adopted_2plus_owners"]), 1)
            self.assertEqual(float(mab["duration_days"]), 1.0)  # T >= 1 day guardrail

            # Old abandoned (225d old, 225d quiet)
            oa = idx.loc[shas["old_abandoned_adopted"]]
            self.assertEqual(int(oa["eligible_180d"]), 1)
            self.assertEqual(int(oa["is_abandoned_180d"]), 1)

            # Ancient abandoned (> 365d)
            anc = idx.loc[shas["ancient_abandoned"]]
            self.assertEqual(int(anc["eligible_365d"]), 1)
            self.assertEqual(int(anc["is_abandoned_365d"]), 1)

            # Bot skill flagged & bot excluded from unique_authors and strict_non_bot
            bot = idx.loc[shas["bot_skill"]]
            self.assertEqual(int(bot["bot_commit_flagged"]), 1)
            self.assertEqual(int(bot["bot_last_commit"]), 1)
            self.assertEqual(int(bot["unique_authors"]), 1)
            self.assertEqual(int(bot["is_strict_non_bot"]), 0)

            # Stub excluded from strict_non_bot
            self.assertEqual(int(idx.loc[shas["stub_skill"], "is_strict_non_bot"]), 0)

    def test_kaplan_meier_and_logrank_test(self):
        # Guardrail T >= 1 day, monotone non-increasing survival in [0, 1], valid CI bounds
        t1 = np.array([1.0, 1.0, 2.0, 5.0, 10.0])
        e1 = np.array([1, 1, 1, 1, 0])
        t2 = np.array([30.0, 60.0, 90.0, 120.0, 150.0])
        e2 = np.array([0, 1, 0, 1, 0])

        times, surv, cil, cih = q3.compute_kaplan_meier(t1, e1)
        self.assertTrue(np.all(np.diff(surv) <= 1e-12))
        self.assertTrue(np.all((cil >= 0.0) & (cil <= surv + 1e-12)))
        self.assertTrue(np.all((surv <= cih + 1e-12) & (cih <= 1.0)))

        # Identical groups -> chi2 = 0, p = 1
        chi_same, p_same = q3.logrank_test_two_groups(t1, e1, t1, e1)
        self.assertAlmostEqual(chi_same, 0.0, places=8)
        self.assertAlmostEqual(p_same, 1.0, places=8)

        # Well-separated groups -> significant divergence
        chi_diff, p_diff = q3.logrank_test_two_groups(t1, e1, t2, e2)
        self.assertGreater(chi_diff, 3.84)
        self.assertLess(p_diff, 0.05)

    def test_partial_spearman_removes_age_confounding(self):
        rng = np.random.default_rng(42)
        n = 400
        age = rng.uniform(10.0, 300.0, n)
        # x and y are driven ONLY by age + independent noise -> confounded raw corr, ~0 partial corr
        x = 2.0 * age + rng.normal(0.0, 25.0, n)
        y = 3.0 * age + rng.normal(0.0, 25.0, n)
        r_partial, p_partial = q3.partial_spearman(x, y, age)
        self.assertLess(abs(r_partial), 0.12)
        self.assertGreater(p_partial, 0.05)

        # True positive relationship independent of age survives control
        y_true = 0.8 * x + 0.5 * age + rng.normal(0.0, 10.0, n)
        r_true, p_true = q3.partial_spearman(x, y_true, age)
        self.assertGreater(r_true, 0.7)
        self.assertLess(p_true, 1e-10)

    def test_full_run_zero_nan_inf_and_caveat_documented(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "sample.db"
            build_fixture_db(db)
            with contextlib.redirect_stdout(io.StringIO()):
                summary = q3.run(db, root, n_boot=30, seed=42)

            self.assertEqual(summary["n_all"], 10)
            self.assertEqual(summary["n_strict_non_bot"], 8)

            for fname in ("q3_maintenance_metrics.csv", "q3_statistics.csv"):
                csv_df = pd.read_csv(root / "results" / fname)
                num_df = csv_df.select_dtypes(include=[np.number])
                self.assertEqual(int(num_df.isna().sum().sum()), 0, f"NaNs found in {fname}")
                self.assertTrue(np.isfinite(num_df.to_numpy()).all(), f"Infs found in {fname}")

            metrics = pd.read_csv(root / "results" / "q3_maintenance_metrics.csv")
            self.assertTrue((metrics["duration_days"] >= 1.0).all())
            self.assertIn("update_rate_per_30d", metrics.columns)

            stats = pd.read_csv(root / "results" / "q3_statistics.csv")
            self.assertIn("q_value", stats.columns)
            self.assertTrue(((stats["q_value"] >= 0.0) & (stats["q_value"] <= 1.0)).all())
            self.assertIn("partial_spearman_age_controlled", set(stats["analysis_type"]))
            self.assertIn("chi_square_inactivity", set(stats["analysis_type"]))
            self.assertIn("kaplan_meier_logrank_90d", set(stats["analysis_type"]))
            self.assertIn("strict_non_bot_skills", set(stats["cohort"]))

            findings = (root / "results" / "q3_findings.md").read_text(encoding="utf-8")
            self.assertIn("2026-07-23", findings)
            self.assertIn("Representative-Copy", findings)
            self.assertIn("vendored", findings.lower())

    def test_exploratory_stars_ge_100_separate_fdr_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "sample.db"
            build_fixture_db(db)
            with contextlib.redirect_stdout(io.StringIO()):
                q3.run(db, root, n_boot=30, seed=42)

            metrics = pd.read_csv(root / "results" / "q3_maintenance_metrics.csv")
            self.assertIn("is_stars_ge_100", metrics.columns)
            # Fixture has alice/r1 (100 stars: mid_active, bot_skill) and frank/r6 (250 stars: old_maintained_solo)
            self.assertEqual(int(metrics["is_stars_ge_100"].sum()), 3)
            self.assertEqual(int(metrics.loc[metrics["is_strict_non_bot"] == 1, "is_stars_ge_100"].sum()), 2)

            stats = pd.read_csv(root / "results" / "q3_statistics.csv")
            self.assertEqual(set(stats["fdr_family"].unique()), {"primary", "exploratory_stars_ge_100"})

            primary = stats[stats["fdr_family"] == "primary"].reset_index(drop=True)
            exp = stats[stats["fdr_family"] == "exploratory_stars_ge_100"].reset_index(drop=True)

            # Separate Benjamini-Hochberg families: each family's q_values match BH on that family alone
            np.testing.assert_allclose(
                primary["q_value"].to_numpy(),
                q3.benjamini_hochberg(primary["p_value"].to_numpy()),
                atol=1e-12,
            )
            np.testing.assert_allclose(
                exp["q_value"].to_numpy(),
                q3.benjamini_hochberg(exp["p_value"].to_numpy()),
                atol=1e-12,
            )

            # Verify exploratory check covers MW, 90d/180d chi2, and 90d/180d KM on All and Strict non-bot
            self.assertEqual(set(exp["comparison_or_predictor"].unique()), {"exploratory_stars_ge_100_vs_rest"})
            self.assertIn("all_history_skills", set(exp["cohort"]))
            self.assertIn("strict_non_bot_skills", set(exp["cohort"]))
            self.assertIn("chi2_all_90d", set(exp["cohort"]))
            self.assertIn("chi2_strict_non_bot_90d", set(exp["cohort"]))
            self.assertIn("chi2_all_180d", set(exp["cohort"]))
            self.assertIn("chi2_strict_non_bot_180d", set(exp["cohort"]))
            self.assertTrue(
                {"mann_whitney_u", "chi_square_inactivity", "kaplan_meier_logrank_90d", "kaplan_meier_logrank_180d_sensitivity"}
                <= set(exp["analysis_type"])
            )

            findings = (root / "results" / "q3_findings.md").read_text(encoding="utf-8")
            self.assertIn("exploratory and was chosen after seeing the primary results", findings.lower())
            self.assertNotIn("Repository Stars Do Not Drive Ongoing Maintenance", findings)


if __name__ == "__main__":
    unittest.main()
