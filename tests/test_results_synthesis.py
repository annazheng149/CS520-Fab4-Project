"""Tests for the cross-RQ results synthesis (precision by band, agreement, Wilson CI)."""
import importlib.util
import math
from pathlib import Path
import unittest

import pandas as pd

SPEC = importlib.util.spec_from_file_location(
    "synthesis", Path(__file__).resolve().parents[1] / "scripts" / "results_synthesis.py")
synthesis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(synthesis)


def review_fixture():
    return pd.DataFrame({
        "jaccard_exact": [0.81, 0.82, 0.83, 0.86, 0.88, 0.91, 0.97, 0.84],
        "rater1_is_clone": ["no", "no", "yes", "yes", "no", "yes", "Yes ", "uncertain"],
        "rater2_is_clone": ["no", "no", "yes", "yes", "no", "yes", "yes", "no"],
    })


class SynthesisTests(unittest.TestCase):
    def test_wilson_interval_known_values(self):
        low, high = synthesis.wilson_interval(16, 48)
        self.assertAlmostEqual(low, 0.2168, places=3)
        self.assertAlmostEqual(high, 0.4746, places=3)
        low, high = synthesis.wilson_interval(5, 5)
        self.assertEqual(high, 1.0)
        self.assertGreater(low, 0.5)
        self.assertTrue(all(math.isnan(v) for v in synthesis.wilson_interval(0, 0)))

    def test_consensus_drops_uncertain_and_normalises_case(self):
        labels = synthesis.consensus_labels(review_fixture(), "rater1_is_clone", "rater2_is_clone")
        self.assertEqual(len(labels), 7)
        self.assertNotIn(7, labels.index)
        self.assertEqual(int(labels.sum()), 4)

    def test_precision_by_band_counts(self):
        bands, labelled = synthesis.precision_by_band(review_fixture())
        by_band = bands.set_index("band")
        self.assertEqual(by_band.loc["0.80-0.85", "labelled_pairs"], 3)
        self.assertEqual(by_band.loc["0.80-0.85", "true_modified_copies"], 1)
        self.assertEqual(by_band.loc["0.85-0.90", "labelled_pairs"], 2)
        self.assertEqual(by_band.loc["0.95-1.00", "true_modified_copies"], 1)
        self.assertEqual(by_band.loc["all >= 0.80", "labelled_pairs"], 7)
        self.assertAlmostEqual(by_band.loc["all >= 0.80", "precision"], 4 / 7)
        self.assertEqual(bands["labelled_pairs"].iloc[:-1].sum(), len(labelled))

    def test_precision_at_or_above(self):
        _, labelled = synthesis.precision_by_band(review_fixture())
        n, yes, precision, _, _ = synthesis.precision_at_or_above(labelled, 0.85)
        self.assertEqual((n, yes), (4, 3))
        self.assertAlmostEqual(precision, 0.75)

    def test_kappa_perfect_and_chance(self):
        perfect = synthesis.cohens_kappa(review_fixture(), "rater1_is_clone", "rater2_is_clone")
        self.assertEqual(perfect["paired_labels"], 7)
        self.assertEqual(perfect["cohens_kappa"], 1.0)
        chance = pd.DataFrame({"a": ["yes", "yes", "no", "no"], "b": ["yes", "no", "yes", "no"]})
        self.assertAlmostEqual(synthesis.cohens_kappa(chance, "a", "b")["cohens_kappa"], 0.0)

    def test_committed_review_reproduces_reported_bands(self):
        root = Path(__file__).resolve().parents[1]
        review = pd.read_csv(root / "results" / "validation_sample_q2_duplicates.csv", keep_default_na=False)
        review["jaccard_exact"] = review["jaccard_exact"].astype(float)
        bands, _ = synthesis.precision_by_band(review)
        counts = list(zip(bands["true_modified_copies"], bands["labelled_pairs"]))
        self.assertEqual(counts, [(4, 34), (3, 5), (4, 4), (5, 5), (16, 48)])


if __name__ == "__main__":
    unittest.main()
