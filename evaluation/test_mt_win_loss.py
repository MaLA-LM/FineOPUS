"""Check paired coverage, macro weighting and combined win/loss rules."""

import unittest

import pandas as pd

from mt_win_loss import outcome, paired_language_scores, win_loss_tables


def example():
    rows = []
    for variant, values in [("FineOPUS Stage 6", [10, 0, 2]), ("NLLB", [4, 4, 4])]:
        for (dataset, direction), score in zip(
            [("D1", "eng_to_x"), ("D1", "x_to_eng"), ("D2", "eng_to_x")], values
        ):
            rows.append(dict(variant=variant, language="a", dataset=dataset,
                             direction=direction, bleu=score, chrf=score, comet=score))
    # Unmatched cells must affect neither side of the paired comparison.
    rows.append(dict(variant="FineOPUS Stage 6", language="a", dataset="D3",
                     direction="x_to_eng", bleu=1000, chrf=1000, comet=1000))
    rows.append(dict(variant="NLLB", language="a", dataset="D2",
                     direction="x_to_eng", bleu=1000, chrf=1000, comet=1000))
    for variant, scores in [("FineOPUS Stage 6", (3, 1, 1)), ("NLLB", (2, 2, 2))]:
        rows.append(dict(variant=variant, language="b", dataset="D1", direction="eng_to_x",
                         bleu=scores[0], chrf=scores[1], comet=scores[2]))
    return pd.DataFrame(rows)


class WinLossTests(unittest.TestCase):
    def test_shared_cells_and_dataset_macro_weight(self):
        details = paired_language_scores(example())
        overall = details.query("dataset == 'All datasets' and direction == 'Both directions'")
        a = overall.set_index("language").loc["a"]
        self.assertEqual(a.bleu_fineopus, 3.5)  # mean(mean(10, 0), 2), not mean(10, 0, 2)
        self.assertEqual(a.bleu_baseline, 4)
        self.assertEqual(a.bleu_result, "Loss")
        self.assertEqual(a.num_shared_cells, 3)
        self.assertEqual(a.num_shared_datasets, 2)
        self.assertNotIn("D3", details.dataset.unique())

    def test_direction_and_dataset_scopes(self):
        details = paired_language_scores(example())
        a = details.query("language == 'a' and dataset == 'All datasets' and direction == 'eng_to_x'").iloc[0]
        self.assertEqual(a.bleu_fineopus, 6)
        self.assertEqual(a.bleu_result, "Win")
        d2 = details.query("language == 'a' and dataset == 'D2' and direction == 'Both directions'").iloc[0]
        self.assertEqual(d2.num_shared_directions, 1)
        self.assertEqual(d2.bleu_baseline, 4)

    def test_majority_mixed_and_denominators(self):
        tables = win_loss_tables(example())
        summary = tables["WinLossOverall"].set_index("rule")
        self.assertEqual(summary.loc["spBLEU", "wins"], 1)
        self.assertEqual(summary.loc["spBLEU", "losses"], 1)
        self.assertEqual(summary.loc["spBLEU", "win_rate"], .5)
        self.assertEqual(summary.loc["Majority (2/3)", "losses"], 2)
        self.assertEqual(summary.loc["All 3 metrics", "losses"], 1)
        self.assertEqual(summary.loc["All 3 metrics", "ties_or_mixed"], 1)
        self.assertTrue(pd.isna(summary.loc["All 3 metrics", "mean_delta"]))
        self.assertTrue(summary.wins.add(summary.losses).add(summary.ties_or_mixed).eq(summary.num_languages).all())

    def test_all_baselines_requires_complete_language_coverage(self):
        data = example()
        additional = data.query("variant == 'NLLB' and language == 'a'").copy()
        additional["variant"] = "MaLA Bi"
        tables = win_loss_tables(pd.concat([data, additional], ignore_index=True))
        all_baselines = tables["WinsAgainstAll"].query("dataset == 'All datasets' and direction == 'Both directions'")
        self.assertTrue(all_baselines.num_languages.eq(1).all())
        self.assertTrue(all_baselines.num_baselines.eq(2).all())

    def test_ties_use_numeric_tolerance(self):
        self.assertEqual(outcome(pd.Series([0, .5e-12, -.5e-12, 2e-12, -2e-12])).tolist(),
                         ["Tie", "Tie", "Tie", "Win", "Loss"])

    def test_duplicate_cells_are_rejected(self):
        data = example()
        with self.assertRaisesRegex(ValueError, "one final score"):
            paired_language_scores(pd.concat([data, data.iloc[:1]], ignore_index=True))


if __name__ == "__main__":
    unittest.main()
