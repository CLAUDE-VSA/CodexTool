import unittest

import pandas as pd

import label_results_viewer as viewer


class LabelResultsViewerTests(unittest.TestCase):
    def test_filter_files_by_root_returns_top_level_files_when_root_is_empty(self):
        files = ["foo.csv", "nested/bar.csv", "baz.csv"]

        result = viewer.filter_files_by_root(files, "")

        self.assertEqual(result, ["foo.csv", "baz.csv"])

    def test_filter_files_by_root_keeps_only_direct_children_for_root(self):
        files = ["data_kw/topic/file.csv", "data_kw/other.csv", "data_kw/topic2/file2.csv"]

        result = viewer.filter_files_by_root(files, "data_kw")

        self.assertEqual(result, ["data_kw/other.csv"])

    def test_infer_topic_from_path_uses_data_kw_folder_name(self):
        self.assertEqual(viewer.infer_topic_from_path("data_kw/energie/labels/file.csv"), "energie")
        self.assertIsNone(viewer.infer_topic_from_path("reports/file.csv"))

    def test_find_keyword_spans_and_highlight_text(self):
        text = "De landbouwsector heeft last van droogte en klimaatverandering."
        spans = viewer.find_keyword_spans(text, ["landbouw", "droogte", "klimaatverandering"])

        self.assertTrue(any(span[2] == "landbouw" for span in spans))
        self.assertTrue(any(span[2] == "droogte" for span in spans))
        self.assertEqual(viewer.merge_spans(spans), spans)
        self.assertIn("<mark", viewer.highlight_text(text, spans))

    def test_format_dutch_date_handles_invalid_value(self):
        self.assertEqual(viewer._format_dutch_date("2024-07-08"), "8 juli 2024")
        self.assertEqual(viewer._format_dutch_date("not-a-date"), "")

    def test_normalize_df_converts_binary_labels_to_ja_nee(self):
        df = pd.DataFrame({"stats_label": ["1", "0", "yes", "no"]})

        normalized = viewer._normalize_df(df)

        self.assertEqual(normalized["stats_label"].tolist(), ["ja", "nee", "nee", "nee"])

    def test_available_and_select_label_col_expose_expected_columns(self):
        df = pd.DataFrame({"stats_label": ["ja"], "topic_label": ["nee"], "label": ["ja"]})

        self.assertEqual(viewer.available_label_cols(df), [("stats_label", "Statistisch (keywords)"), ("topic_label", "Topic (keywords)"), ("label", "Label")])

        selected = viewer.select_label_col(df, "stats_label")
        self.assertIn(viewer.LABEL_COL, selected.columns)
        self.assertEqual(selected[viewer.LABEL_COL].tolist(), ["ja"])

    def test_label_counts_and_confusion_metrics(self):
        df = pd.DataFrame({viewer.LABEL_COL: ["ja", "nee", "ja"], viewer.GT_LABEL_COL: ["ja", "nee", "nee"], viewer.ERROR_TYPE_COL: ["TP", "TN", "FP"]})

        total, ja, nee = viewer.label_counts(df)
        self.assertEqual((total, ja, nee), (3, 2, 1))
        self.assertTrue(viewer.has_ground_truth(df))
        self.assertEqual(viewer.confusion_counts(df), {"TP": 1, "TN": 1, "FP": 1})

    def test_guess_sentence_col_prefers_candidates_and_falls_back(self):
        self.assertEqual(viewer.guess_sentence_col(["id", "text", "other"]), "text")
        self.assertEqual(viewer.guess_sentence_col(["id", "other"]), "id")
        self.assertIsNone(viewer.guess_sentence_col([]))


if __name__ == "__main__":
    unittest.main()
