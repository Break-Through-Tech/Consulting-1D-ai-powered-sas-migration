"""Structural validation feedback excludes identifiers, cell values and unexpected headers."""
from collections import Counter
from types import SimpleNamespace
import unittest

import pandas as pd

from src.validate import compare_detailed
from src.validation_repair import comparison_summary, validation_target


class ComparisonSummaryTests(unittest.TestCase):
    def test_classifies_structure_and_cells_without_echoing_values(self):
        ref = pd.DataFrame({"id": ["private-1", "private-2"], "score": [1., 2.],
                            "label": ["expected secret", "expected secret"], "absent": [1, 2]})
        actual = pd.DataFrame({"label": ["different secret", None], "ID": ["private-2", "private-1"],
                               "score": [3, 4], "private-header": [1, 2]})
        comparison = compare_detailed(actual, ref, "id")
        entry = {"key": "ID", "validation": comparison, "sas_text_columns": ["LABEL", "ID"]}
        result = comparison_summary(entry, actual, ref)["categories"]
        self.assertEqual(result["missing_columns"], ["ABSENT"])
        self.assertEqual(result["extra_column_count"], 1)
        self.assertEqual(result["column_spelling"], ["ID"])
        self.assertTrue(result["column_order"])
        self.assertTrue(result["keyed_row_order_observation"])
        self.assertIn("SCORE", result["dtype_observations"])
        self.assertEqual(result["missing_values"], {"LABEL": [1, 0]})
        self.assertEqual(result["character_values"], {"LABEL": 1})
        self.assertEqual(result["numeric_values"], {"SCORE": 2})
        self.assertNotIn("private", str(result))
        self.assertNotIn("secret", str(result))

    def test_attribution_requires_witnessed_omission_and_traceable_dataset_flow(self):
        steps = {
            "producer": {"id": "producer", "outputs": ["WORK.CALC"], "retained_columns": ["A"],
                         "sas_code": "data calc; array a1(1) a; run;"},
            "unrelated": {"id": "unrelated", "outputs": ["WORK.OTHER"], "retained_columns": ["A"],
                          "sas_code": "data other; array a1(1) a; run;"},
            "publisher": {"id": "publisher", "inputs": ["WORK.CALC"], "outputs": ["FINAL"],
                          "depends_on": ["producer", "unrelated"], "sas_code": "data final; set calc; run;"}
        }
        summary = {"categories": {"missing_columns": ["A"]}}
        report = {"comparison_failures": {"FINAL": summary}, "steps": [
            {"id": s, "absent_retained_columns": ["A"]} for s in steps]}
        saved = SimpleNamespace(snapshot={s: "candidate" for s in steps})
        candidates = {s: {"candidate_id": s} for s in steps}
        def choose():
            return validation_target(report, steps, saved, candidates, Counter(), 2, None)
        self.assertEqual(choose()["target"], "producer")
        report["steps"][0]["absent_retained_columns"] = []
        self.assertIsNone(choose())  # An ordering dependency has no dataset path.
        report["steps"][0]["absent_retained_columns"] = ["A"]
        summary["categories"] = {"missing_values": {"A": [1, 0]}}
        self.assertIsNone(choose())
        summary["categories"]["entirely_missing_columns"] = ["A"]
        self.assertEqual(choose()["attribution"], "contract")
        steps["publisher"]["sas_code"] = "data final; set calc; a=other; run;"
        self.assertIsNone(choose())

    def test_positional_permutation_and_missing_rows(self):
        ref = pd.DataFrame({"score": [1., 2.]})
        for actual, expected in [(ref.iloc[::-1], "positional_row_order"), (ref.iloc[:1], "row_count")]:
            entry = {"key": None, "validation": compare_detailed(actual, ref, None), "sas_text_columns": []}
            self.assertTrue(comparison_summary(entry, actual, ref)["categories"][expected])
