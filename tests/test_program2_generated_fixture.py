"""Gemini's Program 2 code (tests/fixtures/program2_generated) runs and matches SAS (#38).

No Gemini call is made. The files were generated, repaired with feedback, read, and
saved (see the folder's README). Program 2 starts from the SAS outputs of Programs 0
and 1, so this checks the handoff, the step runner, the SAS plug-ins and the
validator together on real code and real data.
"""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import sas_procs, validation_report
from src.measure_steps import (
    _add_character_filter_contracts, _add_literal_macro_calls, _add_macro_keep_contracts, _add_merge_key_contracts,
)
from src.orchestrate import build_step_plan
from src.run_program import program2_inputs
from src.step_runner import SasFrame, _macro_output_issues, project_output_columns
from src.step_runner import run_saved_steps

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = ROOT / "tests" / "fixtures" / "program2_generated"
PROGRAM2_OUTPUTS = ("STAR_2025JUL", "NATIONAL_AVERAGE_2025JUL")


class Program2ProducerTests(unittest.TestCase):
    def run_producers(self, step_ids, inputs):
        # Supply synthetic upstream tables and retain dependencies within the selected fixture steps.
        plan = [dict(step, depends_on=[dep for dep in step["depends_on"] if dep in step_ids])
                for step in build_step_plan(ROOT / "manifests/program2.json") if step["id"] in step_ids]
        _add_character_filter_contracts(plan)
        _add_macro_keep_contracts(plan)
        _add_literal_macro_calls(plan)
        return run_saved_steps(plan, CODE_DIR, reviewed=True, initial_datasets=inputs)["datasets"]

    def test_character_peer_assignment_preserves_padding_missingness_and_peer_splits(self):
        inputs = pd.DataFrame({"PROVIDER_ID": list("abcdef"), "report_indicator": [1, 1, 1, 1, 1, 0],
                               "Total_measure_group_cnt": [3, 4, 5, 2, np.nan, 3]}, index=[8, 6, 4, 2, 1, 0])
        for name in ("Outcomes_Mortality_cnt", "Outcomes_safety_cnt", "Outcomes_Readmission_cnt",
                     "Patient_Experience_cnt", "Process_cnt"):
            inputs[name] = 3
        tables = self.run_producers(["data_work_summary_score22", "data_work_cnt_s10",
                                     "data_work_cnt_s20", "data_work_cnt_s30"], {"WORK.SUMMARY_SCORE21": inputs})
        result = tables["WORK.SUMMARY_SCORE22"]
        kept = inputs[inputs.report_indicator == 1]
        pd.testing.assert_frame_equal(pd.DataFrame(result[list(inputs)]), kept)
        self.assertEqual(result["total_grp"].tolist(), [5] * len(kept))
        expected = pd.Series(pd.NA, index=kept.index, dtype="object", name="cnt_grp")
        for peer, count in enumerate((3, 4, 5), 1):
            label = f"{peer}) # of groups={count}       "
            expected.loc[kept.Total_measure_group_cnt == count] = label
            split = tables[f"WORK.CNT_S{peer}0"]
            self.assertEqual(split["cnt_grp"].tolist(), [label])
            self.assertEqual(split["PROVIDER_ID"].tolist(), [list("abc")[peer - 1]])
        self.assertEqual(result["cnt_grp"].isna().tolist(), [False, False, False, True, True])
        pd.testing.assert_series_equal(result["cnt_grp"].astype("string"), expected.astype("string"))

    def test_report_retains_real_ids_and_required_counts(self):
        data = {"PROVIDER_ID": ["001", "002", "003"]}
        variables = {}
        groups = ("OM", "OS", "OR", "PtExp", "Process")
        for group in groups:
            names = [f"{group}{i}" for i in range(3)]
            variables[f"measure_{group}"] = " ".join(names)
            variables[f"measure_{group}_cnt"] = "3"
            data.update({name: [1., 1. if group in {"OM", "OR"} else np.nan, np.nan] for name in names})
        ids = ["report_macro", "call_report"]
        plan = [step for step in build_step_plan(ROOT / "manifests/program2.json") if step["id"] in ids]
        result = run_saved_steps(plan, CODE_DIR, reviewed=True, initial_macro_vars=variables,
                                 initial_datasets={"STD_DATA_2025JUL_ANALYSIS": pd.DataFrame(data)})
        table = result["datasets"]["WORK.REPORT_INDICATOR"]
        self.assertEqual(table["PROVIDER_ID"].tolist(), data["PROVIDER_ID"])
        self.assertEqual(table["report_indicator"].tolist(), [1, 0, 0])
        self.assertEqual(table["Total_measure_group_cnt"].tolist(), [5, 2, 0])
        self.assertEqual(table["MortSafe_Group_cnt"].tolist(), [2, 1, 0])
        _add_macro_keep_contracts(plan)
        names = plan[-1]["macro_keep_columns"]["WORK.REPORT_INDICATOR"]
        projected = project_output_columns(table, names)
        self.assertIsInstance(projected, pd.DataFrame)
        self.assertEqual(list(projected), names)
        self.assertEqual(len(names), 9)
        self.assertEqual(projected["provider_id"].tolist(), data["PROVIDER_ID"])
        with self.assertRaisesRegex(ValueError, "multiple source columns"):
            project_output_columns(table.assign(provider_id=table["PROVIDER_ID"]), names)
        with self.assertRaisesRegex(KeyError, "provider_id"):
            project_output_columns(table.drop(columns="PROVIDER_ID"), ["provider_id", "report_indicator"])

    def test_summary_retains_array_members_and_redistributes_only_available_weights(self):
        scores = pd.DataFrame({"PROVIDER_ID": ["001", "002"],
                               "Std_PatientExp_score": [1., np.nan], "Std_Outcomes_Readmission_score": [2., np.nan],
                               "Std_Outcomes_Mortality_score": [3., np.nan], "Std_Outcomes_Safety_score": [np.nan, np.nan],
                               "Std_Process_score": [4., np.nan]})
        result = self.run_producers(["data_work_summary_score"], {"WORK.ALL": scores})["WORK.SUMMARY_SCORE"]
        fixed = ["std_weight_" + suffix for suffix in
                 ("PatientExperience", "Readmission", "Mortality", "safety", "Process")]
        redistributed = ["weight_" + suffix for suffix in
                         ("PatientExperience", "Outcomes_Readmission", "Outcomes_Mortality", "Outcomes_Safety", "Process")]
        self.assertEqual(list(result), [*scores, *fixed, *redistributed, "summary_score"])
        pd.testing.assert_frame_equal(pd.DataFrame(result[list(scores)]), scores)
        np.testing.assert_allclose(result[fixed], [[.22, .22, .22, .22, .12]] * 2)
        expected = np.array([.22, .22, .22, np.nan, .12]) / .78
        np.testing.assert_allclose(result[redistributed].iloc[0], expected)
        self.assertTrue(result[redistributed].iloc[1].isna().all())
        np.testing.assert_allclose(result["summary_score"], [(.22 * 6 + .12 * 4) / .78, 0.])

    def test_kmeans_keeps_the_input_peer_and_rates_a_strict_outlier(self):
        scores = [center + offset / 100 for center in (-20, -10, 0, 10, 20) for offset in range(10)] + [24.]
        inputs = pd.DataFrame({"PROVIDER_ID": [f"{i:03}" for i in range(len(scores))],
                               "summary_score": scores, "cnt_grp": ["eligible peer"] * len(scores)},
                              index=range(11, 11 + 2 * len(scores), 2))
        strict_results = []
        fastclus = sas_procs.fastclus

        def record_strict(*args, **kwargs):
            result = fastclus(*args, **kwargs)
            if kwargs.get("strict") == 1:
                strict_results.append(result)
            return result

        with patch.object(sas_procs, "fastclus", side_effect=record_strict):
            tables = self.run_producers(["kmeans_macro", "call_kmeans"], {"WORK.CNT_S10": inputs})
        result = tables["WORK.CNT_S1"]
        self.assertEqual(list(result), ["PROVIDER_ID", "cnt_grp", "star"])
        self.assertEqual(result["PROVIDER_ID"].tolist(), inputs["PROVIDER_ID"].tolist())
        self.assertEqual(result["cnt_grp"].tolist(), inputs["cnt_grp"].tolist())
        strict, = strict_results
        self.assertLess(strict.out["CLUSTER"].iloc[-1], 0)
        # The outlier is above every center. Its nearest center ranks last by mean.
        self.assertEqual(result["star"].iloc[-1], len(strict.cluster_centers))
        centers = np.sort(strict.cluster_centers["summary_score"].to_numpy())
        expected_ratings = np.abs(np.array(scores)[:, None] - centers).argmin(axis=1) + 1
        np.testing.assert_array_equal(result["star"], expected_ratings)

    def test_final_merge_accepts_only_extra_wholly_missing_provider_pairs(self):
        original = pd.DataFrame({"PROVIDER_ID": ["001", "001", "002"], "cnt_grp": ["A", "A", None]})
        combined = pd.concat([original, pd.DataFrame({"PROVIDER_ID": [None], "cnt_grp": [None]})],
                             ignore_index=True).assign(star=[2, 2, 3, 1])
        for filtered in (False, True):
            plan = build_step_plan(ROOT / "manifests/program2.json")
            macro = next(s for s in plan if s["id"] == "kmeans_macro")
            if filtered:
                macro["sas_code"] = macro["sas_code"].replace("merge Clusters2  Cluster_sort;",
                                                             "merge Clusters2(in=left) Cluster_sort; if left;")
            _add_macro_keep_contracts(plan)
            caller = next(s for s in plan if s["id"] == "call_kmeans")
            observation = caller["macro_keep_observation"]
            self.assertEqual(observation.get("outer_merge", False), not filtered)
            preserved = observation["preserve"]
            for table, invalid in ((combined, filtered), (combined.iloc[1:], True),
                                   (combined.assign(cnt_grp=["A", "A", None, "invented"]), True)):
                _, _, changed = _macro_output_issues(table, list(combined), original, preserved,
                                                    outer_merge=observation.get("outer_merge", False))
                self.assertEqual(bool(changed), invalid)

    def test_kmeans_seed_shortfall_preserves_missing_scores_and_tied_boundaries(self):
        for scores, reason in (([7.] * 8, "MAXC=5 seeds, got 1"),
                               ([7.] * 8 + [np.nan], "Missing values")):
            with self.subTest(scores=scores):
                inputs = pd.DataFrame({"PROVIDER_ID": [str(i) for i in range(len(scores))],
                                       "summary_score": scores, "cnt_grp": "original"},
                                      index=range(10, 10 + len(scores)))
                with patch.object(sas_procs, "fastclus", wraps=sas_procs.fastclus) as procedure:
                    with self.assertRaisesRegex(RuntimeError, reason):
                        self.run_producers(["kmeans_macro", "call_kmeans"], {"WORK.CNT_S10": inputs})
                procedure.assert_called_once()
                data, _, seeds = procedure.call_args.args
                self.assertEqual(data["summary_score"].isna().sum(), pd.isna(scores).sum())
                self.assertEqual(seeds["grp"].tolist(), [1])
                self.assertEqual(seeds["summary_score"].tolist(), [7.])

    def test_star_merge_preserves_provider_associations_and_summary_weights(self):
        summary = pd.DataFrame({"PROVIDER_ID": ["003", "001", "002"],
                                "std_weight_Mortality": [.22] * 3,
                                "weight_Outcomes_Mortality": [.22, .22 / .78, np.nan],
                                "summary_score": [3., 1., 2.]})
        ratings = pd.DataFrame({"PROVIDER_ID": ["001", "004", "003"],
                                "CNT_GRP": ["peer A ", "peer B ", None], "star": [5, 2, 1]})
        inputs = {"WORK.SUMMARY_SCORE21": summary, "WORK.CNT_S_STR": ratings}
        result = self.run_producers(["data_star_2025jul"], inputs)["STAR_2025JUL"]
        self.assertEqual(list(result), [*summary, "CNT_GRP", "star"])
        self.assertEqual(result["PROVIDER_ID"].tolist(), ["001", "002", "003", "004"])
        different_key_case = ratings.rename(columns={"PROVIDER_ID": "provider_ID"})
        aligned = SasFrame(summary).merge(different_key_case, on="PROVIDER_ID", how="outer", validate="one_to_one")
        pd.testing.assert_frame_equal(result, pd.DataFrame(aligned))
        self.assertEqual(result["CNT_GRP"].dropna().tolist(), ["peer A ", "peer B "])
        expected_ratings = pd.Series([5., np.nan, 1., 2.], name="star")
        pd.testing.assert_series_equal(result["star"], expected_ratings)
        pd.testing.assert_frame_equal(pd.DataFrame(result.iloc[:3][list(summary)]).reset_index(drop=True),
                                      summary.sort_values("PROVIDER_ID").reset_index(drop=True))
        self.assertTrue(result.loc[3, list(summary)[1:]].isna().all())
        with self.assertRaises(KeyError):
            project_output_columns(result.drop(columns="CNT_GRP"), ["cnt_grp", "star"])
        with self.assertRaisesRegex(ValueError, "multiple source columns"):
            project_output_columns(result.assign(cnt_grp="conflict"), ["cnt_grp", "star"])

    def test_star_merge_peer_sources_distinguish_missing_values_from_suffixes(self):
        left = pd.DataFrame({"PROVIDER_ID": ["001", "002"], "cnt_grp": ["left only", "old"]})
        right = pd.DataFrame({"PROVIDER_ID": ["002", "003"], "cnt_grp": [None, "right only"], "star": [1, 2]})
        for a, b, expected in ((left.drop(columns="cnt_grp"), right, ["right only"]),
                               (left, right.drop(columns="cnt_grp"), ["left only", "old"])):
            table = self.run_producers(["data_star_2025jul"],
                                       {"WORK.SUMMARY_SCORE21": a, "WORK.CNT_S_STR": b})["STAR_2025JUL"]
            self.assertEqual(project_output_columns(table, ["cnt_grp"])["cnt_grp"].dropna().tolist(), expected)

        collision = left.merge(right, on="PROVIDER_ID", how="outer", indicator=True, validate="one_to_one")
        with self.assertRaisesRegex(KeyError, "cnt_grp"):
            project_output_columns(collision, ["cnt_grp"])
        # A later SAS MERGE operand contributes a value even when it is missing.
        chosen = collision["cnt_grp_y"].where(collision["_merge"].ne("left_only"), collision["cnt_grp_x"])
        self.assertEqual(chosen.iloc[[0, 2]].tolist(), ["left only", "right only"])
        self.assertTrue(pd.isna(chosen.iloc[1]))
        with self.assertRaises(pd.errors.MergeError):
            pd.concat([left, left]).merge(pd.concat([right, right]), on="PROVIDER_ID", validate="one_to_one")

    def test_overall_mean_uses_eligible_nonmissing_scores(self):
        data = pd.DataFrame({"PROVIDER_ID": ["001", "002", "003", "004"],
                             "report_indicator": [1, 0, 1, 1], "summary_score": [1., 999., np.nan, 5.]})
        result = self.run_producers(["nation_avg0_macro", "call_nation_avg0"],
                                    {"STAR_2025JUL": data})["WORK.SUMMARY_AVG"]
        pd.testing.assert_frame_equal(result, pd.DataFrame({"Summary_Score_Nat": [3.]}))

    def test_peer_means_have_one_row_before_the_final_merge(self):
        data = pd.DataFrame({"PROVIDER_ID": list("abcde"), "report_indicator": [1, 1, 0, 1, 1],
                             "Total_measure_group_cnt": [11., 2., 8., 2., 11.],
                             "summary_score": [np.nan, 2., 999., 4., 8.]})
        result = self.run_producers(["nation_avg_peer_macro", "call_nation_avg_peer"],
                                    {"STAR_2025JUL": data})["WORK.SUMMARY_AVG_PEER"]
        expected = pd.DataFrame({"Summary_Score_Nat_peer2": [3.], "Summary_Score_Nat_peer11": [8.]})
        pd.testing.assert_frame_equal(pd.DataFrame(result), expected)


class GeneratedProgram2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = build_step_plan(ROOT / "manifests" / "program2.json")
        _add_character_filter_contracts(cls.plan)
        _add_macro_keep_contracts(cls.plan)
        _add_literal_macro_calls(cls.plan)
        _add_merge_key_contracts(cls.plan)
        datasets, macro_vars = program2_inputs()
        # reviewed=True: every file in the fixture folder was read before it was saved.
        result = run_saved_steps(
            cls.plan, CODE_DIR, reviewed=True,
            initial_datasets=datasets, initial_macro_vars=macro_vars,
        )
        cls.datasets = result["datasets"]
        tables = {name: table for name, table in cls.datasets.items() if not name.upper().startswith(("WORK.", "HC."))}
        cls.report = validation_report.build_report(tables, "Gemini code in tests/fixtures/program2_generated", programs=[2])

    def test_there_is_a_file_for_every_translated_step(self):
        expected = {step["id"] for step in self.plan if step["action"] == "translate"}

        self.assertEqual(expected, {path.stem for path in CODE_DIR.glob("*.py")})

    def test_the_two_program_2_outputs_are_produced(self):
        produced = {name.upper() for name in self.datasets}

        self.assertTrue(set(PROGRAM2_OUTPUTS) <= produced)

    def test_the_two_program_2_outputs_match_sas(self):
        for name in PROGRAM2_OUTPUTS:
            with self.subTest(output=name):
                entry = self.report["outputs"][name]
                self.assertEqual("PASS", entry["status"], validation_report.problem_lines(entry))

    def test_the_outputs_of_the_other_programs_are_not_claimed(self):
        # Programs 0 and 1 tables are SAS inputs here, and a SAS table always matches itself.
        others = [name for name, entry in self.report["outputs"].items() if entry["program"] != 2]

        self.assertEqual(8, len(others))
        self.assertEqual({"NOT_CHECKED"}, {self.report["outputs"][name]["status"] for name in others})


if __name__ == "__main__":
    unittest.main()
