"""The SAS procedure plug-ins reproduce SAS, including through a translation of %kmeans."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import data_io, sas_procs
from src.baseline import program2
from src.step_runner import SasFrame, project_output_columns


class TransposeIdTests(unittest.TestCase):
    def test_one_row_in_input_order_including_missing_values(self):
        means = pd.DataFrame({"group": [11., 7., 2., np.nan], "value": [9., np.nan, 6., 22.]},
                             index=[50, 2, 18, 30])
        actual = sas_procs.transpose_id(means, "value", "group", "Mean")
        expected = pd.DataFrame({"_NAME_": ["value"], "Mean11": [9.], "Mean7": [np.nan], "Mean2": [6.]})
        pd.testing.assert_frame_equal(actual, expected)

    def test_formatted_character_ids_keep_their_spelling(self):
        means = pd.DataFrame({"band": ["007", "   ", "A"], "score": [1., 2., 3.]})
        actual = sas_procs.transpose_id(means, "score", "band", "v_")
        self.assertEqual(actual.to_dict("records"), [{"_NAME_": "score", "v_007": 1., "v_A": 3.}])

    def test_colliding_column_names_cannot_overwrite_values(self):
        data = pd.DataFrame({"band": ["a", "A"], "score": [1., 2.]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            sas_procs.transpose_id(data, "score", "band", "v")


def kmeans_as_translated(in_df, grp):
    """%kmeans from Star_Macros.sas, step by step, the way a translation would call the plug-ins."""
    summary_score2 = in_df.copy()

    # proc univariate; output out=s1 pctlpre=P pctlpts=20 to 100 by 20;
    s1 = sas_procs.univariate_percentiles(summary_score2, "summary_score", range(20, 101, 20))

    # data s2: grp = 1 if .<summary_score<=P20, 2 if P20<summary_score<=P40, and so on.
    p = s1.iloc[0]
    score = summary_score2["summary_score"]
    s2 = summary_score2[["PROVIDER_ID", "summary_score"]].copy()
    s2["grp"] = np.select([score <= p["P20"], score <= p["P40"], score <= p["P60"], score <= p["P80"],
                           score > p["P80"]], [1, 2, 3, 4, 5], default=np.nan)

    # proc means median; class grp; -> s33
    s33 = s2.groupby("grp", as_index=False)["summary_score"].median()

    # proc fastclus maxc=5 converge=0 maxiter=1000 seed=s33; then again from those
    # centers with strict=1.
    seeds2 = sas_procs.fastclus(summary_score2, "summary_score", s33,
                                maxc=5, maxiter=1000, converge=0).cluster_centers
    run2 = sas_procs.fastclus(summary_score2, "summary_score", seeds2,
                              maxc=5, maxiter=1000, converge=0, strict=1)

    # Rank by mean, apply ABS, and retain unmatched BY groups as in SAS.
    results = sas_procs.rank_fastclus_rows(run2, "summary_score", absolute_cluster=True)
    return results.sort_values("PROVIDER_ID", kind="stable", na_position="first")[["PROVIDER_ID", grp, "star"]]


class TranslatedKmeansTests(unittest.TestCase):
    """With the plug-ins, a line-by-line translation of %kmeans gives SAS's stars."""

    def test_retained_thresholds_seed_both_passes_on_filtered_indexes(self):
        scores = [55., 7., 0., 3., 4., 0., 7., 0., 50., 5.]
        data = SasFrame({"PROVIDER_ID": [f"{i:03}" for i in reversed(range(10))],
                         "summary_score": scores, "peer": ["group A", None] * 5},
                        index=range(11, 31, 2))
        fastclus = sas_procs.fastclus
        passes = []

        def record_pass(frame, var, seed, **options):
            result = fastclus(frame, var, seed, **options)
            passes.append((seed.copy(), options, result))
            if len(passes) == 1:
                # Vary seed order to make the second pass's cluster numbers differ from stars.
                result.cluster_centers = result.cluster_centers.iloc[::-1].copy()
            return result

        with patch.object(sas_procs, "fastclus", side_effect=record_pass):
            result = kmeans_as_translated(data, "peer")
        first, strict = passes
        self.assertEqual(first[0]["grp"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(first[0]["summary_score"].tolist(), [0., 3., 4.5, 7., 52.5])
        self.assertEqual(first[1], {"maxc": 5, "maxiter": 1000, "converge": 0})
        self.assertEqual(strict[1], {**first[1], "strict": 1})
        pd.testing.assert_frame_equal(strict[0], first[2].cluster_centers)
        self.assertLess(strict[2].out["CLUSTER"].iloc[0], 0)
        expected = pd.DataFrame(data[["PROVIDER_ID", "peer"]]).assign(star=[5, 4, 1, 2, 3, 1, 4, 1, 5, 3])
        pd.testing.assert_frame_equal(pd.DataFrame(result).reset_index(drop=True),
                                      expected.sort_values("PROVIDER_ID").reset_index(drop=True))

    def test_row_key_survives_case_assignment_and_ranked_join_keeps_unmatched_center(self):
        data = SasFrame({"PROVIDER_ID": ["002", "003", "001", "004"], "score": [11., 0., 14., 0.],
                         "peer": ["peer A", "peer B", "peer A", None]})
        result = sas_procs.fastclus(data, "score", pd.DataFrame({"score": [10., 0., 100.]}),
                                    maxc=3, converge=0, maxiter=10, strict=1)
        self.assertEqual(list(result.cluster_centers), ["Cluster", "score"])
        rows = result.out.copy()
        self.assertEqual(list(rows), [*data, "CLUSTER", "DISTANCE"])
        self.assertEqual(rows["Cluster"].tolist(), [1, 2, -1, 2])
        rows["Cluster"] = rows["Cluster"].abs()
        self.assertNotIn("Cluster", rows.columns)
        ranked = result.cluster_centers.sort_values("score", kind="stable").assign(star=[1, 2, 3])
        with self.assertRaises(KeyError):
            pd.merge(rows, ranked, on="Cluster")
        with self.assertRaises(KeyError):
            rows.drop(columns=["CLUSTER"]).sort_values("Cluster")
        for label in ("Cluster", "CLUSTER"):
            ambiguous = ranked.assign(other=ranked["Cluster"]).rename(columns={"other": label})
            with self.assertRaisesRegex(ValueError, "multiple source columns"):
                project_output_columns(ambiguous, ["CLUSTER", "star"])

        lookup = project_output_columns(ranked, ["CLUSTER", "star"])
        joined = sas_procs.rank_fastclus_rows(result, "score", absolute_cluster=True)
        expected = pd.merge(rows, lookup, on="CLUSTER", how="outer", validate="many_to_one")
        pd.testing.assert_frame_equal(joined, pd.DataFrame(expected))
        self.assertEqual(result.out["CLUSTER"].tolist(), [1, 2, -1, 2])
        invalid = sas_procs.FastclusResult(ranked.assign(CLUSTER=ranked["Cluster"]), result.out, True)
        with self.assertRaisesRegex(ValueError, "sole key 'Cluster'"):
            sas_procs.rank_fastclus_rows(invalid, "score", absolute_cluster=True)
        ordered = joined.sort_values("PROVIDER_ID", na_position="first", kind="stable")
        output = project_output_columns(ordered, ["PROVIDER_ID", "peer", "star"])
        self.assertEqual(list(output), ["PROVIDER_ID", "peer", "star"])
        self.assertTrue(output.iloc[0, :2].isna().all())
        self.assertEqual(output["PROVIDER_ID"].iloc[1:].tolist(), ["001", "002", "003", "004"])
        self.assertEqual(output["peer"].iloc[1:4].tolist(), ["peer A", "peer A", "peer B"])
        self.assertTrue(pd.isna(output["peer"].iloc[-1]))
        self.assertEqual(output["star"].tolist(), [3, 2, 2, 1, 1])

    def test_every_star_matches_sas(self):
        star = data_io.load_sas_output("star_2025jul")
        rated = 0
        for peer_group, sas in star[star["report_indicator"] == 1].groupby("cnt_grp"):
            with self.subTest(peer_group=peer_group):
                ours = kmeans_as_translated(sas[["PROVIDER_ID", "summary_score", "cnt_grp"]], "cnt_grp")
                expected = sas.sort_values("PROVIDER_ID")
                self.assertEqual(list(ours["PROVIDER_ID"]), list(expected["PROVIDER_ID"]))
                np.testing.assert_array_equal(ours["star"].to_numpy(), expected["star"].to_numpy())
                rated += len(ours)
        self.assertEqual(rated, 2891)


class FastclusMatchesBaselineTests(unittest.TestCase):
    """The baseline's fastclus is pinned to all 6 runs printed in "SAS Output.htm"."""

    def test_same_centers_and_clusters_as_the_baseline(self):
        star = data_io.load_sas_output("star_2025jul")
        for peer_group in program2.PEER_GROUPS.values():
            with self.subTest(peer_group=peer_group):
                scores = star.loc[star["cnt_grp"] == peer_group, "summary_score"].to_numpy(dtype=float)
                data = pd.DataFrame({"summary_score": scores})
                seeds = program2.quintile_median_seeds(scores)

                run1 = sas_procs.fastclus(data, "summary_score", pd.DataFrame({"summary_score": seeds}),
                                          maxc=5, maxiter=1000, converge=0)
                run2 = sas_procs.fastclus(data, "summary_score", run1.cluster_centers,
                                          maxc=5, maxiter=1000, converge=0, strict=1)
                baseline1, _ = program2.fastclus(scores, seeds)
                baseline2, baseline_clusters = program2.fastclus(scores, baseline1, strict=1)

                np.testing.assert_array_equal(run1.cluster_centers["summary_score"], baseline1)
                np.testing.assert_array_equal(run2.cluster_centers["summary_score"], baseline2)
                np.testing.assert_array_equal(run2.out["CLUSTER"].abs() - 1, baseline_clusters)
                self.assertTrue(run1.converged and run2.converged)


class PercentileTests(unittest.TestCase):
    def test_percentile_between_two_values_takes_the_next_one(self):
        # n=8: P40 is at 3.2, so PCTLDEF=5 uses the 4th value. numpy's default gives 2.8.
        self.assertEqual(sas_procs.percentile(np.arange(8.0), 40), 3.0)

    def test_percentile_on_a_value_averages_it_with_the_next(self):
        # n=10: P20 is exactly at 2, so PCTLDEF=5 averages the 2nd and 3rd values.
        self.assertEqual(sas_procs.percentile(np.arange(10.0), 20), 1.5)

    def test_0_and_100_are_the_min_and_max(self):
        self.assertEqual(sas_procs.percentile([3.0, 1.0, 2.0], 0), 1.0)
        self.assertEqual(sas_procs.percentile([3.0, 1.0, 2.0], 100), 3.0)

    def test_missing_values_are_left_out(self):
        self.assertEqual(sas_procs.percentile([np.nan, 0.0, 1.0, 2.0, 3.0], 50), 1.5)

    def test_unsupported_percentiles_raise(self):
        for pct in (20.5, 101, -1):
            with self.subTest(pct=pct), self.assertRaises(NotImplementedError):
                sas_procs.percentile([1.0, 2.0], pct)

    def test_univariate_output_has_one_column_per_percentile(self):
        s1 = sas_procs.univariate_percentiles(pd.DataFrame({"x": np.arange(10.0)}), "x", range(20, 101, 20))
        self.assertEqual(list(s1.columns), ["P20", "P40", "P60", "P80", "P100"])
        self.assertEqual(s1.iloc[0].tolist(), [1.5, 3.5, 5.5, 7.5, 9.0])


class FastclusTests(unittest.TestCase):
    @staticmethod
    def run_fastclus(values, seeds, **options):
        options = {"maxc": len(seeds), "maxiter": 1000, "converge": 0, **options}
        return sas_procs.fastclus(pd.DataFrame({"x": values}), "x", pd.DataFrame({"x": seeds}), **options)

    def test_strict_outlier_is_left_out_of_the_mean_and_numbered_negative(self):
        result = self.run_fastclus([0.0, 0.0, 0.0, 9.0], [0.0, 100.0], strict=1)
        self.assertEqual(result.cluster_centers["x"].tolist(), [0.0, 100.0])  # 2.25 if the outlier counted
        self.assertEqual(result.out["CLUSTER"].tolist(), [1, 1, 1, -1])
        self.assertEqual(result.out["DISTANCE"].tolist(), [0.0, 0.0, 0.0, 9.0])

    def test_without_strict_the_outlier_moves_the_mean(self):
        result = self.run_fastclus([0.0, 0.0, 0.0, 9.0], [0.0, 100.0])
        self.assertEqual(result.cluster_centers["x"].tolist(), [2.25, 100.0])
        self.assertEqual(result.out["CLUSTER"].tolist(), [1, 1, 1, 1])

    def test_out_keeps_the_input_rows_and_columns(self):
        data = pd.DataFrame({"PROVIDER_ID": ["b", "a", "c"], "x": [5.0, 0.0, 6.0]}, index=[7, 8, 9])
        out = sas_procs.fastclus(data, "x", pd.DataFrame({"x": [0.0, 5.0]}),
                                 maxc=2, maxiter=1000, converge=0).out
        self.assertEqual(list(out.columns), ["PROVIDER_ID", "x", "CLUSTER", "DISTANCE"])
        self.assertEqual(list(out.index), [7, 8, 9])
        self.assertEqual(out["CLUSTER"].tolist(), [2, 1, 2])
        self.assertEqual(out["DISTANCE"].tolist(), [0.5, 0.0, 0.5])  # final centers are 0 and 5.5
        self.assertNotIn("CLUSTER", data)

    def test_maxiter_stops_before_convergence(self):
        result = self.run_fastclus([0.0, 1.0, 10.0, 11.0, 30.0], [0.0, 11.0], maxiter=1)
        self.assertFalse(result.converged)
        self.assertEqual(result.cluster_centers["x"].tolist(), [0.5, 17.0])

    def test_unsupported_options_raise(self):
        cases = {
            "SAS's default CONVERGE=0.02": {"converge": 0.02},
            "fewer seeds than MAXC": {"maxc": 3},
            "MAXITER=0": {"maxiter": 0},
            "negative STRICT": {"strict": -1},
        }
        for name, options in cases.items():
            with self.subTest(name), self.assertRaises(NotImplementedError):
                self.run_fastclus([0.0, 1.0, 2.0], [0.0, 2.0], **options)

    def test_unsupported_data_raises(self):
        cases = {
            "equal seeds": ([0.0, 1.0], [1.0, 1.0]),
            "missing value": ([0.0, np.nan], [0.0, 1.0]),
            "missing seed": ([0.0, 1.0], [0.0, np.nan]),
        }
        for name, (values, seeds) in cases.items():
            with self.subTest(name), self.assertRaises(NotImplementedError):
                self.run_fastclus(values, seeds)

    def test_more_than_one_var_raises(self):
        data = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
        with self.assertRaises(NotImplementedError):
            sas_procs.fastclus(data, ["x", "y"], data, maxc=2, maxiter=10, converge=0)

    def test_seed_must_be_a_dataframe(self):
        data = pd.DataFrame({"x": [0.0, 1.0]})
        with self.assertRaisesRegex(TypeError, "DATA and SEED must both be DataFrames"):
            sas_procs.fastclus(data, "x", data["x"], maxc=2, converge=0)


if __name__ == "__main__":
    unittest.main()
