"""Offline repair and history checks with reviewed fixtures and canned responses."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from src import generate_steps, migration_results, run_program
from src.measure_steps import (
    _add_character_filter_contracts, _add_macro_keep_contracts, _add_merge_key_contracts,
    _add_set_column_contracts, _add_sort_key_contracts,
)
from src.step_repair import run_steps_with_repair
from src.step_runner import generate_step_code, run_saved_steps
from src.translation_history import CandidateHistory
from tests.test_step_codegen import SequenceTranslator
from tests.test_step_runner import FakeTranslator, data_step, macro_step


class RuntimeRepairTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.plan = [data_step("s", inputs=(), outputs=())]

    def records(self, folder):
        history = CandidateHistory(folder)
        return history.store.read_run(history.run_id)

    def run_loop(self, replies, review):
        translator = SequenceTranslator(replies)
        report = run_steps_with_repair(self.plan, self.folder, reviewed=True,
                                       translator_factory=lambda: translator, review_repair=review)
        return report, translator

    def test_plain_sas_merge_rejects_both_key_spellings_before_repairing_the_consumer(self):
        merge = dict(data_step("merge", inputs=("WORK.L", "WORK.R"), outputs=("WORK.JOINED",)),
                     sas_type="data", sas_code="data joined; merge l r; by provider_id; run;")
        consumer = data_step("publish", inputs=("WORK.JOINED",), depends=["merge"])
        plan = [merge, consumer]
        _add_merge_key_contracts(plan)
        self.assertEqual(merge["merge_keys"], ["PROVIDER_ID"])
        for source in ("data joined; merge l(in=found) r; by provider_id; if found; run;",
                       "data joined; merge r l; by provider_id; run;"):
            altered = {k: v for k, v in merge.items() if k != "merge_keys"}
            altered["sas_code"] = source
            _add_merge_key_contracts([altered])
            self.assertNotIn("merge_keys", altered)
        initial = ("left = datasets['WORK.L']\nright = datasets['WORK.R']\n"
                   "outputs = {'WORK.JOINED': pd.merge(left, right, on='PROVIDER_ID', how='outer')}")
        ambiguous = initial.replace("on='PROVIDER_ID'", "left_on='PROVIDER_ID', right_on='provider_id'")
        corrected = initial.replace("pd.merge(left, right,", "left.merge(right,")
        publish = "outputs = {'WORK.B': project_output_columns(datasets['WORK.JOINED'], ['provider_id', 'score', 'flag'])}"
        generate_step_code(FakeTranslator({"merge": initial, "publish": publish}), plan, self.folder)
        repair = SequenceTranslator([ambiguous, corrected])
        select, approve = Mock(), Mock(return_value=True)
        report = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair, review_repair=approve,
            select_repair_target=select, initial_datasets={
                "WORK.L": pd.DataFrame({"PROVIDER_ID": ["001", "002"], "score": [1., 2.]}),
                "WORK.R": pd.DataFrame({"provider_id": ["002", "003"], "flag": [1., 0.]}),
            },
        )
        select.assert_not_called()
        self.assertEqual(approve.call_count, 2)
        first, second = repair.feedbacks
        self.assertIn("Align the exact key labels", first)
        self.assertNotIn("Use left_on=", first)
        self.assertIn("violates SAS MERGE BY columns", second)
        self.assertIn("'WORK.L': ['PROVIDER_ID'], 'WORK.R': ['provider_id']", second)
        self.assertIn("including unmatched rows", second)
        out = report["datasets"]["WORK.B"]
        self.assertEqual(out["provider_id"].tolist(), ["001", "002", "003"])
        self.assertEqual(out.loc[1, ["score", "flag"]].tolist(), [2., 1.])
        self.assertTrue(pd.isna(out["score"].iloc[2]))
        self.assertTrue(pd.isna(out["flag"].iloc[0]))
        rows = self.records(self.folder)
        self.assertEqual([r["result"]["status"] for r in rows if r["type"] == "outcome"
                          and r["result"]["id"] == "publish"], ["blocked", "blocked", "ok"])
        self.assertEqual([r["step_ids"] for r in rows if r["type"] == "repair_request"], [["merge"], ["merge"]])
        self.assertEqual(len({r["candidates"]["publish"] for r in rows if r["type"] == "execution_started"}), 1)

    def test_projection_reports_ambiguity_already_present_in_declared_input(self):
        source = "outputs = {'WORK.B': project_output_columns(datasets['WORK.A'], ['Provider_ID'])}"
        plan = [data_step("s")]
        generate_step_code(FakeTranslator({"s": source}), plan, self.folder)
        review = Mock(return_value=None)
        report = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=Mock(), review_repair=Mock(),
            select_repair_target=review,
            initial_datasets={"WORK.A": pd.DataFrame({"PROVIDER_ID": ["001"], "provider_id": ["002"]})},
        )
        self.assertEqual(report["repair_status"], "REVIEW_REQUIRED")
        evidence = review.call_args.args[1]
        self.assertIn("Projection key matches in the step's declared inputs: {'WORK.A': ['PROVIDER_ID', 'provider_id']}",
                      evidence)
        self.assertNotIn("recommendation", review.call_args.kwargs)
        self.assertNotIn("001", evidence)

    def test_plain_set_requires_known_macro_columns_and_repairs_the_actual_producer(self):
        first = data_step("a", inputs=(), outputs=("WORK.A",))
        second = data_step("b", inputs=(), outputs=("WORK.B",))
        first["macro_keep_columns"] = {"WORK.A": ["ID", "peer", "star"]}
        second["macro_keep_columns"] = {"WORK.B": ["id", "PEER", "Star"]}
        stack = dict(data_step("stack", inputs=("WORK.A", "WORK.B"), outputs=("WORK.BOTH",), depends=["a", "b"]),
                     sas_type="data", sas_code="data both; set a b; run;")
        consumer = data_step("star_out", inputs=("WORK.BOTH",), outputs=("WORK.OUT",), depends=["stack"])
        plan = [first, second, stack, consumer]
        _add_set_column_contracts(plan)
        self.assertEqual(stack["set_columns"], {"WORK.BOTH": ["ID", "peer", "star"]})
        for source in ("data both; set a b; keep ID; run;", "data both; set b a; run;",
                       "data both; set a b (keep=ID); run;", "data both; merge a b; by ID; run;"):
            variant = {k: v for k, v in stack.items() if k != "set_columns"}
            variant["sas_code"] = source
            _add_set_column_contracts([first, second, variant])
            self.assertNotIn("set_columns", variant)

        fixed = ("cols = ['ID', 'peer', 'star']\n"
                 "combined = pd.concat([project_output_columns(datasets[n], cols) for n in "
                 "('WORK.A', 'WORK.B')], ignore_index=True)\noutputs = {'WORK.BOTH': combined}")
        broken = fixed.replace("'WORK.BOTH': combined", "'WORK.BOTH': project_output_columns(combined, ['ID'])")
        source = {"a": "outputs = {'WORK.A': pd.DataFrame({'ID': ['001', '001'], 'peer': ['A', None], 'star': [1, 2]})}",
                  "b": "outputs = {'WORK.B': pd.DataFrame({'id': ['002'], 'PEER': ['B'], 'Star': [4]})}",
                  "stack": broken,
                  "star_out": "outputs = {'WORK.OUT': project_output_columns(datasets['WORK.BOTH'], ['ID', 'peer', 'star'])}"}
        generate_step_code(FakeTranslator(source), plan, self.folder)
        repair = FakeTranslator({"stack": fixed})
        select, review = Mock(), Mock(return_value=True)
        report = run_steps_with_repair(plan, self.folder, reviewed=True, translator_factory=lambda: repair,
                                       review_repair=review, select_repair_target=select)
        select.assert_not_called()
        review.assert_called_once()
        self.assertIn("lacks SAS SET columns ['PEER', 'STAR']", repair.feedback)
        self.assertIn("BY list specifies only the sort keys", repair.feedback)
        result = report["datasets"]["WORK.OUT"]
        self.assertEqual(list(result), ["ID", "peer", "star"])
        self.assertEqual(result["ID"].tolist(), ["001", "001", "002"])
        self.assertEqual(result["star"].tolist(), [1, 2, 4])
        self.assertTrue(pd.isna(result["peer"].iloc[1]))
        rows = self.records(self.folder)
        first_run, second_run = [r["candidates"] for r in rows if r["type"] == "execution_started"]
        self.assertEqual([k for k in first_run if first_run[k] != second_run[k]], ["stack"])
        request, = [r for r in rows if r["type"] == "repair_request"]
        self.assertEqual(request["previous_candidate_id"], first_run["stack"])

    def test_wrong_character_filter_fails_the_producer_and_replays_the_consumer(self):
        choose = {**data_step("choose"), "sas_type": "data",
                  "sas_code": "/* keep the prefix */ data b; set a; if peer='1) active  group   '; run;"}
        rate = data_step("rate", inputs=("WORK.B",), outputs=("WORK.C",), depends=["choose"])
        plan = [choose, rate]
        _add_character_filter_contracts(plan)
        self.assertEqual(choose["character_filter"], {"column": "peer", "literal": "1) active  group   "})
        inputs = {"WORK.A": pd.DataFrame({"PEER": ["1) active  group  ", "active  group", " 1) active  group",
                                                  None], "score": [2., 3., 5., 7.]})}
        fixed = ("df = datasets['WORK.A']\n"
                 "outputs = {'WORK.B': df[df['peer'].str.rstrip(' ') == '1) active  group']}")
        invalid = fixed.replace("'1) active  group'", "'active group'")
        code = {"choose": invalid,
                "rate": "data = datasets['WORK.B']\n"
                        "s = sas_procs.univariate_percentiles(data, 'score', [50])\n"
                        "outputs = {'WORK.C': s}"}
        generate_step_code(FakeTranslator(code), plan, self.folder)
        repair = FakeTranslator({"choose": fixed})
        select = Mock(return_value="choose")
        approve = Mock(return_value=True)
        report = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair, review_repair=approve,
            select_repair_target=select, initial_datasets=inputs,
        )
        self.assertEqual(select.call_args.args[2], {"choose": 2})
        self.assertIn("matches 1 of 4 rows in WORK.A; WORK.B returned 0", repair.feedback)
        approve.assert_called_once()
        self.assertEqual([r["status"] for r in report["steps"]], ["ok", "ok"])
        self.assertEqual(report["datasets"]["WORK.C"]["P50"].tolist(), [2.])
        records = self.records(self.folder)
        first, last = [r["candidates"] for r in records if r["type"] == "execution_started"]
        self.assertEqual([s for s in first if first[s] != last[s]], ["choose"])
        self.assertEqual([r["step_ids"] for r in records if r["type"] == "repair_request"], [["choose"]])
        self.assertEqual([r["result"]["status"] for r in records if r["type"] == "outcome"],
                         ["failed", "blocked", "ok", "ok"])

    def test_univariate_input_evidence_does_not_assume_upstream_attribution(self):
        macro = macro_step()
        producer = data_step("produce")
        caller = data_step("call", inputs=("WORK.B",), outputs=("WORK.C",), depends=["produce", "double_macro"])
        plan = [macro, producer, caller]
        for name, scores, macro_filter, analysis, published in (
            ("empty", [], "", "0 rows, column 'score' dtype float64, 0 nonmissing", "0 rows"),
            ("missing", [None, None], "", "2 rows, column 'score' dtype float64, 0 nonmissing", "2 rows"),
            ("consumer_filter", [1., 2.], "df = df.iloc[:0]\n    ", "0 rows, column 'score'", "2 rows"),
        ):
            with self.subTest(name=name):
                folder = self.folder / name
                code = {
                    "double_macro": "def double(df):\n    " + macro_filter
                                    + "return sas_procs.univariate_percentiles(df.copy(), 'score', [50])",
                    "produce": "outputs = {'WORK.B': datasets['WORK.A']}",
                    "call": "outputs = {'WORK.C': double(datasets['WORK.B'])}",
                }
                generate_step_code(FakeTranslator(code), plan, folder)
                select = Mock(return_value=None)
                factory = Mock()
                report = run_steps_with_repair(
                    plan, folder, reviewed=True, translator_factory=factory, review_repair=Mock(),
                    select_repair_target=select, initial_datasets={"WORK.A": pd.DataFrame({"score": pd.Series(scores, dtype=float)})},
                )
                factory.assert_not_called()
                self.assertEqual(report["repair_status"], "REVIEW_REQUIRED")
                self.assertEqual(select.call_args.args[2], {"call": 2, "double_macro": 2})
                self.assertEqual(select.call_args.kwargs, {})
                error = report["steps"][-1]["error"]
                self.assertIn("UNIVARIATE analysis input: " + analysis, error)
                self.assertIn("Declared input WORK.B (producer: produce): " + published, error)

    def test_percentile_and_seed_failures_carry_retention_evidence_into_macro_repair(self):
        header = ("def double(df):\n"
                  "    p = sas_procs.univariate_percentiles(df, 'score', [50]).iloc[0]['P50']\n")
        group = ("    limits = {0: p}\n"
                 "    groups = [int(x <= limits.get(i)) for i, x in df['score'].items()]\n")
        guarded = group.replace("int(x <= limits.get(i))", "int(x <= limits[i]) if i in limits else None")
        body = ("    seeds = df.assign(group=groups).groupby('group', as_index=False)['score'].median()\n"
                "    return sas_procs.fastclus(df, 'score', seeds, maxc=2, converge=0).out")
        fixed = header + "    groups = df['score'] > p\n" + body
        plan = [macro_step(), data_step("call", outputs=("WORK.OUT",), depends=["double_macro"])]
        generate_step_code(FakeTranslator({"double_macro": header + group + body,
                                           "call": "outputs = {'WORK.OUT': double(datasets['WORK.A'])}"}),
                           plan, self.folder)
        repair = Mock()
        repair.translate_macro_definition.side_effect = [header + guarded + body, fixed]
        report = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair, review_repair=lambda *_: True,
            select_repair_target=lambda *_: "double_macro",
            initial_datasets={"WORK.A": pd.DataFrame({"score": [1., 2., 10., 11.]}, index=[8, 12, 14, 29])},
        )
        self.assertEqual(report["counts"]["ok"], 2)
        self.assertEqual(report["datasets"]["WORK.OUT"]["CLUSTER"].tolist(), [1, 1, 2, 2])
        first, second = [call.kwargs["feedback"] for call in repair.translate_macro_definition.call_args_list]
        self.assertIn("NoneType", first)
        self.assertIn("must have exactly MAXC=2 seeds, got 0", second)
        self.assertIn("Earlier failure with the same other candidates", second)
        for feedback in (first, second):
            self.assertIn("retains its thresholds for every observation", feedback)
            self.assertIn("never invent seeds", feedback)
            self.assertNotIn("FASTCLUS output labels are exact", feedback)

    def test_final_macro_keep_checks_return_before_downstream_and_redirects_repair(self):
        macro = {**macro_step(), "outputs": ["<out macro parameter>"],
                 "sas_code": ("%macro double(source=,out=,group=); "
                              "data tmp; set &source; rating=1; run; "
                              "proc sort data=tmp; by id; run; "
                              "data &out; set tmp(keep=id rating &group); run; %mend;")}
        caller = {**data_step("publish", depends=["double_macro"]), "sas_type": "macro_call",
                  "sas_code": "%double(source=a,out=b,group=peer);"}
        consumer = data_step("combine", inputs=("WORK.B",), outputs=("WORK.C",), depends=["publish"])
        plan = [macro, caller, consumer]
        _add_macro_keep_contracts(plan)
        self.assertEqual(caller["macro_keep_columns"], {"WORK.B": ["id", "rating", "peer"]})
        self.assertEqual(caller["macro_keep_observation"]["preserve"], ["id", "peer"])

        direct = "result = double(datasets['WORK.A'], 'peer')\noutputs = {'WORK.B': result}"
        good = ("def double(df, group):\n"
                "    return project_output_columns(df.assign(rating=1), ['ID', group, 'rating'])")
        omitted = ("def double(df, group):\n"
                   "    return df.assign(rating=1)[[c for c in ['id', 'rating', group] if c in df.columns or c == 'rating']]")
        wrong_peer = good.replace("df.assign(rating=1)", "df.assign(rating=1).assign(peer=2)")
        missing_id = good.replace("df.assign(rating=1)", "df.assign(rating=1).assign(ID=pd.NA)")
        duplicate = good.replace("return project_output_columns(df.assign(rating=1), ['ID', group, 'rating'])",
                                 "return pd.DataFrame(df).assign(rating=1, id=df['ID'])")
        inputs = pd.DataFrame({"ID": ["001", "002"], "peer": ["P1 ", "P2 "]})
        for label, macro_source, caller_source, empty, target, diagnostic in (
            ("omitted", omitted, direct, False, "double_macro", "lacks SAS macro KEEP columns ['ID']"),
            ("overwritten_peer", wrong_peer, direct, False, "double_macro", "invalid preserved values"),
            ("fabricated_id", missing_id, direct, False, "double_macro", "invalid preserved values"),
            ("ambiguous_case", duplicate, direct, False, "double_macro", "ambiguous required names"),
            ("caller_drop", good, direct.replace("result}", "result.drop(columns='ID', inplace=True) or result}"),
             False, "publish", "caller changed a conforming macro result"),
            ("wrong_actual_input", omitted, direct.replace("datasets['WORK.A']", "datasets['WORK.A'].iloc[:0]"),
             False, None, "lacks SAS macro KEEP columns"),
            ("empty_keeps_schema", good, direct, True, None, None),
            ("empty_lacks_schema", omitted, direct, True, "double_macro", "lacks SAS macro KEEP columns"),
        ):
            with self.subTest(label=label):
                folder = self.folder / label
                source = inputs.iloc[:0] if empty else inputs
                code = {"double_macro": macro_source, "publish": caller_source,
                        "combine": "outputs = {'WORK.C': datasets['WORK.B'].copy()}"}
                generate_step_code(FakeTranslator(code), plan, folder)
                select = Mock(return_value=None)
                review = Mock(return_value=True)
                repairs = FakeTranslator({"double_macro": good, "publish": direct})
                report = run_steps_with_repair(
                    plan, folder, reviewed=True, translator_factory=lambda: repairs, review_repair=review,
                    select_repair_target=select, initial_datasets={"WORK.A": source},
                )
                rows = self.records(folder)
                requests = [r for r in rows if r["type"] == "repair_request"]
                if diagnostic:
                    first, = [r for r in rows if r["type"] == "outcome"
                              and r["result"]["id"] == "publish" and r["result"]["status"] == "failed"]
                    self.assertIn(diagnostic, first["result"]["error"])
                    self.assertTrue(any(r["type"] == "outcome" and r["result"]["id"] == "combine"
                                        and r["result"]["status"] == "blocked" for r in rows))
                if target:
                    select.assert_not_called()
                    review.assert_called_once()
                    repair, = requests
                    self.assertEqual(repair["step_ids"], [target])
                    first, last = [r["candidates"] for r in rows if r["type"] == "execution_started"]
                    self.assertEqual([s for s in first if first[s] != last[s]], [target])
                else:
                    self.assertFalse(requests)
                    review.assert_not_called()
                if label == "wrong_actual_input":
                    select.assert_called_once()
                    self.assertFalse(select.call_args.kwargs)
                    self.assertEqual(report["repair_status"], "REVIEW_REQUIRED")
                else:
                    self.assertEqual([r["status"] for r in report["steps"]], ["ok", "ok", "ok"])
                    result = report["datasets"]["WORK.C"]
                    self.assertEqual(list(result), ["ID", "peer", "rating"])
                    self.assertEqual(result["ID"].tolist(), source["ID"].tolist())
                    self.assertEqual(result["peer"].tolist(), source["peer"].tolist())

    def test_duplicate_cluster_key_diagnostic_requires_a_witnessed_duplicate(self):
        source = ("def double(df):\n    centers = df.assign(cluster_2=df['Cluster'])\n"
                  "    centers = centers.rename(columns={'cluster_2': 'Cluster'})\n"
                  "    return centers.sort_values('Cluster')")
        plan = [macro_step(), data_step(depends=["double_macro"])]
        generate_step_code(FakeTranslator({"double_macro": source, "call_double":
            "outputs = {'WORK.B': double(datasets['WORK.A'])}"}), plan, self.folder)
        select = Mock(return_value=None)
        report = run_steps_with_repair(plan, self.folder, reviewed=True, translator_factory=Mock(), review_repair=Mock(),
                                       select_repair_target=select,
                                       initial_datasets={"WORK.A": pd.DataFrame({"Cluster": [1]})})
        self.assertIn("duplicate labels for 'Cluster'", report["steps"][-1]["error"])
        self.assertFalse(select.call_args.kwargs)

    def test_macro_keep_contract_targets_only_a_proven_caller_projection(self):
        macro = {**macro_step(), "outputs": ["<out macro parameter>"],
                 "sas_code": "%macro double(source,out); data &out.(keep=id indicator); set &source.; run; %mend;"}
        caller = {**data_step("publish", depends=["double_macro"]),
                  "sas_type": "macro_call", "sas_code": "%double(work.a,work.b);"}
        consumer = data_step("consumer", inputs=("WORK.B",), outputs=("WORK.C",), depends=["publish"])
        plan = [macro, caller, consumer]
        _add_macro_keep_contracts(plan)
        self.assertEqual({"WORK.B": ["id", "indicator"]}, caller["macro_keep_columns"])
        direct = "outputs = {'WORK.B': double(datasets['WORK.A'])}"
        projected = ("result = double(datasets['WORK.A'])\n"
                     "outputs = {'WORK.B': project_output_columns(result, ['id'])}")
        for label, publish, statuses, auto in (
            ("indicator", direct, ["ok", "ok", "ok"], False),
            ("Indicator", direct, ["ok", "ok", "ok"], False),
            ("Indicator", projected, ["ok", "failed", "blocked"], True),
            ("other", projected, ["ok", "failed", "blocked"], False),
        ):
            with self.subTest(label=label, publish=publish):
                folder = Path(tempfile.mkdtemp(dir=self.folder))
                code = {"double_macro": f"def double(df): return df[['id', {label!r}]]",
                        "publish": publish,
                        "consumer": "outputs = {'WORK.C': datasets['WORK.B'].loc[lambda df: df['indicator'] == 1]}"}
                generate_step_code(FakeTranslator(code), plan, folder)
                repair = FakeTranslator({"publish": direct})
                select, review = Mock(return_value=None), Mock(return_value=True)
                report = run_steps_with_repair(
                    plan, folder, reviewed=True, translator_factory=lambda: repair, review_repair=review,
                    select_repair_target=select,
                    initial_datasets={"WORK.A": pd.DataFrame({"id": ["a", "b"], label: [1, 0]})},
                )
                events = self.records(folder)
                first = next(x for x in events if x["type"] == "execution_started")
                first_statuses = {x["result"]["id"]: x["result"]["status"] for x in events
                                  if x["type"] == "outcome" and x["execution_id"] == first["execution_id"]}
                self.assertEqual(statuses, [first_statuses[step["id"]] for step in plan])
                requests = [x for x in events if x["type"] == "repair_request"]
                if auto:
                    select.assert_not_called()
                    review.assert_called_once()
                    self.assertEqual(["publish"], requests[0]["step_ids"])
                    self.assertIn("project_output_columns dropped these required columns", requests[0]["feedback"])
                    self.assertIn("['INDICATOR']", requests[0]["feedback"])
                    final = [x for x in events if x["type"] == "execution_started"][-1]
                    self.assertEqual({"publish"}, {step for step in first["candidates"]
                                                  if first["candidates"][step] != final["candidates"][step]})
                    self.assertEqual(["ok", "ok", "ok"], [x["status"] for x in report["steps"]])
                    self.assertEqual(["a"], report["datasets"]["WORK.C"]["id"].tolist())
                elif "failed" in statuses:
                    self.assertEqual("REVIEW_REQUIRED", report["repair_status"])
                    self.assertEqual({"publish": 2, "double_macro": 2}, select.call_args.args[2])
                    self.assertFalse(select.call_args.kwargs)
                    self.assertEqual([], requests)
                    review.assert_not_called()
                else:
                    select.assert_not_called()
                    self.assertEqual([], requests)

    def test_direct_plain_pandas_column_attribution_requires_unique_actual_label(self):
        self.plan = [data_step("consume", outputs=("WORK.O",))]
        broken = ("frame = pd.DataFrame(datasets['WORK.A'])\n"
                  "outputs = {'WORK.O': pd.DataFrame({'result': frame['indicator']})}")
        corrected = broken.replace("frame['indicator']", "frame['Indicator']")
        for data, automatic in (({"Indicator": [1]}, True),
                                ({"Indicator": [1], "INDICATOR": [0]}, False),
                                ({"other": [1]}, False)):
            with self.subTest(columns=list(data)):
                folder = Path(tempfile.mkdtemp(dir=self.folder))
                generate_step_code(FakeTranslator({"consume": broken}), self.plan, folder)
                select = Mock(return_value=None)
                report = run_steps_with_repair(
                    self.plan, folder, reviewed=True, translator_factory=lambda: SequenceTranslator([corrected]),
                    review_repair=Mock(return_value=True), select_repair_target=select,
                    initial_datasets={"WORK.A": pd.DataFrame(data)},
                )
                if automatic:
                    select.assert_not_called()
                    self.assertEqual("ok", report["steps"][0]["status"])
                    request = next(x for x in self.records(folder) if x["type"] == "repair_request")
                    self.assertIn("unique SAS-equivalent column is 'Indicator'", request["feedback"])
                else:
                    select.assert_called_once()
                    self.assertEqual("REVIEW_REQUIRED", report["repair_status"])
                    self.assertFalse(select.call_args.kwargs)

    def test_sort_key_contract_distinguishes_case_from_missing_schema(self):
        producer = data_step("produce", outputs=("WORK.RESULT",))
        sort = {**data_step("sort", inputs=("WORK.RESULT",), outputs=("WORK.RESULT",), depends=["produce"]),
                "sas_type": "proc sort", "sas_code": "proc sort data=result; by Provider_ID; run;"}
        plan = [producer, sort]
        _add_sort_key_contracts(plan)
        sorter = "outputs = {'WORK.RESULT': datasets['WORK.RESULT'].sort_values(by=['PROVIDER_ID'])}"
        for case, frame, passes in (
            ("uppercase", "pd.DataFrame({'PROVIDER_ID': ['b', 'a']})", True),
            ("empty_with_key", "pd.DataFrame(columns=['provider_id'])", True),
            ("empty_without_key", "pd.DataFrame()", False),
            ("populated_without_key", "pd.DataFrame({'score': [1]})", False),
        ):
            with self.subTest(case=case):
                folder = self.folder / case
                generate_step_code(FakeTranslator({"produce": "outputs = {'WORK.RESULT': " + frame + "}",
                                                   "sort": sorter}), plan, folder)
                factory, select = Mock(), Mock(return_value=None)
                report = run_steps_with_repair(
                    plan, folder, reviewed=True, translator_factory=factory, review_repair=Mock(),
                    select_repair_target=select, initial_datasets={"WORK.A": pd.DataFrame()},
                )
                if passes:
                    self.assertEqual([s["status"] for s in report["steps"]], ["ok", "ok"])
                    select.assert_not_called()
                else:
                    self.assertEqual([s["status"] for s in report["steps"]], ["failed", "blocked"])
                    self.assertEqual(report["steps"][1]["blocked_by"], ["produce"])
                    self.assertIn("lacks SAS BY columns ['PROVIDER_ID'] required by sort", report["steps"][0]["error"])
                    self.assertIn("['score']" if case.startswith("populated") else "shown): []",
                                  report["steps"][0]["error"])
                    self.assertEqual(report["repair_status"], "REVIEW_REQUIRED")
                    self.assertEqual(select.call_args.args[0], "produce")
                factory.assert_not_called()

    def test_sort_key_failure_routes_review_to_producer_and_linked_macro(self):
        producer = data_step("produce", outputs=("WORK.RESULT",), depends=["double_macro"])
        sort = {**data_step("sort", inputs=("WORK.RESULT",), outputs=("WORK.RESULT",), depends=["produce"]),
                "sas_type": "proc sort", "sas_code": "proc sort data=work.result; by provider_id; run;"}
        plan = [macro_step(), producer, sort, data_step("unrelated", inputs=(), outputs=())]
        _add_sort_key_contracts(plan)
        broken = ("def double(df):\n"
                  "    keep = ['provider_id', 'score']\n"
                  "    return df[[column for column in keep if column in df.columns]]")
        fixed = "def double(df): return df[['provider_id', 'score']]"
        code = {"double_macro": broken, "produce": "outputs = {'WORK.RESULT': double(datasets['WORK.A'])}",
                "sort": "outputs = {'WORK.RESULT': datasets['WORK.RESULT'].sort_values('PROVIDER_ID')}",
                "unrelated": "outputs = {}"}
        for allow_replacement in (False, True):
            with self.subTest(allow_replacement=allow_replacement):
                folder = self.folder / str(allow_replacement)
                generate_step_code(FakeTranslator(code), plan, folder)
                review = Mock(return_value=allow_replacement)
                repair = Mock()
                repair.translate_macro_definition.side_effect = [broken, fixed]
                select = Mock(return_value="double_macro")
                report = run_steps_with_repair(
                    plan, folder, reviewed=True, translator_factory=lambda: repair, review_repair=review,
                    select_repair_target=select,
                    initial_datasets={"WORK.A": pd.DataFrame({"PROVIDER_ID": ["b", "a"], "score": [2, 1]})},
                )
                select.assert_called_once()
                self.assertEqual(select.call_args.args[2], {"produce": 2, "double_macro": 2})
                self.assertEqual(select.call_args.kwargs, {})
                self.assertIn("['score']", select.call_args.args[1])
                self.assertIn("Matching columns in declared inputs: {'WORK.A': ['PROVIDER_ID']}", select.call_args.args[1])
                self.assertEqual(repair.translate_macro_definition.call_count, 2)
                self.assertIn("byte-identical", repair.translate_macro_definition.call_args.kwargs["feedback"])
                review.assert_called_once()
                repair.translate_step.assert_not_called()
                records = self.records(folder)
                executions = [r for r in records if r["type"] == "execution_started"]
                self.assertEqual(migration_results.repair_attempt_counts(records), {"double_macro": 2})
                if allow_replacement:
                    self.assertEqual(len(executions), 2)
                    self.assertEqual(report["datasets"]["WORK.RESULT"]["PROVIDER_ID"].tolist(), ["a", "b"])
                    for name in ("produce", "sort", "unrelated"):
                        self.assertEqual(executions[0]["candidates"][name], executions[1]["candidates"][name])
                else:
                    self.assertEqual(len(executions), 1)
                    self.assertEqual(report["repair_status"], "REVIEW_REQUIRED")

    def test_repair_and_export_evidence_for_both_programs(self):
        for program, broken in [(0, "data_work_all_data_2025jul"), (2, "call_report")]:
            with self.subTest(program=program):
                folder = self.folder / str(program)
                fixture = run_program.ROOT / "tests" / "fixtures" / f"program{program}_generated"
                code = {p.stem: p.read_text(encoding="utf-8") for p in fixture.glob("*.py")}
                initial = FakeTranslator({**code, broken: "raise ValueError('injected runtime error')"})
                repair = FakeTranslator(code)
                args = [str(program), "--code-dir", str(folder)]
                with contextlib.redirect_stdout(io.StringIO()):
                    generate_steps.main(args, translator=initial)
                    with patch.object(run_program, "_repair_translator", return_value=repair), \
                         patch.object(run_program, "_review_repair", return_value=True) as review:
                        self.assertEqual(run_program.main([*args, "--reviewed", "--repair"]), 0)
                review.assert_called_once()
                self.assertIn("injected runtime error", repair.feedback)
                records = self.records(folder)
                self.assertIs(records[0]["metadata"]["repair_history"], True)
                self.assertEqual(records[0]["metadata"]["program"], program)
                request, = [r for r in records if r["type"] == "repair_request"]
                self.assertEqual(request["step_ids"], [broken])
                first, fixed = [r for r in records if r["type"] == "candidate" and r["step_id"] == broken]
                self.assertEqual(first["origin"], "generated")
                self.assertEqual(fixed["previous_candidate_id"], first["record_id"])
                self.assertEqual(fixed["repair_request_id"], request["record_id"])
                outcomes = [r for r in records if r["type"] == "outcome"]
                self.assertEqual([r["result"]["status"] for r in outcomes if r["candidate_id"] == first["record_id"]], ["failed"])
                self.assertEqual([r["result"]["status"] for r in outcomes if r["candidate_id"] == fixed["record_id"]], ["ok"])
                blocked = [r for r in outcomes if r["result"]["status"] == "blocked"]
                self.assertTrue(blocked)
                for r in blocked:
                    self.assertTrue(any(o["candidate_id"] == r["candidate_id"] and o["result"]["status"] == "ok"
                                        for o in outcomes))
                finished = records[-1]
                self.assertEqual((finished["type"], finished["status"]), ("run_finished", "PASS"))
                self.assertEqual(set(finished["outputs"]), set(run_program.PROGRAM_OUTPUTS[program]))
                self.assertTrue(all(o["status"] == "PASS" for o in finished["outputs"].values()))

    def test_syntax_and_runtime_requests_share_budget_across_replays(self):
        generate_step_code(SequenceTranslator(["bad syntax", "1 / 0"]), self.plan, self.folder)
        report, translator = self.run_loop(["1 / 0"], lambda step, code: True)
        self.assertEqual(report["counts"]["failed"], 1)
        self.assertEqual(len(translator.feedbacks), 1)
        self.assertIn("ZeroDivisionError", translator.feedbacks[0])
        factory = Mock(side_effect=AssertionError("budget exhausted"))
        run_steps_with_repair(self.plan, self.folder, reviewed=True,
                              translator_factory=factory, review_repair=Mock())
        factory.assert_not_called()
        records = self.records(self.folder)
        self.assertEqual(sum(r["type"] == "repair_request" for r in records), 2)
        first, second, third = [r for r in records if r["type"] == "candidate"]
        self.assertEqual(second["previous_candidate_id"], first["record_id"])
        self.assertEqual(third["previous_candidate_id"], second["record_id"])
        self.assertEqual(next(r for r in records if r["type"] == "generation_error")["candidate_id"], first["record_id"])

    def test_caller_repairs_get_only_the_linked_macro_source(self):
        definitions = [
            {**macro_step(), "id": f"{name}_macro", "sas_code": f"%macro {name}(); %mend;"}
            for name in ("nation_avg", "kmeans", "unrelated")
        ]
        callers = [data_step("avg", outputs=("WORK.AVG",), depends=["nation_avg_macro"]),
                   data_step("cluster", outputs=("WORK.CLUSTER",), depends=["kmeans_macro"])]
        plan = definitions + callers
        code = {
            "nation_avg_macro": "def nation_avg(df, out):\n"
                                "    return {out: pd.DataFrame({'avg': [df['score'].mean()]})}",
            "kmeans_macro": "def kmeans(df, var):\n"
                            "    return sas_procs.univariate_percentiles(df, var, [20])",
            "unrelated_macro": "def unrelated():\n    return 'unrelated source'",
            "avg": "outputs = {'WORK.AVG': nation_avg(datasets['WORK.A'], 'avg')}",
            "cluster": "outputs = {'WORK.CLUSTER': kmeans(datasets['WORK.A'], ['score'])}",
        }
        translator = FakeTranslator(code)
        generate_step_code(translator, plan, self.folder)
        self.assertIsNone(translator.feedback)
        fixes = {
            "avg": "outputs = {'WORK.AVG': nation_avg(datasets['WORK.A'], 'avg')['avg']}",
            "cluster": "outputs = {'WORK.CLUSTER': kmeans(datasets['WORK.A'], 'score')}",
        }
        repair = Mock()
        repair.translate_step.side_effect = lambda step, *args, **kwargs: fixes[step["id"]]
        review = Mock(return_value=True)
        result = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair, review_repair=review,
            initial_datasets={"WORK.A": pd.DataFrame({"score": [2, 4, 6]})},
        )
        self.assertEqual(result["counts"]["ok"], len(plan))
        self.assertEqual(result["datasets"]["WORK.AVG"]["avg"].tolist(), [4])
        self.assertEqual(result["datasets"]["WORK.CLUSTER"]["P20"].tolist(), [2])
        self.assertEqual(review.call_count, 2)
        repair.translate_macro_definition.assert_not_called()
        records = self.records(self.folder)
        originals = {r["step_id"]: r["record_id"] for r in records
                     if r["type"] == "candidate" and r["origin"] == "generated"}
        requests = [r for r in records if r["type"] == "repair_request"]
        self.assertEqual(len(requests), 2)
        for request, call, (step, macro, error) in zip(requests, repair.translate_step.call_args_list, [
            ("avg", "nation_avg_macro", "are not DataFrames. Got {'WORK.AVG': 'dict'}"),
            ("cluster", "kmeans_macro", "generated code failed: ValueError:"),
        ], strict=True):
            self.assertEqual(request["step_ids"], [step])
            self.assertEqual(call.args[0]["id"], step)
            self.assertEqual(request["macro_candidates"], {macro: originals[macro]})
            self.assertEqual(request["previous_candidate_id"], originals[step])
            self.assertEqual(request["feedback"], call.kwargs["feedback"])
            self.assertIn(error, request["feedback"])
            self.assertIn(code[step], request["feedback"])
            self.assertIn(code[macro], request["feedback"])
            self.assertNotIn(code["unrelated_macro"], request["feedback"])
            self.assertNotIn(code["kmeans_macro" if macro == "nation_avg_macro" else "nation_avg_macro"],
                             request["feedback"])
            replacement, = [r for r in records if r["type"] == "candidate"
                            and r.get("repair_request_id") == request["record_id"]]
            self.assertEqual(replacement["previous_candidate_id"], originals[step])

    def test_error_inside_shared_macro_identifies_source_and_preserves_repair_policy(self):
        caller = "outputs = {'WORK.OUT': double(datasets['WORK.A'])}"
        macro = ("def double(df):\n"
                 "    return sas_procs.fastclus(df, ['score'], df, maxc=2, converge=0).out")
        plan = [macro_step(), data_step("call", outputs=("WORK.OUT",), depends=["double_macro"])]
        generate_step_code(FakeTranslator({"double_macro": macro, "call": caller}), plan, self.folder)
        repair = Mock()
        repair.translate_step.return_value = caller
        report = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair,
            review_repair=lambda *_: True, initial_datasets={"WORK.A": pd.DataFrame({"score": [1, 2]})},
        )
        self.assertEqual([(row["id"], row["status"]) for row in report["steps"]],
                         [("double_macro", "ok"), ("call", "failed")])
        self.assertEqual(repair.translate_step.call_count, 2)
        repair.translate_macro_definition.assert_not_called()
        for call in repair.translate_step.call_args_list:
            feedback = call.kwargs["feedback"]
            self.assertIn("NotImplementedError: VAR must be one column name (str), got list.", feedback)
            self.assertIn("generated code: call:1 -> double_macro:2", feedback)

    def test_reviewer_repairs_shared_macro_then_separately_repairs_bad_caller_argument(self):
        plan = [
            macro_step(),
            *[data_step(name, inputs=(), outputs=(), depends=["double_macro"])
              for name in ("first", "second", "bad_arg")],
            data_step("dependent", inputs=(), outputs=(), depends=["first", "second"]),
            data_step("unrelated", inputs=(), outputs=()),
        ]
        macro = ("def double(value):\n"
                 "    if not isinstance(value, int):\n"
                 "        raise TypeError('expected integer')\n"
                 "    raise ValueError('defective shared body')")
        fixed = macro.replace("raise ValueError('defective shared body')", "return value * 2")
        good_call = "assert double(2) == 4\noutputs = {}"
        bad_call = good_call.replace("double(2)", "double('2')")
        code = {"double_macro": macro, "first": good_call, "second": good_call,
                "bad_arg": bad_call, "dependent": "outputs = {}", "unrelated": "outputs = {}"}
        generate_step_code(FakeTranslator(code), plan, self.folder, program=2)
        repair = Mock()
        repair.translate_macro_definition.return_value = fixed
        repair.translate_step.return_value = good_call

        def select(caller, evidence, remaining):
            if caller == "first":
                self.assertIn(macro, evidence)
                self.assertIn(good_call, evidence)
                self.assertIn("defective shared body", evidence)
                self.assertEqual(remaining, {"first": 2, "double_macro": 2})
                return "double_macro"
            self.assertEqual(caller, "bad_arg")
            self.assertIn(fixed, evidence)
            self.assertIn(bad_call, evidence)
            self.assertIn("TypeError: expected integer", evidence)
            self.assertEqual(remaining, {"bad_arg": 2, "double_macro": 1})
            return caller

        review = Mock(return_value=True)
        report = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair,
            review_repair=review, select_repair_target=select,
        )
        self.assertEqual(report["counts"]["ok"], len(plan))
        repair.translate_macro_definition.assert_called_once()
        repair.translate_step.assert_called_once()
        self.assertEqual([call.args[0]["id"] for call in review.call_args_list],
                         ["double_macro", "bad_arg"])
        history = CandidateHistory(self.folder)
        records = history.store.read_run(history.run_id)
        generated = {r["step_id"]: r["record_id"] for r in records
                     if r["type"] == "candidate" and r["origin"] == "generated"}
        macro_request, caller_request = [r for r in records if r["type"] == "repair_request"]
        self.assertEqual(macro_request["step_ids"], ["double_macro"])
        self.assertEqual(macro_request["previous_candidate_id"], generated["double_macro"])
        self.assertEqual(macro_request["triggering_caller"],
                         {"step_id": "first", "candidate_id": generated["first"]})
        self.assertIn(good_call, macro_request["feedback"])
        self.assertEqual(caller_request["step_ids"], ["bad_arg"])
        self.assertNotIn("triggering_caller", caller_request)
        for step_id, statuses in {"first": ["failed", "ok", "ok"], "second": ["failed", "ok", "ok"],
                                  "dependent": ["blocked", "ok", "ok"],
                                  "unrelated": ["ok", "ok", "ok"]}.items():
            self.assertEqual(history.pointer["candidates"][step_id]["candidate_id"], generated[step_id])
            self.assertEqual([r["result"]["status"] for r in records
                              if r["type"] == "outcome" and r["candidate_id"] == generated[step_id]], statuses)

    def test_exhausted_shared_macro_budget_does_not_fall_back_to_caller_repair(self):
        plan = [macro_step(), data_step("call", inputs=(), outputs=(), depends=["double_macro"])]
        macro = "def double():\n    raise ValueError('broken')"
        generate_step_code(FakeTranslator({"double_macro": macro, "call": "double()\noutputs = {}"}),
                           plan, self.folder)
        repair = Mock()
        repair.translate_macro_definition.side_effect = ["(", macro.replace("broken", "still broken")]
        select = Mock(return_value="double_macro")
        review = Mock(return_value=True)
        report = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair,
            review_repair=review, select_repair_target=select,
        )
        self.assertEqual(report["counts"]["failed"], 1)
        self.assertEqual([call.args[2] for call in select.call_args_list],
                         [{"call": 2, "double_macro": 2}, {"call": 2, "double_macro": 0}])
        review.assert_called_once()
        repair.translate_step.assert_not_called()
        records = self.records(self.folder)
        original, invalid, replacement = [r for r in records if r["type"] == "candidate"
                                          and r["step_id"] == "double_macro"]
        requests = [r for r in records if r["type"] == "repair_request"]
        self.assertEqual([r["step_ids"] for r in requests], [["double_macro"], ["double_macro"]])
        self.assertEqual(invalid["previous_candidate_id"], original["record_id"])
        self.assertEqual(replacement["previous_candidate_id"], invalid["record_id"])
        self.assertIn(macro, requests[-1]["feedback"])
        self.assertIn("Failed caller call", requests[-1]["feedback"])

    def test_reviewer_cannot_target_an_unrelated_macro(self):
        unrelated = {**macro_step(), "id": "unrelated_macro", "sas_code": "%macro unrelated; %mend;"}
        plan = [macro_step(), unrelated, data_step("call", inputs=(), outputs=(), depends=["double_macro"])]
        generate_step_code(FakeTranslator({"double_macro": "def double(): pass",
                                           "unrelated_macro": "def unrelated(): pass",
                                           "call": "raise ValueError('caller failure')"}),
                           plan, self.folder)
        factory = Mock()
        with self.assertRaisesRegex(ValueError, "failing caller or a linked macro"):
            run_steps_with_repair(
                plan, self.folder, reviewed=True, translator_factory=factory, review_repair=Mock(),
                select_repair_target=lambda *_: "unrelated_macro",
            )
        factory.assert_not_called()
        self.assertFalse(any(r["type"] == "repair_request" for r in self.records(self.folder)))

    def test_auto_selects_literal_fastclus_defect_and_replays_both_callers(self):
        macro = ("def double(df):\n"
                 "    return sas_procs.fastclus(df, ['score'], df, maxc=2, converge=0).out")
        plan = [macro_step(), *[data_step(name, outputs=(f"WORK.{name}",), depends=["double_macro"])
                               for name in ("FIRST", "SECOND")]]
        code = {"double_macro": macro, **{step["id"]: f"outputs = {{'{step['outputs'][0]}': double(datasets['WORK.A'])}}"
                                         for step in plan[1:]}}
        generate_step_code(FakeTranslator(code), plan, self.folder)
        repair = Mock()
        repair.translate_macro_definition.return_value = macro.replace("['score']", "'score'")
        select = Mock(return_value="double_macro")
        result = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair, review_repair=lambda *_: True,
            select_repair_target=select, initial_datasets={"WORK.A": pd.DataFrame({"score": [0.0, 10.0]})},
        )
        self.assertEqual(result["counts"]["ok"], 3)
        select.assert_not_called()
        self.assertIn("non-string literal", repair.translate_macro_definition.call_args.kwargs["feedback"])
        repair.translate_step.assert_not_called()
        records = self.records(self.folder)
        self.assertEqual(migration_results.repair_attempt_counts(records), {"double_macro": 1})
        for caller in ("FIRST", "SECOND"):
            original, = [r for r in records if r["type"] == "candidate" and r["step_id"] == caller]
            self.assertEqual([r["result"]["status"] for r in records if r["type"] == "outcome"
                              and r["candidate_id"] == original["record_id"]], ["failed", "ok"])

    def test_auto_selects_invalid_caller_dataset_or_global_name_list(self):
        macro = "def double(df, measures): return df[expand_name_list(measures, df.columns)]"
        correct = "df = datasets['WORK.A']\noutputs = {'WORK.OUT': double(df, macro_vars['measures'])}"
        call = data_step("call", outputs=("WORK.OUT",), depends=["double_macro"])
        call["upstream_macro_vars"] = {"measures": "x y"}
        for case, broken in {"dataset": correct.replace("WORK.A", "r.source"),
                             "list": correct.replace("macro_vars['measures']", "'x absent'"),
                             "expanded": ("names = expand_name_list('x absent')\n"
                                          + correct.replace("macro_vars['measures']", "names"))}.items():
            with self.subTest(case=case):
                folder = self.folder / case
                plan = [macro_step(), call]
                generate_step_code(FakeTranslator({"double_macro": macro, "call": broken}), plan, folder)
                repair, select = Mock(), Mock(side_effect=AssertionError("manual target"))
                repair.translate_step.return_value = correct
                result = run_steps_with_repair(
                    plan, folder, reviewed=True, translator_factory=lambda: repair, review_repair=lambda *_: True,
                    select_repair_target=select, initial_macro_vars={"measures": "x y"},
                    initial_datasets={"WORK.A": pd.DataFrame({"x": [0], "y": [1]})})
                self.assertEqual(result["counts"]["ok"], 2)
                select.assert_not_called()
                self.assertIn("Automatically selected call", repair.translate_step.call_args.kwargs["feedback"])
                repair.translate_macro_definition.assert_not_called()

    def test_correct_global_with_defective_macro_is_not_attributed_to_caller(self):
        macro = "def double(df, measures): return df[expand_name_list('absent', df.columns)]"
        step = data_step("call", outputs=("WORK.OUT",), depends=["double_macro"])
        step["upstream_macro_vars"] = {"measures": "x y"}
        caller = "df = datasets['WORK.A']\nnames = macro_vars['measures']\noutputs = {'WORK.OUT': double(df, names)}"
        plan = [macro_step(), step]
        generate_step_code(FakeTranslator({"double_macro": macro, "call": caller}), plan, self.folder)
        select, factory = Mock(return_value=None), Mock()
        result = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=factory, review_repair=Mock(),
            select_repair_target=select, initial_macro_vars={"measures": "x y"},
            initial_datasets={"WORK.A": pd.DataFrame({"x": [0], "y": [1]})})
        self.assertEqual(result["repair_status"], "REVIEW_REQUIRED")
        select.assert_called_once()
        self.assertEqual(select.call_args.kwargs, {})
        factory.assert_not_called()

    def test_target_recommendations_for_caller_errors_and_ambiguous_failures(self):
        cases = {
            "wrong_arity": ("double(1, 2)", "def double(value): return value", "call"),
            "caller_values": ("double(['score'])",
                              "def double(var): return sas_procs.fastclus(None, var, None)", None),
            "helper_input": ("double(datasets['WORK.A'])",
                             "def double(df): return sas_procs.fastclus(df, 'score', df, maxc=3, converge=0)", None),
            "missing_merge_column": ("double(datasets['WORK.A'])",
                                     "def double(df): return pd.merge(df, df, on='absent')", None),
            "runtime_in_macro": ("double(1)", "def double(value): raise TypeError('ambiguous')", None),
            "short_circuit": ("1 + 'x' or double(1, 2)", "def double(value): return value", None),
            "dynamic_dataset": ("key = 'r.source'\ndouble(datasets[key])", "def double(df): return df", None),
        }
        plan = [macro_step(), data_step("call", outputs=(), depends=["double_macro"])]
        for name, (caller, macro, target) in cases.items():
            with self.subTest(name=name):
                folder = self.folder / name
                generate_step_code(FakeTranslator({"double_macro": macro, "call": caller}), plan, folder)
                select = Mock(return_value=None)
                factory = Mock()
                report = run_steps_with_repair(
                    plan, folder, reviewed=True, translator_factory=factory, review_repair=Mock(),
                    select_repair_target=select, initial_datasets={"WORK.A": pd.DataFrame({"score": [0.0, 10.0]})},
                )
                self.assertEqual(report["repair_status"], "REVIEW_REQUIRED")
                select.assert_called_once()
                hint = select.call_args.kwargs.get("recommendation")
                self.assertEqual(hint[0] if hint else None, target)
                factory.assert_not_called()

    def test_merge_case_repair_reports_both_keys_and_rejects_return_to_failed_source(self):
        plan = [data_step("merge", inputs=("WORK.L", "WORK.R"), outputs=("WORK.OUT",)),
                data_step("consumer", inputs=("WORK.OUT",), outputs=("WORK.NEXT",), depends=["merge"])]
        initial = ("left = datasets['WORK.L']\nright = datasets['WORK.R']\n"
                   "outputs = {'WORK.OUT': pd.merge(left, right, on='ID', how='outer')}")
        lowercase = initial.replace("on='ID'", "on='id'")
        corrected = initial.replace("pd.merge(left, right,", "left.merge(right,")
        inputs = {"WORK.L": pd.DataFrame({"ID": ["001", "003"], "score": [11, 33]}),
                  "WORK.R": pd.DataFrame({"id": ["002", "003"], "flag": [20, 30]})}
        for last in (initial, corrected):
            with self.subTest(repeats_initial=last == initial):
                folder = self.folder / ("repeat" if last == initial else "fixed")
                generate_step_code(FakeTranslator({
                    "merge": initial,
                    "consumer": "outputs = {'WORK.NEXT': datasets['WORK.OUT'].copy()}",
                }), plan, folder)
                repair = SequenceTranslator([lowercase, last])
                review, select = Mock(return_value=True), Mock(side_effect=AssertionError("manual selection"))
                report = run_steps_with_repair(
                    plan, folder, reviewed=True, translator_factory=lambda: repair,
                    review_repair=review, select_repair_target=select, initial_datasets=inputs,
                )
                select.assert_not_called()
                for feedback in repair.feedbacks:
                    self.assertIn("Left key is 'ID'; right key is 'id'", feedback)
                    self.assertIn("left_on='ID', right_on='id'", feedback)
                self.assertIn("Earlier failure with the same other candidates", repair.feedbacks[1])
                records = self.records(folder)
                candidates = [r for r in records if r["type"] == "candidate" and r["step_id"] == "merge"]
                starts = [r for r in records if r["type"] == "execution_started"]
                self.assertEqual(candidates[-1]["previous_candidate_id"], candidates[1]["record_id"])
                self.assertEqual(len({r["candidates"]["consumer"] for r in starts}), 1)
                self.assertEqual(migration_results.repair_attempt_counts(records), {"merge": 2})
                if last == initial:
                    self.assertEqual((len(starts), review.call_count), (2, 1))
                    self.assertEqual(report["counts"]["failed"], 1)
                    rejected = next(r for r in records if r["type"] == "generation_error")
                    self.assertEqual(rejected["candidate_id"], candidates[-1]["record_id"])
                    self.assertIn(candidates[0]["record_id"], rejected["error"]["message"])
                else:
                    self.assertEqual((len(starts), review.call_count), (3, 2))
                    self.assertEqual(report["counts"]["ok"], 2)
                    merged = report["datasets"]["WORK.NEXT"]
                    self.assertEqual(merged.columns.tolist(), ["ID", "score", "flag"])
                    self.assertEqual(merged["ID"].tolist(), ["001", "002", "003"])
                    self.assertEqual(merged.loc[2, ["score", "flag"]].tolist(), [33, 30])

    def test_fastclus_merge_failure_gets_exact_operation_and_duplicate_feedback(self):
        macro = (
            "def double(df):\n"
            "    result = sas_procs.fastclus(df, 'score', df, maxc=2, converge=0)\n"
            "    clusters = result.out.copy()\n"
            "    clusters['cluster'] = clusters['CLUSTER'].abs()\n"
            "    return pd.merge(\n"
            "        clusters, result.cluster_centers, left_on='cluster', right_on='Cluster'\n"
            "    )"
        )
        fixed = macro.replace("left_on='cluster'", "left_on='CLUSTER'")
        caller = "outputs = {'WORK.OUT': double(datasets['WORK.A'])}"
        plan = [macro_step(), data_step("call", outputs=("WORK.OUT",), depends=["double_macro"])]
        generate_step_code(FakeTranslator({"double_macro": macro, "call": caller}), plan, self.folder)
        repair = Mock()
        repair.translate_macro_definition.side_effect = [macro, fixed]
        review = Mock(return_value=True)
        select = Mock(return_value="double_macro")
        report = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair, review_repair=review,
            select_repair_target=select,
            initial_datasets={"WORK.A": pd.DataFrame({"score": [0.0, 10.0]})},
        )
        self.assertEqual(report["counts"]["ok"], 2)
        self.assertEqual(report["datasets"]["WORK.OUT"]["CLUSTER"].tolist(), [1, 2])
        review.assert_called_once()
        select.assert_not_called()
        repair.translate_step.assert_not_called()
        first, second = [call.kwargs["feedback"] for call in repair.translate_macro_definition.call_args_list]
        for feedback in (first, second):
            self.assertIn("KeyError: 'cluster'", feedback)
            self.assertIn("generated code: call:1 -> double_macro:5", feedback)
            self.assertIn(f"Generated source at double_macro:5: {macro.splitlines()[4].strip()}", feedback)
            self.assertIn("Failing call: pd.merge(clusters, result.cluster_centers, "
                          "left_on='cluster', right_on='Cluster')", feedback)
            self.assertNotIn("Helper contract:", feedback)
            self.assertIn("before merging with on='CLUSTER'", feedback)
            self.assertNotIn("Use left_on=", feedback)
            self.assertIn("project_output_columns(ranked, ['CLUSTER', 'star'])", feedback)
        self.assertNotIn("byte-identical", first)
        self.assertIn("byte-identical", second)
        records = self.records(self.folder)
        original, duplicate, corrected = [r for r in records if r["type"] == "candidate"
                                          and r["step_id"] == "double_macro"]
        self.assertEqual(duplicate["code_sha256"], original["code_sha256"])
        self.assertNotEqual(corrected["code_sha256"], duplicate["code_sha256"])
        self.assertFalse(any(r.get("candidate_id") == duplicate["record_id"] and r["type"] in {"outcome", "review"}
                             for r in records))
        self.assertEqual(duplicate["previous_candidate_id"], original["record_id"])
        self.assertEqual(corrected["previous_candidate_id"], duplicate["record_id"])
        self.assertEqual(migration_results.repair_attempt_counts(records), {"double_macro": 2})

    def test_fastclus_feedback_aligns_already_renamed_lowercase_center_key(self):
        broken = ("def double(df):\n"
                  "    result = sas_procs.fastclus(df, 'score', df, maxc=2, converge=0)\n"
                  "    rows = result.out.copy()\n"
                  "    rows['cluster'] = rows['CLUSTER'].abs()\n"
                  "    ranked = result.cluster_centers.sort_values('score').assign(star=[1, 2])\n"
                  "    ranked = ranked.rename(columns={'Cluster': 'cluster'})\n"
                  "    return pd.merge(rows, ranked, on='cluster', how='outer')")
        fixed = broken.replace("return pd.merge(rows, ranked, on='cluster', how='outer')",
                               "lookup = project_output_columns(ranked, ['CLUSTER', 'star'])\n"
                               "    return pd.merge(rows, lookup, on='CLUSTER', how='outer', validate='many_to_one')")
        plan = [macro_step(), data_step("call", outputs=("WORK.OUT",), depends=["double_macro"])]
        caller = "outputs = {'WORK.OUT': double(datasets['WORK.A'])}"
        generate_step_code(FakeTranslator({"double_macro": broken, "call": caller}), plan, self.folder)
        repair = Mock()
        repair.translate_macro_definition.return_value = fixed
        approve, select = Mock(return_value=True), Mock()
        inputs = pd.DataFrame({"PROVIDER_ID": ["001", "002"], "peer": ["A", "B"], "score": [10., 0.]})
        report = run_steps_with_repair(plan, self.folder, reviewed=True, translator_factory=lambda: repair,
                                       review_repair=approve, select_repair_target=select,
                                       initial_datasets={"WORK.A": inputs})
        self.assertEqual(report["counts"]["ok"], 2)
        repair.translate_macro_definition.assert_called_once()
        approve.assert_called_once()
        select.assert_not_called()
        feedback = repair.translate_macro_definition.call_args.kwargs["feedback"]
        self.assertIn("Left key is 'CLUSTER'; right key is 'cluster'", feedback)
        self.assertIn("lookup = project_output_columns(ranked, ['CLUSTER', 'star'])", feedback)
        self.assertNotIn("Use left_on=", feedback)
        result = report["datasets"]["WORK.OUT"].sort_values("PROVIDER_ID")
        self.assertEqual(list(result.columns), [*inputs, "CLUSTER", "DISTANCE", "star"])
        self.assertEqual(result["PROVIDER_ID"].tolist(), ["001", "002"])
        self.assertEqual(result["peer"].tolist(), ["A", "B"])
        self.assertEqual(result["star"].tolist(), [2, 1])

    def test_removed_fastclus_key_feedback_and_duplicate_rejection_before_replay(self):
        macro = (
            "def double(df):\n"
            "    result = sas_procs.fastclus(df, 'score', df, maxc=2, converge=0)\n"
            "    rows = result.out.copy()\n"
            "    key = 'CLUSTER' if 'CLUSTER' in rows.columns else 'Cluster'\n"
            "    rows['Cluster'] = rows[key].abs()\n"
            "    if key != 'Cluster':\n"
            "        rows = rows.drop(columns=[key])\n"
            "    rows = rows.sort_values('Cluster')\n"
            "    return project_output_columns(rows, ['score'])"
        )
        fixed = macro.replace("    if key != 'Cluster':\n        rows = rows.drop(columns=[key])\n", "")
        plan = [macro_step(), data_step("call", outputs=("WORK.OUT",), depends=["double_macro"])]
        generate_step_code(FakeTranslator({"double_macro": macro, "call": "outputs = {'WORK.OUT': double(datasets['WORK.A'])}"}),
                           plan, self.folder)
        repair = Mock()
        repair.translate_macro_definition.side_effect = [macro + "\n# retry", fixed]
        approve = Mock(return_value=True)
        report = run_steps_with_repair(
            plan, self.folder, reviewed=True, translator_factory=lambda: repair, review_repair=approve,
            select_repair_target=Mock(return_value="double_macro"),
            initial_datasets={"WORK.A": pd.DataFrame({"score": [1., 5.]})},
        )
        self.assertEqual(report["counts"]["ok"], 2)
        approve.assert_called_once()
        first, second = [call.kwargs["feedback"] for call in repair.translate_macro_definition.call_args_list]
        self.assertIn("sort operand has no cluster column in any case", first)
        self.assertIn("rows.sort_values('Cluster')", first)
        self.assertIn("ranked, ['CLUSTER', 'star']", first)
        self.assertNotIn("project_output_columns(frame:", first)
        self.assertIn("same Python syntax tree", second)
        records = self.records(self.folder)
        self.assertEqual(len([r for r in records if r["type"] == "execution_started"]), 2)
        rejected, = [r for r in records if r["type"] == "generation_error"]
        self.assertFalse(any(r.get("candidate_id") == rejected["candidate_id"] and r["type"] in {"review", "outcome"}
                             for r in records))

    def test_shared_merge_rejects_formatting_only_and_previously_failed_macro(self):
        original = ("def double(df):\n"
                    "    result = sas_procs.fastclus(df, 'score', df.iloc[[0, 2]], maxc=2, converge=0, strict=1)\n"
                    "    rows = result.out.copy()\n"
                    "    rows['cluster'] = rows['CLUSTER'].abs()\n"
                    "    centers = result.cluster_centers.assign(star=[1, 2])\n"
                    "    joined = pd.merge(rows, centers[['Cluster', 'star']], left_on='cluster', right_on='Cluster')\n"
                    "    return joined[['peer', 'star']]")
        corrected = original.replace("left_on='cluster'", "left_on='CLUSTER'")
        different_error = corrected.replace("right_on='Cluster'", "right_on='cluster'")
        caller = "outputs = {'WORK.OUT': double(datasets['WORK.A'])}"
        plan = [macro_step(), data_step("call", outputs=("WORK.OUT",), depends=["double_macro"])]
        for first, last in ((original + "\n# formatting-only replacement", corrected),
                            (different_error, original)):
            with self.subTest(prior_failure=last == original):
                folder = self.folder / ("prior" if last == original else "formatting")
                generate_step_code(FakeTranslator({"double_macro": original, "call": caller}), plan, folder)
                repair, review, select = Mock(), Mock(return_value=True), Mock()
                repair.translate_macro_definition.side_effect = [first, last]
                report = run_steps_with_repair(
                    plan, folder, reviewed=True, translator_factory=lambda: repair, review_repair=review,
                    select_repair_target=select,
                    initial_datasets={"WORK.A": pd.DataFrame({"score": [0., 9., 100.], "peer": ["a", "b", "c"]})},
                )
                select.assert_not_called()
                review.assert_called_once()
                self.assertEqual(len([r for r in self.records(folder) if r["type"] == "execution_started"]), 2)
                rejected, = [r for r in self.records(folder) if r["type"] == "generation_error"]
                feedback = repair.translate_macro_definition.call_args.kwargs["feedback"]
                if last == original:
                    self.assertIn("repeats failed candidate", rejected["error"]["message"])
                    self.assertIn("Earlier failure with the same other candidates", feedback)
                    self.assertEqual(report["counts"]["failed"], 1)
                else:
                    self.assertIn("same Python syntax tree", rejected["error"]["message"])
                    self.assertIn("same Python syntax tree", feedback)
                    self.assertEqual(report["counts"]["ok"], 2)
                    self.assertEqual(report["datasets"]["WORK.OUT"].to_dict("list"),
                                     {"peer": ["a", "b", "c"], "star": [1, 1, 2]})
                self.assertEqual(migration_results.repair_attempt_counts(self.records(folder)), {"double_macro": 2})

    def test_decline_saves_candidate_without_executing_or_replacing_working_file(self):
        generate_step_code(SequenceTranslator(["1 / 0"]), self.plan, self.folder)
        report, _ = self.run_loop(["raise SystemExit('never execute')"], lambda step, code: 1)
        self.assertEqual(report["repair_status"], "REVIEW_REQUIRED")
        self.assertEqual((self.folder / "s.py").read_text(), "1 / 0")
        records = self.records(self.folder)
        rejected = next(r for r in records if r["type"] == "review")
        self.assertIs(rejected["approved"], False)
        pointer = CandidateHistory(self.folder).pointer
        first = next(r for r in records if r["type"] == "candidate")
        self.assertEqual(pointer["candidates"]["s"]["candidate_id"], first["record_id"])
        self.assertFalse(any(r.get("candidate_id") == rejected["candidate_id"] and r["type"] == "outcome"
                             for r in records))

    def test_fail_fast_saved_runner_records_only_reached_candidates(self):
        plan = [data_step(name, inputs=(), outputs=()) for name in ("a", "b", "c")]
        plan[1]["macro_vars"] = {"n": "runtime (set in this step)"}
        generate_step_code(FakeTranslator({s["id"]: "outputs = {}" for s in plan}), plan, self.folder)
        with self.assertRaisesRegex(ValueError, "were not returned"):
            run_saved_steps(plan, self.folder, reviewed=True)
        results = [r["result"] for r in self.records(self.folder) if r["type"] == "outcome"]
        self.assertEqual([(r["id"], r["status"]) for r in results], [("a", "ok"), ("b", "failed")])

    def test_macro_repair_unblocks_call_without_regenerating_it(self):
        plan = [macro_step(), data_step("call", inputs=(), outputs=(), depends=["double_macro"])]
        fixed = "def double(x): return x * 2"
        generate_step_code(FakeTranslator({"double_macro": fixed + "\n1 / 0",
                                           "call": "assert double(2) == 4\noutputs = {}"}), plan, self.folder)
        translator = Mock()
        translator.translate_macro_definition.return_value = fixed
        result = run_steps_with_repair(plan, self.folder, reviewed=True,
                                       translator_factory=lambda: translator, review_repair=lambda *_: True)
        self.assertEqual(result["counts"]["ok"], 2)
        step, name = translator.translate_macro_definition.call_args.args
        self.assertEqual((step["id"], name), ("double_macro", "double"))
        self.assertIn("ZeroDivisionError", translator.translate_macro_definition.call_args.kwargs["feedback"])
        translator.translate_step.assert_not_called()

    def test_interrupted_publication_reuses_approved_candidate_on_replay(self):
        generate_step_code(SequenceTranslator(["1 / 0"]), self.plan, self.folder)
        with patch.object(CandidateHistory, "select_candidate", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_loop(["outputs = {}"], lambda *_: True)
        self.assertEqual((self.folder / "s.py").read_text(), "outputs = {}")
        result, _ = self.run_loop([], lambda *_: self.fail("unexpected repair"))
        self.assertEqual(result["counts"]["ok"], 1)
        records = self.records(self.folder)
        approved, = [r["candidate_id"] for r in records if r["type"] == "review" and r["approved"]]
        self.assertEqual([r["candidate_id"] for r in records if r["type"] == "outcome"][-1], approved)
        self.assertEqual(sum(r["type"] == "candidate" for r in records), 2)

    def test_explicit_syntax_budget_must_be_between_one_and_three(self):
        translator = SequenceTranslator(["bad syntax"] * 3 + ["outputs = {}"])
        for limit in (4, 0, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                generate_step_code(translator, self.plan, self.folder / str(limit), max_syntax_attempts=limit)
        self.assertEqual(translator.feedbacks, [])

    def test_interrupted_publication_stops_when_working_bytes_do_not_match(self):
        generate_step_code(SequenceTranslator(["1 / 0"]), self.plan, self.folder)
        with patch("src.step_repair._publish_reviewed_code", side_effect=OSError("write interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.run_loop(["outputs = {}"], lambda *_: True)
        with self.assertRaisesRegex(ValueError, "Interrupted repair publication"):
            self.run_loop([], lambda *_: self.fail("inconsistent pointer reached review"))
        self.assertEqual((self.folder / "s.py").read_text(), "1 / 0")

    def test_missing_input_and_setup_errors_never_request_repairs(self):
        plan = [data_step("s", inputs=("MISSING",), outputs=())]
        generate_step_code(SequenceTranslator(["outputs = {}"]), plan, self.folder)
        factory = Mock(side_effect=AssertionError("a setup failure requested repair"))
        for datasets in ({}, {"MISSING": object()}):
            with self.subTest(datasets=datasets):
                report = run_steps_with_repair(plan, self.folder, reviewed=True, translator_factory=factory,
                                               review_repair=Mock(), initial_datasets=datasets)
                self.assertEqual(report["counts"]["blocked"], 1)
        factory.assert_not_called()

    def test_legacy_reviewed_files_are_repaired_in_a_copy_with_unknown_generation(self):
        (self.folder / "s.py").write_text("1 / 0")
        with patch("src.step_repair.IMPORT_DIR", self.folder / "imports"):
            result, _ = self.run_loop(["outputs = {}"], lambda *_: True)
        self.assertEqual(result["counts"]["ok"], 1)
        self.assertEqual((self.folder / "s.py").read_text(), "1 / 0")
        self.assertFalse((self.folder / "translation_history.json").exists())
        records = self.records(result["code_dir"])
        initial, fixed = [r for r in records if r["type"] == "candidate"]
        self.assertEqual(initial["origin"], "reviewed_file")
        self.assertEqual(fixed["previous_candidate_id"], initial["record_id"])

    def test_repair_transport_retry_records_one_fix_and_two_transport_attempts(self):
        generate_step_code(SequenceTranslator(["1 / 0"]), self.plan, self.folder)
        translator = Mock()
        translator.translate_step.side_effect = [TimeoutError("offline"), "outputs = {}"]
        with patch("src.pipeline_retry.time.sleep"):
            report = run_steps_with_repair(self.plan, self.folder, reviewed=True,
                                           translator_factory=lambda: translator, review_repair=lambda *_: True)
        self.assertEqual(report["counts"]["ok"], 1)
        records = self.records(self.folder)
        request, = [r for r in records if r["type"] == "repair_request"]
        error, = [r for r in records if r["type"] == "request_error"]
        self.assertEqual((error["repair_request_id"], error["request_number"]), (request["record_id"], 1))
        self.assertEqual(translator.translate_step.call_count, 2)
