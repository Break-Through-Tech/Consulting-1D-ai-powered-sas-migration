"""Test the Gemini request flow using an in-memory HTTP transport without real API calls or credentials."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
import pandas as pd
from google import genai

from src import data_io, measure_steps, migration_results, sas_procs
from src.validation_docker import DockerExecutionError, DockerValidator
from src.run_program import PROGRAM_OUTPUTS, ROOT
from src.step_docker import StepDockerValidator
from src.step_runner import SasFrame, project_output_columns
from src.translation_history import CandidateHistory
from src.verify_step_measurement import _verify_execution_repairs, verify


KMEANS_CALLERS = {"call_kmeans", "call_kmeans_2", "call_kmeans_3"}
MACRO_FAILURE = "offline shared macro failure"


class WorkerStagingTests(unittest.TestCase):
    def test_both_launcher_paths_stage_the_same_entry_script(self):
        source = (ROOT / "docker" / "step_worker.py").read_bytes()
        for cls, backend, check in (
            (DockerValidator, "program1_integration", "--check"),
            (StepDockerValidator, "step_worker", "--check-steps"),
        ):
            with self.subTest(backend=backend), TemporaryDirectory() as tmp:
                root = Path(tmp)
                validator = cls.__new__(cls)
                validator._stage_worker(root)
                self.assertEqual(validator.check, check)
                self.assertEqual((root / "worker.py").read_bytes(), source)
                self.assertEqual((root / "src" / f"{backend}.py").read_bytes(),
                                 (ROOT / "src" / f"{backend}.py").read_bytes())


class StepMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.run_dir = self.folder / "run"
        self.posts = Counter()
        self.clock = 0.0
        self.failures = 0
        self.transport_errors = 0
        self.worker_interrupt = False
        self.first_step = {0: "data_work_all_data_2025jul", 2: "call_report"}
        self.review = lambda *_: True
        settings = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP") if k in os.environ}
        settings.update(GEMINI_API_KEY="offline-placeholder", GOOGLE_GENAI_HTTP_CLIENT="httpx",
                        PYTHON_DOTENV_DISABLED="1")
        self.enterContext(patch("os.environ", settings))
        ctor = genai.Client

        def client(*, api_key, http_options):
            self.assertEqual(api_key, "offline-placeholder")
            options = http_options.client_args
            self.assertFalse(options["trust_env"])
            options["transport"] = httpx.MockTransport(self.response)
            return ctor(api_key=api_key, vertexai=False, http_options=http_options)

        self.enterContext(patch("src.translator.genai.Client", side_effect=client))
        self.enterContext(patch("src.measure_steps.monotonic", side_effect=lambda: self.clock))
        self.enterContext(patch("src.measure_steps.sleep", side_effect=self.advance_clock))
        self.enterContext(patch("src.pipeline_retry.time.sleep", side_effect=self.advance_clock))

    def advance_clock(self, seconds):
        self.clock += seconds

    def response(self, request):
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.host, "generativelanguage.googleapis.com")
        self.assertTrue(request.url.path.endswith("/models/gemini-3.5-flash-lite:generateContent"))
        prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
        step = re.search(r"Step ID: (\w+)", prompt)[1]
        self.posts[step] += 1
        if self.transport_errors:
            self.transport_errors -= 1
            return httpx.Response(503, json={"error": {"message": "private response detail"}})
        path = ROOT / "tests" / "fixtures" / f"program{self.program}_generated" / f"{step}.py"
        code = path.read_text(encoding="utf-8")
        if step == self.first_step[self.program] and self.posts[step] <= self.failures:
            code = "raise ValueError('offline runtime failure')"
        if self.worker_interrupt and step == self.first_step[self.program]:
            code = "raise KeyboardInterrupt"
        if self.probe and step == self.first_step[self.program]:
            code = ("import os, socket\n"
                    "assert os.getuid() == 65534 and 'GEMINI_API_KEY' not in os.environ\n"
                    "assert set(os.listdir('/sys/class/net')) == {'lo'}\n"
                    "assert not any(os.path.exists(p) for p in "
                    "('/inputs/.git', '/inputs/.env', '/inputs/references', '/var/run/docker.sock'))\n"
                    "assert socket.socket().connect_ex(('192.0.2.1', 443)) != 0\n" + code)
        return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {
            "parts": [{"text": json.dumps({"python_code": code})}]}}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "totalTokenCount": 10}})

    def fake_worker(self, root, *_):
        job = json.loads((root / "job.json").read_text())
        steps = []
        for step in job["plan"]:
            status, error = "skipped", None
            if step["action"] == "translate":
                code = (root / "code" / f"{step['id']}.py").read_text(encoding="utf-8")
                status = "failed" if code.startswith("raise ValueError") else "ok"
                error = "offline runtime failure" if status == "failed" else None
            steps.append({"id": step["id"], "kind": step["kind"], "status": status,
                          "error": error, "blocked_by": []})
        self.assertFalse((root / "references").exists())
        tables = {name: data_io.load_sas_output(name).to_csv(index=False) for name in job["outputs"]}
        return json.dumps({"steps": steps, "tables": tables}).encode()

    def collect(self, program, *, real=False, limit=50, **pacing):
        self.program, self.probe = program, real
        pacing.setdefault("select_repair_target", lambda caller, *_, **__: caller)
        if not real:
            self.enterContext(patch.object(DockerValidator, "__init__", return_value=None))
            self.enterContext(patch.object(StepDockerValidator, "_invoke", side_effect=self.fake_worker))
        # Any host execution of a translated step fails the test, even if caught by the runner.
        with patch("src.step_runner.StepRunner._exec", side_effect=AssertionError("host execution")) as host:
            try:
                return measure_steps.measure(program, self.run_dir, limit, review=self.review, **pacing)
            finally:
                host.assert_not_called()

    def exported(self):
        run = migration_results.measured_step_result(self.run_dir)
        history = CandidateHistory(self.run_dir / "code")
        alone = migration_results.history_result(self.program, history.store.read_run(history.run_id))
        self.assertEqual(run["steps"], alone["steps"])
        return run

    def test_projection_contract_rejects_provable_wrong_arguments_and_advises_uncertain_indexing(self):
        for first, second in (("names", "df.columns"), ("names", "df"), ("['id']", "df"),
                              ("pd.Index(['id'])", "names"), ("pd.DataFrame().columns", "names")):
            code = f"def report(df):\n    names = ['id']\n    return project_output_columns({first}, {second})"
            with self.subTest(first=first, second=second):
                self.assertIn("project_output_columns(frame: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame",
                              measure_steps._candidate_problem(code))
        for code in ("return project_output_columns(df, names)",
                     "return project_output_columns(frame=df, names=names)",
                     "return project_output_columns(resolve(df), names)",
                     "names = ['id']\nnames = resolve(names)\nreturn project_output_columns(names, df)"):
            with self.subTest(code=code):
                self.assertEqual(measure_steps._projection_diagnostics("def m(df):\n    " + code.replace("\n", "\n    ")),
                                 (None, None))
        self.assertEqual(measure_steps._projection_diagnostics(
            "def m(project_output_columns, df):\n    return project_output_columns(['x'], df)"), (None, None))
        for code, advisory in (
            ("return project_output_columns(df.columns, names)", "verify that the first"),
            ("result = project_output_columns(df, names)\nreturn df[result]", "projection returns a DataFrame"),
            ("return project_output_columns(df, pd.DataFrame())", "explicit sequence"),
        ):
            source = "def m(df, names):\n    " + code.replace("\n", "\n    ")
            problem, warning = measure_steps._projection_diagnostics(source)
            self.assertIsNone(problem)
            self.assertIn(advisory, warning)
            with patch("builtins.input", return_value="YES"), patch("builtins.print") as display:
                self.assertTrue(measure_steps._approve("Run macro in Docker?", source))
                display.assert_any_call(warning)

    def test_static_source_contracts_leave_uncertain_operands_for_review(self):
        probe = measure_steps._candidate_problem
        step = {"inputs": ["PROCESS"]}
        self.assertIn("required input DataFrame", probe("x = datasets.get('Process') or datasets.get('process')", step))
        self.assertIsNone(probe("x = datasets.get('Process') or fallback"))
        self.assertIsNone(probe("x = datasets.get('Process') if flag else fallback", step))
        self.assertIn("has no project_output_columns", probe("y = sas_procs.project_output_columns(x, cols)"))
        self.assertIsNone(probe("def f(sas_procs):\n    return sas_procs.project_output_columns(x, cols)"))

        weights = ("weights = []\nfor i in range(2):\n"
                   "    value = np.where(s.isna(), np.nan, w)\n    weights.append(value)\n"
                   "for i in range(2):\n    mask = weights[i].isna()")
        self.assertIn("Use pd.isna(array)", probe(weights))
        self.assertIsNone(probe(weights.replace("weights[i].isna()", "pd.isna(weights[i])")))
        self.assertIsNone(probe(weights.replace("weights.append(value)", "weights.append(value)\n    edit(weights)")))

        center = ("def f(data, seed):\n"
                  "    fc = sas_procs.fastclus(data, 'score', seed, maxc=2, converge=0)\n"
                  "    rows = fc.out\n"
                  "    ranked = fc.cluster_centers\n"
                  "    ranked = ranked.sort_values('score')\n"
                  "    ranked = ranked.copy()\n"
                  "    ranked['CLUSTER'] = ranked['Cluster']\n")
        projection = "    result = project_output_columns(ranked, ['CLUSTER'])"
        self.assertIn("cannot resolve 'CLUSTER' uniquely", probe(center + projection))
        observed = center.replace("    ranked['CLUSTER']", "    ranked.rename(columns={'score': 'mean'}, inplace=True)\n"
                                  "    ranked['CLUSTER']")
        self.assertIn("rank_fastclus_rows", probe(observed + projection))
        self.assertIsNone(probe(observed + "    ranked = ranked.drop(columns=['Cluster'])\n" + projection))
        self.assertIsNone(probe(observed.replace("inplace=True", "inplace=unknown") + projection))
        aliased = ("def f(data, seed):\n"
                   "    fc = sas_procs.fastclus(data, 'score', seed, maxc=2, converge=0)\n"
                   "    original = fc.cluster_centers\n"
                   "    ranked = fc.cluster_centers\n"
                   "    original.rename(columns={'score': 'mean'}, inplace=True)\n"
                   "    result = project_output_columns(ranked, ['mean'])")
        self.assertIsNone(probe(aliased))
        self.assertIsNone(probe(center + "    ranked = ranked.drop(columns=['Cluster'])\n" + projection))
        self.assertIsNone(probe(center + "    ranked = ranked.drop(columns=unknown)\n" + projection))
        self.assertIn("center sort requires exactly one", probe(
            center + "    ranked = ranked.rename(columns={'CLUSTER': 'Cluster'})\n"
                     "    ranked = ranked.sort_values('Cluster')"))

    def test_fastclus_center_sort_requires_the_actual_pandas_spelling(self):
        prefix = ("def kmeans(data, seeds):\n"
                  "    res1 = sas_procs.fastclus(data, 'summary_score', seeds, maxc=2, converge=0)\n"
                  "    res2 = sas_procs.fastclus(data, 'summary_score', res1.cluster_centers,"
                  " maxc=2, converge=0, strict=1)\n")
        probe = measure_steps._candidate_problem
        archive_sort = "    cluster_mean = res2.cluster_centers.sort_values('SUMMARY_SCORE').copy()"
        problem = probe(prefix + archive_sort)
        self.assertIn("plain pandas DataFrame", problem)
        self.assertIn("Use sort_values('summary_score')", problem)
        self.assertIn("['Cluster', 'summary_score']", problem)
        self.assertIn("Use sort_values('Cluster')", probe(prefix + archive_sort.replace("SUMMARY_SCORE", "CLUSTER")))
        self.assertIn("requires exactly one 'unknown'", probe(prefix + archive_sort.replace("SUMMARY_SCORE", "unknown")))
        self.assertIsNone(probe(prefix + archive_sort.replace("SUMMARY_SCORE", "summary_score")))
        self.assertIsNone(probe(prefix.replace("'summary_score'", "'SUMMARY_SCORE'") + archive_sort))

        frame = SasFrame({"SUMMARY_SCORE": [0., 1., 10., 11.]})
        seeds = pd.DataFrame({"summary_score": [0., 11.]})
        first = sas_procs.fastclus(frame, "summary_score", seeds, maxc=2, converge=0, maxiter=10)
        second = sas_procs.fastclus(frame, "summary_score", first.cluster_centers, maxc=2, converge=0,
                                   maxiter=10, strict=1)
        self.assertIs(type(second.cluster_centers), pd.DataFrame)
        self.assertEqual(list(second.cluster_centers), ["Cluster", "summary_score"])
        self.assertIn("CLUSTER", second.out.columns)
        self.assertNotIn("Cluster", second.out.columns)
        for wrong in ("SUMMARY_SCORE", "CLUSTER"):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(KeyError, wrong):
                second.cluster_centers.sort_values(wrong).copy()
        self.assertEqual(second.cluster_centers.sort_values("summary_score")["summary_score"].tolist(), [0.5, 10.5])
        self.assertEqual(SasFrame(second.cluster_centers).sort_values("SUMMARY_SCORE")["summary_score"].tolist(),
                         [0.5, 10.5])
        explicit = project_output_columns(second.cluster_centers, ["CLUSTER", "SUMMARY_SCORE"])
        self.assertEqual(explicit.sort_values("SUMMARY_SCORE")["SUMMARY_SCORE"].tolist(), [0.5, 10.5])

    def test_ranked_fastclus_output_cannot_be_used_as_a_center_lookup(self):
        prefix = ("def kmeans(data, seed):\n"
                  "    res2 = sas_procs.fastclus(data, 'summary_score', seed, maxc=5, converge=0, strict=1)\n"
                  "    ranked = sas_procs.rank_fastclus_rows(res2, 'summary_score', absolute_cluster=True)\n"
                  "    lookup = project_output_columns(ranked, ['CLUSTER', 'star'])\n"
                  "    clusters2 = res2.out.copy()\n"
                  "    clusters2['CLUSTER'] = clusters2['CLUSTER'].abs()\n")
        merge = "    results = pd.merge(clusters2, lookup, on='CLUSTER', how='outer'"
        for tail in (", validate='many_to_one')", ")"):
            self.assertIn("already merges centers with OUT rows", measure_steps._candidate_problem(prefix + merge + tail))
        self.assertIsNone(measure_steps._candidate_problem(
            prefix + "    return project_output_columns(ranked, ['provider_ID', 'Star', 'peer'])"))
        self.assertIsNone(measure_steps._candidate_problem(
            prefix.replace("project_output_columns(ranked, ['CLUSTER', 'star'])",
                           "project_output_columns(res2.cluster_centers, ['CLUSTER'])") + merge + ")"))
        lower = ("def f(data, seed):\n"
                 "    res2 = sas_procs.fastclus(data, 'summary_score', seed, maxc=5, converge=0)\n"
                 "    centers = res2.cluster_centers.sort_values('summary_score').copy()\n"
                 "    centers = centers.rename(columns={'summary_score': 'mean'})\n"
                 "    centers['cluster_2'] = pd.to_numeric(centers['cluster'], errors='coerce')")
        self.assertIn("plain FASTCLUS centers require an exact label", measure_steps._candidate_problem(lower))

    def test_source_resolves_shared_macro_arguments_and_rejects_invented_fallbacks(self):
        plan = measure_steps.build_step_plan(ROOT / "manifests" / "program2.json")
        measure_steps._add_literal_macro_calls(plan)
        by_id = {s["id"]: s for s in plan}
        calls = by_id["nation_avg_macro"]["literal_macro_calls"]
        self.assertEqual([(call["dataset"]["indata"], call["literals"]["var"]) for call in calls], [
            ("OUTCOME_MORTALITY", "Out_Mrt_Grp_Score_Nat"), ("OUTCOME_SAFETY", "Out_Sft_Grp_Score_Nat"),
            ("OUTCOME_READMISSION", "Out_Readm_grp_Score_Nat"), ("PTEXP", "Pt_Exp_Grp_Score_Nat"),
            ("PROCESS", "Prc_of_Care_Grp_Score_Nat"),
        ])
        peer = by_id["call_nation_avg_peer"]["literal_macro_calls"][0]
        self.assertEqual(peer["dataset"], {"indata": "STAR_2025JUL"})
        self.assertEqual(peer["literals"]["gr"], "Total_measure_group_cnt")
        self.assertEqual(by_id["call_nation_avg0"]["macro_keep_columns"], {"WORK.SUMMARY_AVG": ["Summary_Score_Nat"]})
        step = by_id["nation_avg0_macro"]
        self.assertIn("instead of selecting the first", measure_steps._candidate_problem(
            "def nation_avg0(datasets, macro_vars):\n    key = macro_vars.get('indata', list(datasets.keys())[0])", step))
        self.assertIn("instead of using its formal name", measure_steps._candidate_problem(
            "def nation_avg0(macro_vars):\n    var = macro_vars.get('var', 'var')", step))
        self.assertIsNone(measure_steps._candidate_problem(
            "def nation_avg0(macro_vars):\n    var = macro_vars['var']", step))  # Caller may bind it.

    def test_dynamic_cluster_drop_remains_a_review_decision(self):
        code = ("def m(df, key):\n    rows = sas_procs.fastclus(df, 'x', df, maxc=2, converge=0).out\n"
                "    if key != 'Cluster':\n        rows = rows.drop(columns=[key])\n"
                "    return rows.sort_values('Cluster')")
        self.assertIsNone(measure_steps._candidate_problem(code))
        warning = measure_steps._cluster_drop_advisory(code)
        self.assertIn("preceding column drop", warning)
        with patch("builtins.input", return_value="NO"), patch("builtins.print") as display:
            self.assertFalse(measure_steps._approve("Run macro in Docker?", code))
            display.assert_any_call(warning)
        self.assertIsNone(measure_steps._cluster_drop_advisory(code.replace("rows = rows.drop", "other = rows.drop")))
        self.assertIsNone(measure_steps._cluster_drop_advisory(code.replace("[key]", "['DISTANCE']")))

    def test_projection_rejections_use_existing_macro_repair_budget_and_reviews(self):
        target = "report_macro"
        original = ("def report(df):\n    keep_cols = ['provider_id']\n"
                    "    existing_keep = [name for name in keep_cols if name in df.columns]\n"
                    "    return df[existing_keep]")
        first = ("def report(df):\n    keep_cols = ['provider_id']\n"
                 "    projected = project_output_columns(keep_cols, df.columns)\n    return df[projected]")
        second = "def report(df):\n    return sas_procs.project_output_columns(df, ['provider_id'])"
        respond, worker = self.response, self.fake_worker

        def fake_report(root, *args):
            payload = json.loads(worker(root, *args))
            code = (root / "code" / f"{target}.py").read_text()
            self.assertNotIn(code, (first, second))
            if code == original:
                row = next(r for r in payload["steps"] if r["id"] == "call_report")
                row.update(status="failed", error="output lacks SAS macro KEEP columns ['PROVIDER_ID']")
                payload["tables"] = {}
            return json.dumps(payload).encode()

        self.fake_worker = fake_report
        for mode in ("exhaust", "decline_feedback", "repair", "initial"):
            with self.subTest(mode=mode):
                self.run_dir = self.folder / mode
                self.posts.clear()
                reviews = []
                def reply(request):
                    base = respond(request)
                    prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
                    if f"Step ID: {target}\n" not in prompt:
                        return base
                    instructions = json.loads(request.content)["systemInstruction"]["parts"][0]["text"]
                    self.assertIn("project_output_columns(frame: pd.DataFrame, names: Sequence[str])", instructions)
                    codes = {"exhaust": [original, first, second], "repair": [original, first],
                             "decline_feedback": [original, first], "initial": [first]}[mode]
                    index = self.posts[target] - 1
                    if index >= len(codes):
                        return base
                    body = base.json()
                    body["candidates"][0]["content"]["parts"][0]["text"] = json.dumps({"python_code": codes[index]})
                    return httpx.Response(200, json=body)

                def approve(label, content):
                    reviews.append(label)
                    return not (mode == "decline_feedback" and label.startswith("Send this feedback")
                                and "first argument" in content)

                self.review, self.response = approve, reply
                result = self.collect(2, select_repair_target=lambda *_: target)
                history = CandidateHistory(self.run_dir / "code")
                rows = history.store.read_run(history.run_id)
                candidates = [r for r in rows if r["type"] == "candidate" and r["step_id"] == target]
                rejections = [r for r in rows if r["type"] == "generation_error"]
                self.assertEqual(len(rejections), 2 if mode == "exhaust" else 1)
                review_ids = {r["candidate_id"] for r in rows if r["type"] == "review"}
                self.assertTrue(review_ids.isdisjoint(r["candidate_id"] for r in rejections))
                self.assertTrue(all("Pass the DataFrame first" in row["error"]["message"]
                                    or "sas_procs has no project_output_columns" in row["error"]["message"]
                                    for row in rejections))
                if mode == "exhaust":
                    self.assertIn("sas_procs has no project_output_columns", rejections[-1]["error"]["message"])
                requests = [r for r in rows if r["type"] == "repair_request"]
                self.assertIn("-> pd.DataFrame", requests[0]["feedback"])
                self.assertEqual([r["previous_candidate_id"] for r in candidates[1:]],
                                 [r["record_id"] for r in candidates[:-1]])
                self.assertEqual(sum(self.posts.values()), 33 if mode in {"exhaust", "repair"} else 32)
                executions = [r["candidates"][target] for r in rows if r["type"] == "execution_started"]
                self.assertEqual(executions, {"exhaust": [candidates[0]["record_id"]],
                    "decline_feedback": [candidates[0]["record_id"]],
                    "repair": [candidates[0]["record_id"], candidates[-1]["record_id"]],
                    "initial": [candidates[-1]["record_id"]]}[mode])
                self.assertEqual(result["status"], {"exhaust": "FAIL", "decline_feedback": "REVIEW_REQUIRED",
                                                     "repair": "PASS", "initial": "PASS"}[mode])
                if mode == "repair":
                    self.assertEqual(reviews[-3:], [f"Send this feedback to Gemini for {target}?"] * 2
                                     + [f"Run replacement for {target} in Docker?"])
                if mode != "decline_feedback":
                    verify(2, self.run_dir)

    def test_literal_select_check_leaves_uncertain_or_valid_operations_for_review(self):
        bad = "value = np.select(masks, ['padded label '], default=np.nan)"
        self.assertIn("default=None", measure_steps._numpy_select_problem(bad))
        for code in (bad.replace("np.nan", "None"), bad.replace("'padded label '", "1"),
                     "np = custom_module\n" + bad, "if flag:\n    " + bad,
                     "choices = ['label']\nchoices.append(other)\nvalue = np.select(masks, choices, default=np.nan)",
                     "df['label'] = np.nan\ndf.loc[mask, 'label'] = 'text'"):
            with self.subTest(code=code):
                self.assertIsNone(measure_steps._numpy_select_problem(code))

    def test_malformed_line_endings_are_archived_and_repaired_before_execution_approval(self):
        target = "data_work_all"
        valid = (ROOT / "tests/fixtures/program2_generated" / f"{target}.py").read_text(encoding="utf-8")
        valid = valid.replace("\n", "\r\n") + "\r\n# Preserve these literal escapes: " + r"\n and \r"
        invalid_lf = "value = 1" + r"\n" + "outputs = {}"
        invalid_cr = "value = 1" + r"\r" + "\noutputs = {}"
        replies = (invalid_lf, invalid_cr, valid)
        respond, worker = self.response, self.fake_worker
        approvals = []

        def response(request):
            reply = respond(request)
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            if f"Step ID: {target}\n" in prompt:
                attempt = self.posts[target] - 1
                if attempt:
                    self.assertEqual(approvals[-1][0], f"Send this feedback to Gemini for {target}?")
                    self.assertIn(approvals[-1][1], prompt)
                    self.assertIn("Rejected source line: value = 1", prompt)
                    self.assertIn("unexpected character after line continuation character", prompt)
                    self.assertIn("Return physical line breaks", prompt)
                    self.assertIn("Preserve legitimate escapes inside Python strings", prompt)
                payload = reply.json()
                payload["candidates"][0]["content"]["parts"][0]["text"] = json.dumps({"python_code": replies[attempt]})
                return httpx.Response(200, json=payload)
            return reply

        def approve(label, content):
            approvals.append((label, content))
            return True

        def inspect_worker(root, *args):
            self.assertIn((f"Run {target} in Docker?", valid), approvals)
            self.assertEqual((root / "code" / f"{target}.py").read_bytes(), valid.encode("utf-8"))
            return worker(root, *args)

        self.response, self.review, self.fake_worker = response, approve, inspect_worker
        self.assertEqual(self.collect(2)["status"], "PASS")
        history = CandidateHistory(self.run_dir / "code")
        rows = history.store.read_run(history.run_id)
        candidates = [r for r in rows if r["type"] == "candidate" and r["step_id"] == target]
        self.assertEqual([r["code_sha256"] for r in candidates],
                         [hashlib.sha256(code.encode("utf-8")).hexdigest() for code in replies])
        self.assertEqual([r["previous_candidate_id"] for r in candidates[1:]],
                         [r["record_id"] for r in candidates[:2]])
        self.assertEqual([r["candidate_id"] for r in rows if r["type"] == "generation_error"],
                         [r["record_id"] for r in candidates[:2]])
        self.assertEqual([r["candidate_id"] for r in rows if r["type"] == "review"
                          and r["candidate_id"] in {c["record_id"] for c in candidates}], [candidates[-1]["record_id"]])
        start, = [r for r in rows if r["type"] == "execution_started"]
        self.assertEqual(start["candidates"][target], candidates[-1]["record_id"])
        self.assertEqual((self.posts[target], sum(self.posts.values())), (3, 33))
        verify(2, self.run_dir)

    def test_measured_select_rejections_preserve_lineage_and_approval_boundaries(self):
        target = "data_work_summary_score22"
        response = self.response
        bad = ("df = datasets['WORK.SUMMARY_SCORE21'].copy()\n"
               "conditions = [df['count'] == 1]\nchoices = ['eligible ']\n"
               "df['group'] = np.select(conditions, choices, default=np.nan)")
        loc_candidate = ("df = datasets['WORK.SUMMARY_SCORE21'].copy()\ndf['group'] = np.nan\n"
                         "df.loc[df['report_indicator'] == 1, 'group'] = 'eligible '\noutputs = {'WORK.SUMMARY_SCORE22': df}")
        worker = self.fake_worker
        def failed_assignment(root, *args):
            payload = json.loads(worker(root, *args))
            if (root / "code" / f"{target}.py").read_text() == loc_candidate:
                entry = next(s for s in payload["steps"] if s["id"] == target)
                entry.update(status="failed", error="Invalid value 'eligible ' for dtype 'float64'")
                payload["tables"] = {}
            return json.dumps(payload).encode()
        self.fake_worker = failed_assignment
        def respond(request):
            reply = response(request)
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            if f"Step ID: {target}\n" in prompt and (self.posts[target] <= 2 or scenario == "exhausted"):
                payload = reply.json()
                code = [bad, bad + ".astype(object)", loc_candidate][self.posts[target] - 1]
                payload["candidates"][0]["content"]["parts"][0]["text"] = json.dumps({"python_code": code})
                return httpx.Response(200, json=payload)
            return reply
        self.response = respond
        for scenario in ("declined", "pass", "exhausted"):
            allow = scenario != "declined"
            with self.subTest(scenario=scenario):
                self.run_dir = self.folder / scenario
                self.posts.clear()
                self.review = lambda label, _: allow or not label.startswith("Send this feedback")
                result = self.collect(2)
                history = CandidateHistory(self.run_dir / "code")
                rows = history.store.read_run(history.run_id)
                candidates = [r for r in rows if r["type"] == "candidate" and r["step_id"] == target]
                requests = [r for r in rows if r["type"] == "repair_request"]
                rejections = [r for r in rows if r["type"] == "generation_error"]
                reviews = {r["candidate_id"] for r in rows if r["type"] == "review"}
                approvals = [r for r in rows if r["type"] == "feedback_review"]
                self.assertEqual([r["approved"] for r in approvals], [True, True] if allow else [False])
                self.assertEqual([r["repair_request_id"] for r in approvals], [r["record_id"] for r in requests])
                self.assertEqual([r["candidate_id"] for r in rejections],
                                 [r["record_id"] for r in candidates[:2]])
                self.assertTrue(reviews.isdisjoint(r["candidate_id"] for r in rejections))
                self.assertEqual(self.posts[target], 3 if allow else 1)
                if allow:
                    self.assertEqual(result["status"], "FAIL" if scenario == "exhausted" else "PASS")
                    replay, = [r for r in rows if r["type"] == "execution_started"]
                    self.assertEqual(replay["candidates"][target], candidates[-1]["record_id"])
                    self.assertEqual([r["previous_candidate_id"] for r in candidates[1:]],
                                     [r["record_id"] for r in candidates[:-1]])
                    self.assertIn(candidates[-1]["record_id"], reviews)
                    self.assertIn(candidates[0]["record_id"], requests[-1]["feedback"])
                    self.assertIn("before a result can be cast", requests[-1]["feedback"])
                    self.assertEqual(sum(self.posts.values()), 33)
                    verify(2, self.run_dir)
                else:
                    self.assertEqual(result["status"], "REVIEW_REQUIRED")
                    self.assertFalse((self.run_dir / "executions").exists())

    def test_invalid_select_in_runtime_replacement_skips_review_and_replay(self):
        self.failures = 1
        target = self.first_step[2]
        respond = self.response
        def invalid_repair(request):
            reply = respond(request)
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            if f"Step ID: {target}\n" in prompt and self.posts[target] == 2:
                payload = reply.json()
                payload["candidates"][0]["content"]["parts"][0]["text"] = json.dumps(
                    {"python_code": "label = np.select([[True]], ['active '], default=np.nan).astype(object)"})
                return httpx.Response(200, json=payload)
            return reply
        self.response = invalid_repair
        self.assertEqual(self.collect(2)["status"], "PASS")
        history = CandidateHistory(self.run_dir / "code")
        rows = history.store.read_run(history.run_id)
        first, rejected, final = [r for r in rows if r["type"] == "candidate" and r["step_id"] == target]
        self.assertEqual(rejected["previous_candidate_id"], first["record_id"])
        self.assertEqual(final["previous_candidate_id"], rejected["record_id"])
        self.assertEqual([r["candidates"][target] for r in rows if r["type"] == "execution_started"],
                         [first["record_id"], final["record_id"]])
        self.assertEqual([r["candidate_id"] for r in rows if r["type"] == "review" and
                          r["candidate_id"] in {first["record_id"], rejected["record_id"], final["record_id"]}],
                         [first["record_id"], final["record_id"]])
        self.assertEqual([r["approved"] for r in rows if r["type"] == "feedback_review"], [True, True])
        self.assertEqual(sum(self.posts.values()), 33)
        verify(2, self.run_dir)

    def inject_shared_macro_failure(self, *, real=False, failing_candidates=1):
        response = self.response
        worker = self.fake_worker

        def broken_first_candidate(request):
            result = response(request)
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            if "Step ID: kmeans_macro\n" not in prompt or self.posts["kmeans_macro"] > failing_candidates:
                return result
            payload = result.json()
            code = f"def kmeans(df, out, grp):\n    raise ValueError({MACRO_FAILURE!r})"
            payload["candidates"][0]["content"]["parts"][0]["text"] = json.dumps({"python_code": code})
            return httpx.Response(200, json=payload)

        def report_failed_callers(root, *args):
            payload = json.loads(worker(root, *args))
            macro = (root / "code" / "kmeans_macro.py").read_text(encoding="utf-8")
            if MACRO_FAILURE in macro:
                for row in payload["steps"]:
                    if row["id"] in KMEANS_CALLERS:
                        row.update(status="failed", error=f"ValueError: {MACRO_FAILURE}")
                payload["tables"] = {}
            return json.dumps(payload).encode()

        self.response = broken_first_candidate
        if not real:
            self.fake_worker = report_failed_callers

    def test_program0_first_try_and_preserved_demo(self):
        self.assertEqual(self.collect(0)["status"], "PASS")
        run = self.exported()
        self.assertEqual((run["first_try_passed"], run["first_try_measured"]), (33, 33))
        self.assertTrue(all(s["fix_attempts"] == 0 for s in run["steps"]))
        self.assertIsNone(run["cost_usd"])
        self.assertEqual(len(run["outputs"]), 3)
        verify(0, self.run_dir)
        demo = ROOT / "demo/results.json"
        dest = self.folder / "candidate.json"
        args = ["--append-to", str(demo), "--step-run", str(self.run_dir), "--output", str(dest)]
        migration_results.main(args)
        saved = json.loads(demo.read_text())
        self.assertEqual(json.loads(dest.read_text()), {**saved, "runs": [*saved["runs"], run]})
        with self.assertRaises(FileExistsError):
            migration_results.main(args)
        with self.assertRaises(FileExistsError):
            self.collect(0)
        csv, = self.run_dir.glob("executions/*/LESS100_MEASURE.csv")
        csv.write_text("wrong_column\n0\n")
        with self.assertRaisesRegex(ValueError, "LESS100_MEASURE"):
            verify(0, self.run_dir)

    def test_program2_sort_key_context_reaches_producer_and_worker(self):
        worker, respond = self.fake_worker, self.response
        checks = []

        def inspect_prompt(request):
            body = json.loads(request.content)
            prompt = body["contents"][0]["parts"][0]["text"]
            if "Step ID: call_report\n" in prompt:
                self.assertIn("Required output columns from downstream SAS PROC SORT BY statements", prompt)
                self.assertIn('"WORK.REPORT_INDICATOR": {"proc_sort_work_report_indicator": ["PROVIDER_ID"]}', prompt)
                self.assertIn("Required output columns from the called SAS macro's KEEP= list", prompt)
                self.assertIn('"report_indicator"', prompt)
                self.assertIn('"MortSafe_Group_cnt"', prompt)
                checks.append("prompt")
            if "Step ID: call_nation_avg_5\n" in prompt or "Step ID: nation_avg_macro\n" in prompt:
                self.assertIn("Resolved SAS call arguments", prompt)
                self.assertIn('"indata": "PROCESS"', prompt)
                self.assertIn('"var": "Prc_of_Care_Grp_Score_Nat"', prompt)
                self.assertIn('"publish": "WORK.PROCESS_AVG"', prompt)
            if "Step ID: data_work_summary_score21\n" in prompt:
                self.assertIn('SAS MERGE BY keys (one column per logical key in the output): ["PROVIDER_ID"]', prompt)
                checks.append("MERGE prompt")
            if "Step ID: data_work_cnt_s_str\n" in prompt:
                self.assertIn('Required columns from the inputs of this SAS SET', prompt)
                self.assertIn('"WORK.CNT_S_STR": ["provider_ID", "Star", "cnt_grp"]', prompt)
                checks.append("SET prompt")
            return respond(request)

        def inspect_plan(root, *args):
            plan = {s["id"]: s for s in json.loads((root / "job.json").read_bytes())["plan"]}
            self.assertEqual({"WORK.CNT_S_STR": ["provider_ID", "Star", "cnt_grp"]},
                             plan["data_work_cnt_s_str"]["set_columns"])
            self.assertNotIn("set_columns", plan["data_star_2025jul"])
            self.assertEqual(plan["data_star_2025jul"]["merge_keys"], ["PROVIDER_ID"])
            self.assertEqual(plan["data_work_summary_score21"]["merge_keys"], ["PROVIDER_ID"])
            self.assertEqual(plan["call_report"]["sort_key_contracts"],
                             {"WORK.REPORT_INDICATOR": {"proc_sort_work_report_indicator": ["PROVIDER_ID"]}})
            self.assertNotIn("sort_key_contracts", plan["proc_sort_work_report_indicator"])
            expected_keep = ["provider_id", "report_indicator", "Patient_Experience_cnt", "Outcomes_Readmission_cnt",
                             "Outcomes_Mortality_cnt", "Outcomes_safety_cnt", "Process_cnt",
                             "Total_measure_group_cnt", "MortSafe_Group_cnt"]
            self.assertEqual({"WORK.REPORT_INDICATOR": expected_keep}, plan["call_report"]["macro_keep_columns"])
            self.assertNotIn("macro_keep_columns", plan["proc_sort_work_report_indicator"])
            self.assertEqual({"WORK.PROCESS_AVG": ["Prc_of_Care_Grp_Score_Nat"]},
                             plan["call_nation_avg_5"]["macro_keep_columns"])
            checks.append("worker")
            return worker(root, *args)

        self.response, self.fake_worker = inspect_prompt, inspect_plan
        self.assertEqual(self.collect(2)["status"], "PASS")
        self.assertEqual(checks, ["prompt", "MERGE prompt", "SET prompt", "worker"])
        self.assertEqual(sum(self.posts.values()), 31)
        verify(2, self.run_dir)

    def test_program2_repair_and_request_attribution(self):
        self.failures = 1
        self.transport_errors = 1
        prompts = []
        normal_response = self.response

        def capture(request):
            prompts.append(json.loads(request.content)["contents"][0]["parts"][0]["text"])
            return normal_response(request)

        self.response = capture
        self.assertEqual(self.collect(2)["status"], "PASS")
        run = self.exported()
        self.assertEqual((run["first_try_passed"], run["first_try_measured"]), (30, 31))
        fixed, = [s for s in run["steps"] if s["fix_attempts"]]
        self.assertEqual((fixed["id"], fixed["fix_attempts"], fixed["first_try_success"]), ("call_report", 1, False))
        calls = json.loads((self.run_dir / "requests.json").read_text())["api_requests"]
        self.assertEqual(len(calls), sum(self.posts.values()))
        self.assertEqual((calls[0]["status"], calls[0]["usage"]), ("failed", None))
        self.assertEqual(calls[-1]["usage"]["total_token_count"], 10)
        h = CandidateHistory(self.run_dir / "code")
        records = h.store.read_run(h.run_id)
        request, = [r for r in records if r["type"] == "repair_request"]
        self.assertEqual(calls[-1]["repair_request_id"], request["record_id"])
        macro, = [r for r in records if r["type"] == "candidate" and r["step_id"] == "report_macro"]
        self.assertEqual(request["macro_candidates"], {"report_macro": macro["record_id"]})
        self.assertIn(macro["record_id"], prompts[-1])
        self.assertIn(macro["code"], prompts[-1])
        _, globals_ = measure_steps.program2_inputs()
        macro_prompt = next(p for p in prompts if "Step ID: report_macro\n" in p)
        caller_prompts = [p for p in prompts if "Step ID: call_report\n" in p]
        for p in [macro_prompt, *caller_prompts]:
            self.assertIn(json.dumps(globals_["measure_OM"]), p)
        for p in caller_prompts:
            self.assertIn('"measure_OS_cnt": "8"', p)
            self.assertIn("Staged input columns in order with pandas types", p)
            self.assertNotIn("runtime (set by", p)
        self.assertTrue(all("std_MORT_30_AMI" not in p for p in prompts if "Step ID: kmeans_macro\n" in p))
        self.assertIn(request["feedback"], prompts[-1])
        self.assertTrue(all("Shared macro report_macro" not in prompt for prompt in prompts[:-1]))
        self.assertNotIn("def kmeans(", prompts[-1])
        verify(2, self.run_dir)
        path = self.run_dir / "requests.json"
        journal = json.loads(path.read_bytes())
        del journal["api_requests"][0]
        path.write_text(json.dumps(journal), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Request slots differ"):
            verify(2, self.run_dir)

    def test_upstream_context_excludes_overwritten_values_and_shadowed_parameters(self):
        frame = pd.DataFrame({"first": [1], "second": ["x"]})
        plan = [
            {"id": "macro", "kind": "macro", "sas_code": "&LOCAL &group", "macro_vars": {"local": "macro parameter"}},
            {"id": "use", "kind": "data", "sas_code": "", "depends_on": ["macro"], "inputs": ["work.a"],
             "outputs": ["WORK.A"]},
            {"id": "set", "kind": "data", "sas_code": "&group", "macro_vars": {"group": "runtime (set in this step)"}},
            {"id": "later", "kind": "data", "sas_code": "&group", "depends_on": ["macro"], "inputs": ["WORK.A"]},
        ]
        measure_steps._add_upstream_context(plan, {"WORK.A": frame}, {"GROUP": "first second", "local": "unused"})
        self.assertEqual(plan[0]["upstream_macro_vars"], {"GROUP": "first second"})
        self.assertEqual(plan[1]["upstream_macro_vars"], {"GROUP": "first second"})
        self.assertEqual(list(plan[1]["input_schema"]["work.a"]), ["first", "second"])
        self.assertNotIn("input_schema", plan[-1])
        self.assertNotIn("upstream_macro_vars", plan[-1])

    def test_exhausted_candidates(self):
        self.failures = 3
        self.assertEqual(self.collect(2)["status"], "FAIL")
        run = self.exported()
        self.assertEqual(self.posts["call_report"], 3)
        self.assertEqual(next(s for s in run["steps"] if s["id"] == "call_report")["fix_attempts"], 2)

    def test_redirected_macro_uses_separate_reviews_and_preserves_history(self):
        self.inject_shared_macro_failure()
        dispatches = []
        reviews = []
        normal_response = self.response

        def respond(request):
            dispatches.append(self.clock)
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            if "Failed caller call_kmeans " in prompt:
                self.assertEqual(reviews[-1], "Send this feedback to Gemini for kmeans_macro?")
            return normal_response(request)

        def select(caller, evidence, choices):
            self.assertEqual(caller, "call_kmeans")
            self.assertIn(MACRO_FAILURE, evidence)
            self.assertEqual(choices, {"call_kmeans": 2, "kmeans_macro": 2})
            reviews.append("target selected")
            return "kmeans_macro"

        def review(label, content):
            if label.startswith("Send this feedback"):
                self.assertEqual(reviews[-1], "target selected")
                self.assertIn("Preserve the calling contract.", content)
                self.assertIn(MACRO_FAILURE, content)
            reviews.append(label)
            return True

        self.response = respond
        self.review = review
        self.assertEqual(self.collect(2, select_repair_target=select)["status"], "PASS")
        self.assertEqual(reviews[-3:], ["target selected", "Send this feedback to Gemini for kmeans_macro?",
                                       "Run replacement for kmeans_macro in Docker?"])
        self.assertEqual(dispatches, list(range(0, 160, 5)))
        self.assertEqual({step for step in self.posts if self.posts[step] != 1}, {"kmeans_macro"})
        verify(2, self.run_dir)
        rows = {s["id"]: s for s in self.exported()["steps"]}
        self.assertEqual(rows["kmeans_macro"]["fix_attempts"], 1)
        self.assertTrue(all(rows[c]["fix_attempts"] == 0 and rows[c]["first_try_success"] is False
                            and rows[c]["status"] == "ok" for c in KMEANS_CALLERS))
        history = CandidateHistory(self.run_dir / "code")
        records = history.store.read_run(history.run_id)
        repair, = [r for r in records if r["type"] == "repair_request"]
        original, replacement = [r for r in records if r["type"] == "candidate" and r["step_id"] == "kmeans_macro"]
        caller, = [r for r in records if r["type"] == "candidate" and r["step_id"] == "call_kmeans"]
        self.assertEqual(repair["triggering_caller"], {"step_id": "call_kmeans", "candidate_id": caller["record_id"]})
        self.assertEqual(replacement["previous_candidate_id"], original["record_id"])
        self.assertEqual(replacement["repair_request_id"], repair["record_id"])
        ledger = json.loads((self.run_dir / "requests.json").read_bytes())["api_requests"]
        self.assertEqual((ledger[-1]["step_ids"], ledger[-1]["repair_request_id"]),
                         (["kmeans_macro"], repair["record_id"]))

    def test_automatic_target_does_not_approve_feedback(self):
        self.inject_shared_macro_failure()
        worker = self.fake_worker

        def report_with_hint(root, *args):
            payload = json.loads(worker(root, *args))
            for row in payload["steps"]:
                if row["id"] == "call_kmeans":
                    row["repair_hint"] = {"target": "kmeans_macro", "reason": "Literal FASTCLUS VAR is a list.",
                                          "automatic": True}
            return json.dumps(payload).encode()

        self.fake_worker = report_with_hint
        self.review = lambda label, _: not label.startswith("Send this feedback")
        with patch("builtins.input", return_value="ACCEPT") as answer, patch.object(measure_steps, "_show_review"):
            result = self.collect(2, select_repair_target=measure_steps._select_repair_target)
        self.assertEqual(result["status"], "REVIEW_REQUIRED")
        answer.assert_not_called()
        self.assertEqual(sum(self.posts.values()), 31)
        history = CandidateHistory(self.run_dir / "code")
        records = history.store.read_run(history.run_id)
        request, = [r for r in records if r["type"] == "repair_request"]
        review, = [r for r in records if r["type"] == "feedback_review"]
        self.assertEqual(request["step_ids"], ["kmeans_macro"])
        self.assertFalse(review["approved"])
        self.assertFalse(any(s["fix_attempts"] for s in self.exported()["steps"]))

    def test_target_prompt_can_override_suggestion_or_stop(self):
        choices = {"call": 2, "macro": 1}
        for response, expected in (("call", "call"), ("", None)):
            with self.subTest(response=response), patch("builtins.input", return_value=response), \
                    patch.object(measure_steps, "_show_review"), patch("builtins.print"):
                target = measure_steps._select_repair_target("call", "error", choices,
                                                             recommendation=("macro", "reason"))
                self.assertEqual(target, expected)

    def test_declining_any_redirect_review_stops_the_run(self):
        normal_response, normal_worker = self.response, self.fake_worker
        for decision, posts in (("target", 31), ("feedback", 31), ("replacement", 32)):
            with self.subTest(decision=decision):
                self.run_dir = self.folder / decision
                self.posts.clear()
                self.response, self.fake_worker = normal_response, normal_worker
                self.inject_shared_macro_failure()

                def review(label, _):
                    return not ((decision == "feedback" and label.startswith("Send this feedback")) or
                                (decision == "replacement" and label.startswith("Run replacement")))

                self.review = review
                target = None if decision == "target" else "kmeans_macro"
                result = self.collect(2, select_repair_target=lambda *_: target)
                self.assertEqual(result["status"], "REVIEW_REQUIRED")
                self.assertEqual(sum(self.posts.values()), posts)
                self.assertEqual(len(list((self.run_dir / "executions").iterdir())), 1)
                self.assertIn(MACRO_FAILURE, (self.run_dir / "code" / "kmeans_macro.py").read_text())
                fixed = [s["id"] for s in self.exported()["steps"] if s["fix_attempts"]]
                self.assertEqual(fixed, ["kmeans_macro"] if posts == 32 else [])

    def test_http_duplicate_consumes_slot_and_gets_new_feedback_without_replay(self):
        self.inject_shared_macro_failure(failing_candidates=2)
        response = self.response
        reviews, prompts = [], []

        def respond(request):
            body = json.loads(request.content)
            prompt = body["contents"][0]["parts"][0]["text"]
            if "Failed caller call_kmeans " in prompt:
                self.assertEqual(reviews[-1][0], "Send this feedback to Gemini for kmeans_macro?")
                self.assertIn(reviews[-1][1], prompt)
                self.assertIn("pd.merge` requires exact column labels", json.dumps(body["systemInstruction"]))
                prompts.append(prompt)
            return response(request)

        self.response = respond

        def review(label, content):
            reviews.append((label, content))
            return True

        self.review = review
        self.assertEqual(self.collect(2, select_repair_target=lambda *_: "kmeans_macro")["status"], "PASS")
        first, second = prompts
        self.assertNotIn("byte-identical", first)
        self.assertIn("byte-identical", second)
        replacements = [label for label, _ in reviews if label.startswith("Run replacement")]
        self.assertEqual(replacements, ["Run replacement for kmeans_macro in Docker?"])
        self.assertEqual(len(list((self.run_dir / "executions").iterdir())), 2)
        self.assertEqual(sum(self.posts.values()), 33)
        self.assertEqual([s["fix_attempts"] for s in self.exported()["steps"] if s["fix_attempts"]], [2])
        verify(2, self.run_dir)

    def test_redirected_macro_transport_retry_respects_the_50_post_cap(self):
        self.inject_shared_macro_failure()
        normal_response = self.response
        posts = []

        def respond(request):
            posts.append(request.method)
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            if (len(posts) <= 36 and len(posts) % 2) or "Failed caller call_kmeans " in prompt:
                return httpx.Response(503, json={"error": {"message": "offline failure"}})
            return normal_response(request)

        self.response = respond
        with self.assertRaisesRegex(ValueError, "50-request limit"):
            self.collect(2, select_repair_target=lambda *_: "kmeans_macro")
        self.assertEqual(posts, ["POST"] * 50)
        history = CandidateHistory(self.run_dir / "code")
        rows = history.store.read_run(history.run_id)
        repair, = [r for r in rows if r["type"] == "repair_request"]
        rejected, = [r for r in rows if r["type"] == "request_rejected"]
        self.assertEqual((rejected["step_id"], rejected["repair_request_id"], rejected["request_number"]),
                         ("kmeans_macro", repair["record_id"], 2))
        ledger = json.loads((self.run_dir / "requests.json").read_bytes())["api_requests"]
        self.assertEqual((ledger[-1]["step_ids"], ledger[-1]["repair_request_id"], ledger[-1]["status"]),
                         (["kmeans_macro"], repair["record_id"], "failed"))
        self.assertEqual([s["id"] for s in self.exported()["steps"] if s["fix_attempts"]], ["kmeans_macro"])

    def inject_validation_failure(self):
        """Inject a retained-column omission into the reviewed summary producer's first reply."""
        original_response, worker = self.response, self.fake_worker
        target = "data_work_summary_score"
        field = "std_weight_PatientExperience"

        def omit_member(request):
            reply = original_response(request)
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            if f"Step ID: {target}\n" in prompt and self.posts[target] == 1:
                body = reply.json()
                part = body["candidates"][0]["content"]["parts"][0]
                source = json.loads(part["text"])["python_code"]
                part["text"] = json.dumps({"python_code": source +
                                         f"\noutputs['WORK.SUMMARY_SCORE'].drop(columns=['{field}'], inplace=True)"})
                return httpx.Response(200, json=body)
            return reply

        def omit_from_worker(root, *args):
            payload = json.loads(worker(root, *args))
            if "inplace=True)" in (root / "code" / f"{target}.py").read_text():
                entry = next(s for s in payload["steps"] if s["id"] == target)
                entry["absent_retained_columns"] = [field.upper()]
                table = data_io.load_sas_output("STAR_2025JUL").drop(columns=[field])
                payload["tables"]["STAR_2025JUL"] = table.to_csv(index=False)
            return json.dumps(payload).encode()

        self.response, self.fake_worker = omit_member, omit_from_worker
        return target

    def test_validation_repair_links_approved_candidate_and_compares_both_outputs(self):
        target = self.inject_validation_failure()
        def select(output, evidence, choices):
            self.assertIn(target, choices)
            self.assertIn("SUMMARY_SCORE", evidence)
            return target, "The producer drops its retained SAS array member before the downstream merge."
        self.assertEqual(self.collect(2, select_validation_target=select)["status"], "PASS")
        history = CandidateHistory(self.run_dir / "code")
        records = history.store.read_run(history.run_id)
        request, = [r for r in records if r["type"] == "repair_request"]
        self.assertEqual([target], request["step_ids"])
        trigger = request["validation_trigger"]
        self.assertEqual((trigger["output"], trigger["attribution"]), ("STAR_2025JUL", "reviewer"))
        self.assertNotIn("010001", request["feedback"])
        self.assertNotIn("examples", request["feedback"])
        first, last = [r for r in records if r["type"] == "execution_started"]
        self.assertEqual(first["execution_id"], request["execution_id"])
        self.assertEqual(first["candidates"][target], trigger["candidate_id"])
        self.assertEqual([target], [s for s in first["candidates"] if first["candidates"][s] != last["candidates"][s]])
        self.assertTrue(any(r["type"] == "feedback_review" and r["approved"] and
                            r["repair_request_id"] == request["record_id"] for r in records))
        self.assertTrue(any(r["type"] == "review" and r["approved"] and
                            r["candidate_id"] == last["candidates"][target] for r in records))
        results = [r["outputs"] for r in records if r["type"] == "run_finished"]
        self.assertEqual([["FAIL", "PASS"], ["PASS", "PASS"]],
                         [[o["STAR_2025JUL"]["status"], o["NATIONAL_AVERAGE_2025JUL"]["status"]] for o in results])
        self.assertEqual(sum(s["fix_attempts"] for s in self.exported()["steps"]), 1)
        verify(2, self.run_dir)

    def test_validation_declines_and_request_ceiling_preserve_first_execution(self):
        target = self.inject_validation_failure()
        def select(*_):
            return target, "Restore the omitted retained array member."
        for stage in ("feedback", "replacement", "budget"):
            with self.subTest(stage=stage):
                self.run_dir = self.folder / stage
                self.posts.clear()
                prefix = {"feedback": "Send this feedback", "replacement": "Run replacement", "budget": "unused"}[stage]
                self.review = lambda label, _: not label.startswith(prefix)
                if stage == "budget":
                    with self.assertRaisesRegex(ValueError, "request limit"):
                        self.collect(2, limit=31, select_validation_target=select)
                else:
                    self.assertEqual(self.collect(2, select_validation_target=select)["status"], "REVIEW_REQUIRED")
                self.assertEqual(sum(self.posts.values()), 32 if stage == "replacement" else 31)
                self.assertEqual(len(list((self.run_dir / "executions").iterdir())), 1)

    def test_reviewed_validation_target_shares_budget_and_rejects_ineffective_replies(self):
        worker = self.fake_worker
        def wrong_output(root, *args):
            payload = json.loads(worker(root, *args))
            payload["tables"]["NATIONAL_AVERAGE_2025JUL"] = "wrong_column\n0\n"
            return json.dumps(payload).encode()
        self.fake_worker = wrong_output
        target = "data_national_average_2025jul"
        def select(output, evidence, choices):
            self.assertIn(target, choices)
            return target, "Check the SAS positional merge and its required output columns."
        self.assertEqual(self.collect(2, select_validation_target=select)["status"], "FAIL")
        self.assertEqual(self.posts[target], 3)
        history = CandidateHistory(self.run_dir / "code")
        records = history.store.read_run(history.run_id)
        self.assertEqual(len([r for r in records if r["type"] == "generation_error"]), 2)
        self.assertEqual(len([r for r in records if r["type"] == "execution_started"]), 1)
        verify(2, self.run_dir)

    def test_validation_rechecks_previously_passing_output_and_allows_review_stop(self):
        target = self.inject_validation_failure()
        worker = self.fake_worker
        def regresses(root, *args):
            payload = json.loads(worker(root, *args))
            if self.posts["data_work_summary_score"] == 2:
                payload["tables"]["NATIONAL_AVERAGE_2025JUL"] = "unexpected\n0\n"
            return json.dumps(payload).encode()
        self.fake_worker = regresses
        calls = []
        def stop(output, evidence, choices):
            if output == "STAR_2025JUL":
                return target, "Restore the missing member at its array declaration."
            calls.append(output)
            self.assertIn("data_national_average_2025jul", choices)
            self.assertNotIn("unexpected", evidence)
            return None
        self.assertEqual(self.collect(2, select_validation_target=stop)["status"], "REVIEW_REQUIRED")
        self.assertEqual(calls, ["NATIONAL_AVERAGE_2025JUL"])
        self.assertEqual(sum(self.posts.values()), 32)

    @unittest.skipUnless(os.getenv("ISSUE43_TEST_DOCKER") == "1", "requires local WSL/Linux Docker image")
    def test_synthetic_validation_repair_executes_replacement_in_docker(self):
        from tests.test_step_runner import data_step
        plan = [data_step("compute", inputs=("WORK.INPUT",), outputs=("WORK.CALC",)),
                data_step("publish", inputs=("WORK.CALC",), outputs=("STAR_2025JUL",), depends=["compute"]),
                data_step("average", inputs=("WORK.INPUT",), outputs=("NATIONAL_AVERAGE_2025JUL",))]
        plan[0]["sas_code"] = "data calc; set input; array a(1) retained; retained=x*2; run;"
        plan[1]["sas_code"] = "data star_2025jul; set calc; run;"
        plan[2]["sas_code"] = "proc sql; create table national_average_2025jul as select mean(x) as avg from input; quit;"
        sources = {"compute": "outputs = {'WORK.CALC': datasets['WORK.INPUT'].assign(retained=lambda d: d.x*2)}",
                   "publish": "outputs = {'STAR_2025JUL': datasets['WORK.CALC'].copy()}",
                   "average": "outputs = {'NATIONAL_AVERAGE_2025JUL': pd.DataFrame({'avg':[datasets['WORK.INPUT'].x.mean()]})}"}
        data = pd.DataFrame({"PROVIDER_ID": ["001", "002"], "x": [1., 3.]})
        refs = {"STAR_2025JUL": data.assign(retained=[2., 6.]), "NATIONAL_AVERAGE_2025JUL": pd.DataFrame({"avg": [2.]})}

        def response(request):
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            step = re.search(r"Step ID: (\w+)", prompt)[1]
            self.posts[step] += 1
            code = sources[step]
            if step == "compute" and self.posts[step] == 1:
                code = "outputs = {'WORK.CALC': datasets['WORK.INPUT'].copy()}"
            return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [
                {"text": json.dumps({"python_code": code})}]}}]})

        self.response = response
        with patch.object(measure_steps, "build_step_plan", return_value=plan), \
                patch.object(measure_steps, "program2_inputs", return_value=({"WORK.INPUT": data}, {})), \
                patch.object(data_io, "load_sas_output", side_effect=lambda name: refs[name.upper()]):
            self.assertEqual(self.collect(2, real=True)["status"], "PASS")
            self.assertEqual(self.posts, {"compute": 2, "publish": 1, "average": 1})
            verify(2, self.run_dir)

    def test_output_mismatch_after_successful_execution_without_attribution_stops(self):
        worker = self.fake_worker

        def wrong_output(root, *args):
            payload = json.loads(worker(root, *args))
            payload["tables"]["NATIONAL_AVERAGE_2025JUL"] = "wrong_column\n0\n"
            return json.dumps(payload).encode()

        self.fake_worker = wrong_output
        self.assertEqual(self.collect(2)["status"], "FAIL")
        run = self.exported()
        self.assertEqual(run["outputs"]["NATIONAL_AVERAGE_2025JUL"]["status"], "FAIL")
        self.assertEqual(run["first_try_passed"], 31)
        self.assertTrue(all(s["fix_attempts"] == 0 for s in run["steps"]))
        self.assertEqual(sum(self.posts.values()), 31)

    def test_ordered_schema_is_sent_and_reversed_empty_output_still_fails(self):
        prompts = []
        response = self.response
        worker = self.fake_worker

        def capture(request):
            prompts.append(json.loads(request.content)["contents"][0]["parts"][0]["text"])
            return response(request)

        def reversed_output(root, *args):
            payload = json.loads(worker(root, *args))
            payload["tables"]["LESS100_MEASURE"] = "measure_name,freq\n"
            return json.dumps(payload).encode()

        self.response = capture
        self.fake_worker = reversed_output
        self.assertEqual(self.collect(0)["status"], "FAIL")
        run = self.exported()
        self.assertIs(run["configuration"]["column_context"], True)
        self.assertEqual(run["outputs"]["LESS100_MEASURE"]["status"], "FAIL")
        self.assertEqual((run["first_try_passed"], sum(self.posts.values())), (33, 33))
        prompts_with_schema = [prompt for prompt in prompts if '"LESS100_MEASURE":' in prompt]
        self.assertEqual(len(prompts_with_schema), 1)
        self.assertIn("Step ID: data_less100_measure\n", prompts_with_schema[0])
        self.assertIn('Ordered SAS output columns: {"LESS100_MEASURE": ["freq", "measure_name"]}',
                      prompts_with_schema[0])

    def test_declined_initial_review(self):
        self.review = lambda *_: False
        self.assertEqual(self.collect(2)["status"], "REVIEW_REQUIRED")
        self.assertEqual(self.exported()["first_try_measured"], 0)
        self.assertFalse((self.run_dir / "executions").exists())

    def test_changed_reviewed_file(self):
        def edit(label, code):
            if "call_report" in label:
                (self.run_dir / "code/call_report.py").write_text("pass")
            return True
        self.review = edit
        with self.assertRaisesRegex(ValueError, "changed after review"):
            self.collect(2)
        self.assertFalse((self.run_dir / "executions").exists())

    def test_interrupted_worker(self):
        worker = self.fake_worker
        self.failures = 1

        def interrupt_repair(root, *args):
            if self.posts["call_report"] == 2:
                raise KeyboardInterrupt
            return worker(root, *args)

        self.fake_worker = interrupt_repair
        with self.assertRaises(KeyboardInterrupt):
            self.collect(2)
        run = self.exported()
        self.assertEqual((run["status"], run["first_try_measured"], run["outputs"]), ("INCOMPLETE", 31, {}))
        repaired, = [s for s in run["steps"] if s["fix_attempts"]]
        self.assertEqual((repaired["id"], repaired["first_try_success"], repaired["fix_attempts"]),
                         ("call_report", False, 1))
        self.assertEqual(sum(self.posts.values()), 32)
        self.assertEqual(len(list(self.run_dir.glob("executions/*/validation.json"))), 1)
        failed, = self.run_dir.glob("executions/*/execution_failure.json")
        self.assertEqual(json.loads(failed.read_bytes())["classification"], "interrupted")

    def test_docker_failure_records_error_without_spending_another_request(self):
        worker = self.fake_worker
        self.failures = 1

        def fail_after_repair(root, *args):
            if self.posts["call_report"] == 2:
                raise DockerExecutionError("attach_exit", "container_attach")
            return worker(root, *args)

        self.fake_worker = fail_after_repair
        with self.assertRaisesRegex(DockerExecutionError, "attach_exit"):
            self.collect(2)
        measurement = json.loads((self.run_dir / "measurement.json").read_bytes())
        self.assertEqual(measurement["status"], "ERROR")
        self.assertEqual(sum(self.posts.values()), 32)
        self.assertEqual(len(list(self.run_dir.glob("executions/*/validation.json"))), 1)
        failed, = self.run_dir.glob("executions/*/execution_failure.json")
        self.assertEqual(json.loads(failed.read_bytes())["classification"], "attach_exit")

    def test_declined_feedback_or_replacement(self):
        for prefix, calls in (("Send this feedback", 1), ("Run replacement", 2)):
            with self.subTest(prefix=prefix):
                self.run_dir = self.folder / str(calls)
                self.posts.clear()
                self.failures = 1
                self.review = lambda label, _: not label.startswith(prefix)
                self.assertEqual(self.collect(2)["status"], "REVIEW_REQUIRED")
                self.assertEqual(self.posts["call_report"], calls)
                h = CandidateHistory(self.run_dir / "code")
                rows = h.store.read_run(h.run_id)
                self.assertEqual(sum(r["type"] == "execution_started" for r in rows), 1)
                feedback, = [r for r in rows if r["type"] == "feedback_review"]
                self.assertEqual(feedback["approved"], calls == 2)
                self.assertEqual(self.exported()["outputs"].keys(), set(PROGRAM_OUTPUTS[2]))
                self.assertEqual(sum(s["fix_attempts"] for s in self.exported()["steps"]), calls - 1)

    def test_interrupt_during_post_preserves_the_reservation(self):
        def interrupt(request):
            calls = json.loads((self.run_dir / "requests.json").read_text())["api_requests"]
            self.assertEqual((len(calls), calls[0]["status"], calls[0]["usage"]), (1, "reserved", None))
            raise KeyboardInterrupt

        self.response = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.collect(0)
        call, = json.loads((self.run_dir / "requests.json").read_text())["api_requests"]
        self.assertIsNone(call["elapsed_seconds"])
        self.assertEqual(self.exported()["status"], "INCOMPLETE")
        with self.assertRaisesRegex(ValueError, "No terminal validation"):
            verify(0, self.run_dir)

    def test_continuation_and_redirect_stop_before_review(self):
        for status in (200, 307):
            with self.subTest(status=status):
                self.run_dir = self.folder / str(status)
                calls = []
                def partial(request):
                    calls.append(request.method)
                    self.assertEqual(calls, ["POST"])
                    return httpx.Response(status, headers={"Location": "/unapproved"}, json={"candidates": [{
                        "finishReason": "CONTINUATION", "continuationToken": "YWJj",
                        "content": {"parts": [{"text": '{"python_code":"pass"}'}]}}]})
                self.response = partial
                self.review = lambda *_: self.fail("partial response reached review")
                with self.assertRaises((ValueError, RuntimeError)):
                    self.collect(0)
                self.assertEqual(calls, ["POST"])
                self.assertFalse((self.run_dir / "executions").exists())

    def test_absent_input_or_docker(self):
        with patch("src.measure_steps.StepDockerValidator", side_effect=RuntimeError("no Docker")):
            with self.assertRaisesRegex(RuntimeError, "no Docker"):
                self.collect(0)
        self.run_dir = self.folder / "missing"
        with patch("src.data_io.load_input", side_effect=FileNotFoundError("missing input")):
            with self.assertRaises(FileNotFoundError):
                self.collect(0)
        self.assertFalse(self.posts)

    def test_request_cap_counts_transport_attempts(self):
        self.transport_errors = 5
        with self.assertRaisesRegex(ValueError, "2-request limit"):
            self.collect(0, limit=2)
        self.assertEqual(sum(self.posts.values()), 2)

    def test_dispatch_pacing_covers_generation_and_both_kinds_of_repair(self):
        normal_response = self.response
        self.transport_errors = 1
        dispatches = []

        def respond(request):
            dispatches.append(self.clock)
            response = normal_response(request)
            # Short responses and the existing 2s backoff consume part of the interval.
            self.advance_clock(7 if len(dispatches) == 2 else 0.5)
            prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
            if "Step ID: call_report\n" in prompt:
                candidate_number = self.posts["call_report"]
                if candidate_number in (1, 2):
                    payload = response.json()
                    code = "if" if candidate_number == 1 else "raise ValueError('offline runtime failure')"
                    payload["candidates"][0]["content"]["parts"][0]["text"] = json.dumps({"python_code": code})
                    return httpx.Response(200, json=payload)
            return response

        self.response = respond
        result = self.collect(2)
        self.assertEqual((result["status"], result["min_interval_seconds"]), ("PASS", 5.0))
        self.assertEqual(dispatches[:4], [0, 5, 12, 17])
        gaps = [b - a for a, b in zip(dispatches[2:], dispatches[3:])]
        self.assertEqual(gaps, [5] * (len(dispatches) - 3))
        self.assertEqual(len(dispatches), 34)  # 31 steps, one transport retry and two fixes
        fixed, = [s for s in self.exported()["steps"] if s["fix_attempts"]]
        self.assertEqual((fixed["id"], fixed["fix_attempts"], fixed["first_try_success"]), ("call_report", 2, False))
        verify(2, self.run_dir)

    def test_subminimum_measurement_interval_rejected_before_creating_run(self):
        with self.assertRaisesRegex(ValueError, "five seconds"):
            self.collect(2, min_interval_seconds=4.99)
        self.assertFalse(self.run_dir.exists())

    def test_custom_interval_paces_retry_and_ignores_request_beyond_budget(self):
        dispatches = []

        def unavailable(request):
            dispatches.append(self.clock)
            return httpx.Response(429, json={"error": {"message": "offline throttle"}})

        self.response = unavailable
        with self.assertRaisesRegex(ValueError, "2-request limit"):
            self.collect(0, limit=2, min_interval_seconds=6.5)
        self.assertEqual(dispatches, [0, 6.5])
        self.assertEqual(self.clock, 10.5)  # Final retry backoff elapsed, with no pacing for the rejected request.
        self.assertEqual(json.loads((self.run_dir / "measurement.json").read_bytes())["min_interval_seconds"], 6.5)

    def test_both_programs_reject_more_than_50_before_setup(self):
        for program in (0, 2):
            with self.subTest(program=program), self.assertRaisesRegex(ValueError, "1 through 50"):
                self.collect(program, limit=51)
            self.assertFalse(self.run_dir.exists())
        self.assertFalse(self.posts)

    def test_each_program_stops_at_50_posts_including_retries(self):
        normal_response = self.response
        for program in (0, 2):
            with self.subTest(program=program):
                self.run_dir = self.folder / str(program)
                posts = []

                def transient_then_success(request):
                    posts.append(request.method)
                    if len(posts) % 3:
                        return httpx.Response(503, json={"error": {"message": "transient"}})
                    return normal_response(request)

                self.response = transient_then_success
                with self.assertRaisesRegex(ValueError, "50-request limit"):
                    self.collect(program)
                calls = json.loads((self.run_dir / "requests.json").read_text())["api_requests"]
                self.assertEqual(posts, ["POST"] * 50)
                self.assertEqual(Counter(c["status"] for c in calls), {"completed": 16, "failed": 34})
                self.assertFalse((self.run_dir / "executions").exists())

    def test_cap_before_first_repair_post_and_between_retries(self):
        normal_response = self.response
        for dispatched_repair in (False, True):
            with self.subTest(dispatched_repair=dispatched_repair):
                self.run_dir = self.folder / f"cap-{dispatched_repair}"
                self.posts.clear()
                self.failures = 1
                observed = []
                initial_failures = 19 - int(dispatched_repair)

                def respond(request):
                    observed.append(request.method)
                    prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
                    index = len(observed)
                    if "Previous code:" in prompt or (index < 2 * initial_failures and index % 2):
                        return httpx.Response(503, json={"error": {"message": "offline failure"}})
                    return normal_response(request)

                self.response = respond
                with self.assertRaisesRegex(ValueError, "50-request limit"):
                    self.collect(2)
                ledger = json.loads((self.run_dir / "requests.json").read_bytes())["api_requests"]
                self.assertEqual(observed, ["POST"] * 50)
                self.assertEqual(Counter(r["status"] for r in ledger), {"completed": 31, "failed": 19})
                history = CandidateHistory(self.run_dir / "code")
                rows = history.store.read_run(history.run_id)
                rejected, = [r for r in rows if r["type"] == "request_rejected"]
                repairs = [r for r in rows if r["type"] == "repair_request"]
                self.assertEqual(rejected["step_id"], "call_report")
                self.assertEqual(rejected["request_number"], 1 + int(dispatched_repair))
                self.assertEqual(len(repairs), int(dispatched_repair))
                self.assertEqual(sum(r["type"] == "request_error" for r in rows), 19)
                self.assertEqual(sum(r["type"] == "candidate" for r in rows), 31)
                if dispatched_repair:
                    self.assertEqual(rejected["repair_request_id"], repairs[0]["record_id"])
                    self.assertEqual(ledger[-1]["repair_request_id"], repairs[0]["record_id"])
                else:
                    self.assertEqual(rejected["execution_id"], rows[-2]["execution_id"])
                    self.assertIn("Previous code:", rejected["feedback"])
                self.assertEqual(sum(s["fix_attempts"] for s in self.exported()["steps"]), int(dispatched_repair))

    @unittest.skipUnless(os.getenv("ISSUE43_TEST_DOCKER") == "1", "requires local WSL/Linux Docker image")
    def test_real_interrupted_worker_stops_before_repair(self):
        self.worker_interrupt = True
        with self.assertRaises((RuntimeError, subprocess.CalledProcessError)):
            self.collect(0, real=True)
        self.assertEqual(sum(self.posts.values()), 33)
        run = self.exported()
        self.assertEqual((run["status"], run["outputs"]), ("ERROR", {}))
        self.assertTrue(all(s["first_try_success"] is None for s in run["steps"]))

    @unittest.skipUnless(os.getenv("ISSUE43_TEST_DOCKER") == "1", "requires local WSL/Linux Docker image")
    def test_real_isolation_and_repaired_fixtures(self):
        for program in (0, 2):
            with self.subTest(program=program):
                self.run_dir = self.folder / f"docker_{program}"
                self.posts.clear()
                self.failures = 1
                self.assertEqual(self.collect(program, real=True)["status"], "PASS")
                self.assertEqual(self.exported()["first_try_passed"], {0: 32, 2: 30}[program])

    @unittest.skipUnless(os.getenv("ISSUE43_TEST_DOCKER") == "1", "requires local WSL/Linux Docker image")
    def test_real_docker_replays_program2_after_shared_macro_replacement(self):
        self.inject_shared_macro_failure(real=True)
        self.assertEqual(self.collect(2, real=True, select_repair_target=lambda *_: "kmeans_macro")["status"], "PASS")
        rows = {s["id"]: s for s in self.exported()["steps"]}
        self.assertEqual(rows["kmeans_macro"]["fix_attempts"], 1)
        self.assertTrue(all(rows[c]["status"] == "ok" and not rows[c]["fix_attempts"] for c in KMEANS_CALLERS))
        verify(2, self.run_dir)


class RepairVerificationTests(unittest.TestCase):
    def test_rejected_retry_parent_must_trace_to_the_executed_candidate(self):
        step = "data_work_summary_score21"
        starts = {
            "failed": {"sequence": 137, "candidates": {step: "active"}},
            "replay": {"sequence": 179, "candidates": {step: "replacement"}},
        }
        finishes = {"failed": {"sequence": 169}, "replay": {"sequence": 211}}
        active = {"type": "candidate", "record_id": "active", "origin": "generated",
                  "step_id": step, "sequence": 11}
        first = {"type": "repair_request", "record_id": "first", "sequence": 170,
                 "step_ids": [step], "execution_id": "failed", "previous_candidate_id": "active"}
        rejected = {"type": "candidate", "record_id": "rejected", "origin": "repair",
                    "step_id": step, "sequence": 173, "repair_request_id": "first",
                    "previous_candidate_id": "active"}
        error = {"type": "generation_error", "sequence": 174, "step_id": step,
                 "candidate_id": "rejected", "repair_request_id": "first"}
        retry = {**first, "record_id": "retry", "sequence": 175, "previous_candidate_id": "rejected"}
        replacement = {**rejected, "record_id": "replacement", "sequence": 177,
                       "repair_request_id": "retry", "previous_candidate_id": "rejected"}
        feedback = {"type": "feedback_review", "sequence": 171, "approved": True, "repair_request_id": "first"}
        retry_feedback = {**feedback, "sequence": 176, "repair_request_id": "retry"}
        review = {"type": "review", "sequence": 178, "candidate_id": "replacement", "approved": True}
        records = [active, first, feedback, rejected, error, retry, retry_feedback, replacement, review]
        _verify_execution_repairs(records, starts, finishes)
        for remove, message in ((error, "does not trace"), (retry_feedback, "feedback approval"),
                                (review, "execution approval")):
            with self.subTest(missing=remove["type"]), self.assertRaisesRegex(ValueError, message):
                _verify_execution_repairs([r for r in records if r is not remove], starts, finishes)
        for row, update, message in (
                (error, {"repair_request_id": "retry"}, "does not trace"),
                (error, {"sequence": 176}, "does not trace"),
                (retry, {"execution_id": "replay"}, "Invalid execution repair lineage"),
                (retry, {"execution_id": None}, "Missing originating execution"),
                (replacement, {"previous_candidate_id": "active"}, "Invalid execution repair lineage"),
        ):
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, message):
                altered = [{**r, **update} if r is row else r for r in records]
                _verify_execution_repairs(altered, starts, finishes)
        with self.assertRaisesRegex(ValueError, "does not trace"):
            unrelated = {**active, "record_id": "unrelated", "sequence": 12}
            wrong_root = {**starts, "failed": {**starts["failed"], "candidates": {step: "unrelated"}}}
            _verify_execution_repairs([unrelated, *records], wrong_root, finishes)
        with self.assertRaisesRegex(ValueError, "does not trace"):
            rejected_review = {**review, "candidate_id": "rejected", "sequence": 174}
            _verify_execution_repairs([*records, rejected_review], starts, finishes)
