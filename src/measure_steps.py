"""Collect one reviewed, Docker-isolated Program 0 or 2 observation."""
import argparse
import ast
import hashlib
import math
import os
import re
import symtable
from functools import partial
from pathlib import Path
from time import monotonic, perf_counter, sleep

import httpx
from google import genai
from google.genai import types

from src import data_io, translator
from src.measure_program1 import MeasuredTranslator
from src.orchestrate import build_step_plan
from src.pipeline_retry import RequestNotDispatched
from src.run_program import PROGRAM_OUTPUTS, ROOT, program2_inputs
from src.sas_reader.parse import parse_text, scan_statements
from src.step_docker import StepDockerValidator
from src.step_repair import run_steps_with_repair
from src.step_runner import generate_step_code
from src.translation_history import CandidateHistory, write_json_atomic


MAX_REQUESTS = 50
DEFAULT_MIN_INTERVAL_SECONDS = 5.0


def _numpy_select_problem(code):
    """Reject a literal text/float choice conflict under the measured Docker NumPy."""
    if "np.select" not in code:
        return None
    previous = None
    for statement in ast.parse(code).body:
        # Only inspect unconditional assignments in the runner's ordinary namespace.
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            break
        value = statement.value
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "astype":
            value = value.func.value
        if (isinstance(value, ast.Call) and ast.unparse(value.func) == "np.select"
                and len(value.args) == 2 and len(value.keywords) == 1
                and value.keywords[0].arg == "default" and ast.unparse(value.keywords[0].value) == "np.nan"
                and isinstance(value.args[0], (ast.List, ast.Tuple, ast.Name))
                and not any(isinstance(n, (ast.Call, ast.NamedExpr)) for n in ast.walk(value.args[0]))):
            choices = value.args[1]
            if (isinstance(choices, ast.Name) and previous is not None
                    and isinstance(previous.targets[0], ast.Name) and previous.targets[0].id == choices.id):
                choices = previous.value
            if (isinstance(choices, (ast.List, ast.Tuple)) and choices.elts
                    and all(isinstance(n, ast.Constant) and isinstance(n.value, str) for n in choices.elts)):
                return (f"Line {value.lineno}: np.select cannot combine literal character choices with "
                        "default=np.nan in this NumPy runtime. It raises before a result can be cast. "
                        "For a SAS character missing value use default=None and preserve the label literals. "
                        "For .loc assignments, create an index-aligned object Series before writing text.")
        # Do not reason past rebinding, namespace changes, or opaque calls.
        if any(isinstance(n, ast.Name) and n.id == "np" or isinstance(n, ast.NamedExpr) or
               isinstance(n, ast.Call) and not (isinstance(n.func, ast.Attribute)
                                                and n.func.attr in {"copy", "astype"})
               for n in ast.walk(statement)):
            break
        previous = statement
    return None


def _projection_diagnostics(code):
    """Check direct calls with locally evident types. Leave other uses for review."""
    helper = "project_output_columns"
    if helper not in code:
        return None, None
    tree = ast.parse(code)
    tables = [symtable.symtable(code, "candidate.py", "exec")]
    rebound = set()
    while tables:
        table = tables.pop()
        tables.extend(table.get_children())
        rebound.update(s.get_name() for s in table.get_symbols()
                       if s.is_assigned() or s.is_imported() or s.is_parameter())
    if "sas_procs" not in rebound and not any(
            isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and node.attr == helper
            or isinstance(node, ast.Name) and node.id in {"setattr", "exec", "eval", "globals"}
            for node in ast.walk(tree)):
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == helper and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "sas_procs"):
                return (f"Line {node.lineno}: sas_procs has no {helper}. Call the bare {helper}(frame, names).", None)
    if helper in rebound:
        return None, None

    def pandas_constructor(node, name):
        return ("pd" not in rebound and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == name
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "pd")

    def preceding_value(node, previous):
        if (isinstance(node, ast.Name) and isinstance(previous, ast.Assign)
                and len(previous.targets) == 1 and isinstance(previous.targets[0], ast.Name)
                and previous.targets[0].id == node.id):
            return previous.value
        return node

    advisory = None
    bodies = [tree.body, *(n.body for n in tree.body if isinstance(n, ast.FunctionDef))]
    for body in bodies:
        previous = None
        for i, statement in enumerate(body):
            value = getattr(statement, "value", None)
            call = value.slice if isinstance(value, ast.Subscript) else value
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == helper):
                args = call.args
                if not args and tuple(k.arg for k in call.keywords) == ("frame", "names"):
                    args = [k.value for k in call.keywords]
                elif call.keywords:
                    args = []
                if len(args) == 2 and not any(isinstance(arg, ast.Starred) for arg in args):
                    frame, names = (preceding_value(arg, previous) for arg in args)
                    problem = None
                    if isinstance(frame, (ast.List, ast.ListComp, ast.Tuple, ast.Dict, ast.Set, ast.Constant)):
                        problem = "The first argument is a Python container or scalar. Pass the DataFrame first."
                    elif pandas_constructor(frame, "Index") or (
                            isinstance(frame, ast.Attribute) and frame.attr == "columns"
                            and pandas_constructor(preceding_value(frame.value, previous), "DataFrame")):
                        problem = "The first argument is a pandas column index. Pass the DataFrame itself."
                    if problem:
                        return f"Line {call.lineno}: {problem} {translator.PROJECT_OUTPUT_COLUMNS_CONTRACT}", None
                    if isinstance(frame, ast.Attribute) and frame.attr == "columns":
                        advisory = f"Line {call.lineno}: verify that the first projection argument is a DataFrame."
                    elif pandas_constructor(names, "DataFrame"):
                        advisory = f"Line {call.lineno}: pass an explicit sequence of requested column names."
                if isinstance(value, ast.Subscript):
                    advisory = f"Line {call.lineno}: projection returns a DataFrame. Verify the intended indexing."
                if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                        and isinstance(statement.targets[0], ast.Name) and i + 1 < len(body)):
                    next_value = getattr(body[i + 1], "value", None)
                    if (isinstance(next_value, ast.Subscript) and isinstance(next_value.slice, ast.Name)
                            and statement.targets[0].id == next_value.slice.id):
                        advisory = (f"Line {next_value.lineno}: projection returns a DataFrame. "
                                    "Verify the intended indexing or return the projected DataFrame directly.")
            previous = statement
    return None, advisory


def _cluster_drop_advisory(code):
    """Flag a drop immediately before a cluster sort. The live schema decides whether it fails."""
    if "sas_procs.fastclus" not in code or ".drop(" not in code or ".sort_values(" not in code:
        return None
    tree = ast.parse(code)
    for block in ast.walk(tree):
        body = getattr(block, "body", None)
        if not isinstance(body, list):
            continue
        for before, after in zip(body, body[1:]):
            sort = getattr(after, "value", None)
            if not (isinstance(sort, ast.Call) and isinstance(sort.func, ast.Attribute)
                    and sort.func.attr == "sort_values" and isinstance(sort.func.value, ast.Name)):
                continue
            key = sort.args[0] if sort.args else next((kw.value for kw in sort.keywords if kw.arg == "by"), None)
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.upper() == "CLUSTER"):
                continue
            table = sort.func.value.id
            statements = before.body if isinstance(before, ast.If) else [before]
            for stmt in statements:
                if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == table):
                    continue
                drop = stmt.value
                if (isinstance(drop, ast.Call) and isinstance(drop.func, ast.Attribute)
                        and drop.func.attr == "drop" and isinstance(drop.func.value, ast.Name)
                        and drop.func.value.id == table):
                    columns = next((kw.value for kw in drop.keywords if kw.arg == "columns"), None)
                    if columns is None:
                        continue
                    names = columns.elts if isinstance(columns, (ast.List, ast.Tuple)) else [columns]
                    if all(isinstance(n, ast.Constant) and str(n.value).upper() != "CLUSTER" for n in names):
                        continue
                    return (f"Line {sort.lineno}: verify the preceding column drop leaves the cluster sort key. "
                            "On SasFrame a case-only assignment updates the original label.")
    return None


def _literal_projection_labels(node):
    if isinstance(node, (ast.List, ast.Tuple)) and all(
            isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts):
        return [item.value for item in node.elts]
    return None


def _call_name(node):
    return ast.unparse(node.func) if isinstance(node, ast.Call) else ""


def _fastclus_center_problem(body):
    """Follow straight-line transformations of the helper's plain center DataFrame."""
    results, centers, direct_views = {}, {}, set()

    def center_columns(expr):
        if isinstance(expr, ast.Name):
            return centers.get(expr.id)
        if (isinstance(expr, ast.Attribute) and expr.attr == "cluster_centers"
                and isinstance(expr.value, ast.Name)):
            return results.get(expr.value.id)
        return None

    for stmt in body:
        inplace = (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                   and isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == "rename"
                   and isinstance(stmt.value.func.value, ast.Name))
        if inplace:
            value = stmt.value
            target = value.func.value
            if target.id in direct_views:
                # Direct ODS table reads can alias each other. Do not infer across their mutation.
                results.clear()
                centers.clear()
                direct_views.clear()
                continue
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        else:
            results.clear()
            centers.clear()
            direct_views.clear()
            continue
        accessed = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
        read = value.args[0] if _call_name(value) == "pd.to_numeric" and value.args else value
        if isinstance(read, ast.Subscript) and isinstance(read.slice, ast.Constant):
            labels = center_columns(read.value)
            key = read.slice.value
            if labels and isinstance(key, str) and key not in labels and key.upper() in {c.upper() for c in labels}:
                return (f"Line {read.lineno}: plain FASTCLUS centers require an exact label. "
                        f"{key!r} is absent from {labels!r}. Use the actual center label.")
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            name = target.value.id
            if name in centers:
                key = target.slice
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    if key.value not in centers[name]:
                        centers[name].append(key.value)
                    continue
                centers.pop(name)
        if not isinstance(target, ast.Name):
            for name in accessed:
                centers.pop(name, None)
            continue
        columns = None
        if _call_name(value) == "sas_procs.fastclus":
            var = value.args[1] if len(value.args) > 1 else next(
                (kw.value for kw in value.keywords if kw.arg == "var"), None)
            if isinstance(var, ast.Constant) and isinstance(var.value, str):
                results[target.id] = ["Cluster", var.value]
                centers.pop(target.id, None)
                direct_views.discard(target.id)
                continue
        call = value
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "copy":
            if not call.args and not call.keywords:
                call = call.func.value
        if (isinstance(call, ast.Attribute) and isinstance(call.value, ast.Name)
                and call.value.id in results and call.attr in {"out", "cluster_centers"}):
            if call.attr == "out":
                # The OUT frame is separate from the centers and inherits an unknown input schema.
                centers.pop(target.id, None)
                results.pop(target.id, None)
                direct_views.discard(target.id)
                continue
            columns = results[call.value.id].copy()
        elif call is not value and isinstance(call, ast.Name) and call.id in centers:
            columns = centers[call.id].copy()
        elif (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
              and (operand := center_columns(call.func.value)) is not None):
            columns = operand.copy()
            keywords = {kw.arg: kw.value for kw in call.keywords}
            spec = keywords.get("columns")
            if not call.args and call.func.attr == "rename" and isinstance(spec, ast.Dict):
                flag = keywords.get("inplace")
                literal_mode = ((inplace and isinstance(flag, ast.Constant) and flag.value is True) or
                                (not inplace and (flag is None or isinstance(flag, ast.Constant) and flag.value is False)))
                if (literal_mode and keywords.keys() <= {"columns", "inplace"} and
                        all(isinstance(k, ast.Constant) and isinstance(k.value, str) and
                            isinstance(v, ast.Constant) and isinstance(v.value, str) for k, v in zip(spec.keys, spec.values))):
                    names = {k.value: v.value for k, v in zip(spec.keys, spec.values)}
                    columns = [names.get(c, c) for c in columns]
                else:
                    columns = None
            elif (not call.args and spec is not None and keywords.keys() <= {"columns", "errors"}
                  and call.func.attr == "drop"):
                names = _literal_projection_labels(spec)
                columns = [c for c in columns if c not in names] if names is not None else None
            elif (call.func.attr == "sort_values" and len(call.args) <= 1
                  and keywords.keys() <= {"by", "ascending", "kind", "na_position", "ignore_index"}):
                key = call.args[0] if call.args else keywords.get("by")
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and columns.count(key.value) != 1:
                    matches = [label for label in columns if label.upper() == key.value.upper()]
                    if len(matches) == 1:
                        return (f"Line {call.lineno}: FASTCLUS cluster_centers is a plain pandas DataFrame. "
                                f"sort_values({key.value!r}) cannot find that exact label. "
                                f"Use sort_values({matches[0]!r}). Center labels are {columns!r}. "
                                "Use those exact spellings in later center operations or explicitly project the new names.")
                    return (f"Line {call.lineno}: FASTCLUS center sort requires exactly one {key.value!r} "
                            f"column, but the tracked center labels are {columns!r}. "
                            "Keep one exact cluster key through sorting and ranking.")
            else:
                columns = None
        elif (_call_name(call) == "project_output_columns" and len(call.args) == 2 and not call.keywords
              and isinstance(call.args[0], ast.Name) and call.args[0].id in centers):
            names = _literal_projection_labels(call.args[1])
            if names is not None:
                known = centers[call.args[0].id]
                for name in names:
                    if sum(c.upper() == name.upper() for c in known) != 1:
                        return (f"Line {call.lineno}: FASTCLUS center projection cannot resolve {name!r} "
                                f"uniquely from {known!r}. Keep only one case-equivalent cluster label "
                                "and project it to the exact row merge key. For the SAS rank/ABS/outer merge "
                                "use sas_procs.rank_fastclus_rows on the unmodified second FASTCLUS result.")
                columns = names
        if columns is None:
            # Unrecognized transformations can mutate or alias their operands.
            for name in accessed | {target.id}:
                centers.pop(name, None)
                results.pop(name, None)
                direct_views.discard(name)
        else:
            centers[target.id] = columns
            results.pop(target.id, None)
            if call is value and isinstance(call, ast.Attribute):
                direct_views.add(target.id)
            elif not inplace:
                direct_views.discard(target.id)
    return None


def _numpy_where_isna_problem(tree, nodes):
    """Check immediate NumPy outputs and a local list populated solely with them."""
    def numpy_where(node):
        return _call_name(node) == "np.where" and len(node.args) == 3 and not node.keywords

    def feedback(node):
        return (f"Line {node.lineno}: np.where returns an ndarray here. "
                "Use pd.isna(array) or retain the source Series with Series.where.")

    parents = {child: parent for parent in nodes for child in ast.iter_child_nodes(parent)}
    for node in nodes:
        if isinstance(node, ast.Attribute) and node.attr == "isna" and numpy_where(node.value):
            return feedback(node)
    for init in tree.body:
        if (not isinstance(init, ast.Assign) or len(init.targets) != 1
                or not isinstance(init.targets[0], ast.Name)
                or not isinstance(init.value, ast.List) or init.value.elts):
            continue
        target = init.targets[0]
        # A single unaliased list can be initialized once, appended to, and read by index.
        nodes_for_list = [n for n in nodes if isinstance(n, ast.Name) and n.id == target.id and n is not target]
        reads, appends = [], []
        for name in nodes_for_list:
            parent = parents[name]
            if isinstance(parent, ast.Subscript) and isinstance(parent.ctx, ast.Load) and parent.value is name:
                reads.append(parents[parent])
            elif isinstance(parent, ast.Attribute) and parent.attr == "append":
                appends.append(parents[parent])
            else:
                break
        else:
            if len(appends) != 1:
                continue
            append = appends[0]
            if not isinstance(append, ast.Call) or len(append.args) != 1 or append.keywords:
                continue
            stmt = parents[append]
            loop = parents.get(stmt)
            if not isinstance(stmt, ast.Expr) or not isinstance(loop, ast.For) or loop not in tree.body:
                continue
            index = loop.body.index(stmt) if stmt in loop.body else 0
            value = append.args[0]
            if index and isinstance(value, ast.Name):
                prev = loop.body[index - 1]
                if (isinstance(prev, ast.Assign) and len(prev.targets) == 1
                        and isinstance(prev.targets[0], ast.Name) and prev.targets[0].id == value.id):
                    value = prev.value
            if numpy_where(value):
                for read in reads:
                    if isinstance(read, ast.Attribute) and read.attr == "isna" and read.lineno > append.lineno:
                        return feedback(read)
    return None


def _ranked_row_merge_problem(body):
    """A projection of ranked OUT rows cannot establish a unique center lookup."""
    ranked = set()
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            value = stmt.value
            target = stmt.targets[0]
        elif isinstance(stmt, ast.Return):
            value, target = stmt.value, None
        else:
            ranked.clear()
            continue

        if isinstance(value, ast.Call):
            keywords = {kw.arg: kw.value for kw in value.keywords}
            right = keywords.get("right")
            if _call_name(value) == "pd.merge":
                if len(value.args) > 1:
                    right = value.args[1]
            elif isinstance(value.func, ast.Attribute) and value.func.attr == "merge":
                right = value.args[0] if value.args else right
            else:
                right = None
            key = keywords.get("on", keywords.get("right_on"))
            labels = [key.value] if isinstance(key, ast.Constant) else _literal_projection_labels(key)
            if (isinstance(right, ast.Name) and right.id in ranked and len(labels or []) == 1
                    and isinstance(labels[0], str) and labels[0].upper() == "CLUSTER"):
                return (f"Line {value.lineno}: rank_fastclus_rows already merges centers with OUT rows. "
                        "Projecting them preserves repeated CLUSTER IDs, so joining them as a center lookup "
                        "fails a uniqueness check or multiplies observations. Use the ranked rows directly. "
                        "A separate center lookup starts from FastclusResult.cluster_centers.")

        if not isinstance(target, ast.Name):
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                ranked.discard(target.value.id)
            continue
        source = value
        if (_call_name(value) == "project_output_columns" and len(value.args) == 2 and not value.keywords):
            source = value.args[0]
        elif (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
              and value.func.attr == "copy" and not value.args and not value.keywords):
            source = value.func.value
        elif isinstance(value, ast.Subscript) and _literal_projection_labels(value.slice) is not None:
            source = value.value
        if (_call_name(value) == "sas_procs.rank_fastclus_rows"
                or isinstance(source, ast.Name) and source.id in ranked):
            ranked.add(target.id)
        else:
            # An opaque call can change a known table. Keep facts only for unrelated tables.
            for node in ast.walk(value):
                if isinstance(node, ast.Name):
                    ranked.discard(node.id)
            ranked.discard(target.id)
    return None


def _source_contract_problem(code, step):
    """Reject only local contradictions with runner and resolved SAS contracts."""
    if not any(marker in code for marker in ("sas_procs.fastclus", "sas_procs.rank_fastclus_rows", "np.where",
                                             "macro_vars.get", "datasets.get")):
        return None
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))
    tables = [symtable.symtable(code, "candidate.py", "exec")]
    rebound = set()
    while tables:
        table = tables.pop()
        tables.extend(table.get_children())
        rebound.update(s.get_name() for s in table.get_symbols()
                       if s.is_assigned() or s.is_imported() or s.is_parameter())
    bodies = [tree.body, *(n.body for n in tree.body if isinstance(n, ast.FunctionDef))]
    if ("sas_procs" not in rebound and "project_output_columns" not in rebound
            and not any(isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) for n in nodes)
            and not any(isinstance(n, ast.Name) and n.id in {"setattr", "exec", "eval", "globals"} for n in nodes)):
        for body in bodies:
            if "sas_procs.fastclus" in code and (problem := _fastclus_center_problem(body)):
                return problem
            if ("sas_procs.rank_fastclus_rows" in code and "pd" not in rebound
                    and (problem := _ranked_row_merge_problem(body))):
                return problem
    if ("np.where" in code and "np" not in rebound
            and not any(isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                        or isinstance(n, ast.Name) and n.id in {"setattr", "exec", "eval", "globals"} for n in nodes)):
        if problem := _numpy_where_isna_problem(tree, nodes):
            return problem
    calls = step.get("literal_macro_calls", ())
    if calls and step.get("kind") == "macro":
        for node in nodes:
            if not isinstance(node, ast.Call) or len(node.args) != 2 or node.keywords:
                continue
            key, default = node.args
            if (_call_name(node) == "macro_vars.get" and isinstance(key, ast.Constant)
                    and isinstance(key.value, str)):
                if (isinstance(default, ast.Constant) and default.value == key.value and
                        any(key.value.lower() in {k.lower() for k in call["literals"]} for call in calls)):
                    return (f"Line {node.lineno}: SAS supplies {key.value!r} explicitly. "
                            "Pass the caller's actual argument instead of using its formal name as a fallback.")
                if (ast.unparse(default) == "list(datasets.keys())[0]" and
                        any(key.value.lower() in {k.lower() for k in call["dataset"]} for call in calls)):
                    return (f"Line {node.lineno}: SAS supplies dataset argument {key.value!r} explicitly. "
                            "Use the resolved caller input instead of selecting the first available dataset.")
    if step.get("inputs") and "datasets" not in rebound and tree.body and isinstance(tree.body[0], ast.Assign):
        value = tree.body[0].value
        if isinstance(value, ast.BoolOp):
            first = value.values[0]
            if (_call_name(first) == "datasets.get" and first.args and isinstance(first.args[0], ast.Constant)
                    and isinstance(first.args[0].value, str)
                    and first.args[0].value.upper() in {n.upper() for n in step["inputs"]}):
                return (f"Line {first.lineno}: boolean operators test a required input DataFrame's truth value. "
                        "Read the declared dataset directly or test explicitly for None.")
    return None


def _candidate_problem(code, step=None):
    problem, _ = _projection_diagnostics(code)
    return problem or _numpy_select_problem(code) or _source_contract_problem(code, step or {})


def _check_request_limit(limit):
    if type(limit) is not int or not 1 <= limit <= MAX_REQUESTS:
        raise ValueError(f"Choose a request limit from 1 through {MAX_REQUESTS}")


def _check_min_interval(seconds):
    if not math.isfinite(seconds) or seconds < DEFAULT_MIN_INTERVAL_SECONDS:
        raise ValueError("Choose a finite request interval of at least five seconds")


def _show_review(label, content):
    print(label)
    # Escape terminal controls, including bidirectional text and literal CR.
    for line in content.split("\n"):
        print("".join(ch if ch.isprintable() else ascii(ch)[1:-1] for ch in line))


def _approve(label, content):
    _show_review(label, content)
    if label.startswith("Run "):
        _, advisory = _projection_diagnostics(content)
        for warning in (advisory, _cluster_drop_advisory(content)):
            if warning:
                print(warning)
    return input("Type YES to approve: ") == "YES"


def _select_repair_target(caller, evidence, choices, *, recommendation=None):
    _show_review(f"Review repair target for {caller}", evidence)
    for target, remaining in choices.items():
        print(f"  {target} ({remaining} replacement candidates remaining)")
    if recommendation is not None:
        target, reason = recommendation
        _show_review(f"Suggested target: {target}", reason)
        prompt = "Type ACCEPT for the suggestion, a listed step ID to override, or press Enter to stop: "
    else:
        print("Review the error and source before choosing a target.")
        prompt = "Type a step ID to select it, or press Enter to stop: "
    while True:
        target = input(prompt).strip()
        if not target:
            return None
        if target == "ACCEPT" and recommendation is not None:
            return recommendation[0]
        if target in choices:
            if not choices[target]:
                print(f"{target} has exhausted its repair budget.")
            return target
        print("Choose one of the listed step IDs.")


def _select_validation_target(output, evidence, choices):
    target = _select_repair_target(output, evidence, choices)
    if target is None:
        return None
    reason = input("State the violated SAS rule for the feedback review (omit provider IDs and reference values): ").strip()
    return (target, reason) if reason else None


class FeedbackDeclined(RequestNotDispatched):
    pass


class MeasuredSteps(MeasuredTranslator):
    def __init__(self, folder, limit, approve, min_interval_seconds=DEFAULT_MIN_INTERVAL_SECONDS):
        _check_request_limit(limit)
        _check_min_interval(min_interval_seconds)
        if (genai.__version__ != "3.6.1" or os.getenv("GOOGLE_GENAI_HTTP_CLIENT") != "httpx"
                or os.getenv("PYTHON_DOTENV_DISABLED") != "1"
                or any(os.getenv(name, "").lower() in {"1", "true"} for name in
                       ("GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"))):
            raise ValueError("Use google-genai 3.6.1, httpx, disabled dotenv and the Gemini Developer API")
        if not os.environ.get("GEMINI_API_KEY"):
            raise ValueError("Set GEMINI_API_KEY privately in the measurement process")
        self.min_interval_seconds = min_interval_seconds
        self._last_dispatch = None
        super().__init__(http_options=types.HttpOptions(
            base_url="https://generativelanguage.googleapis.com",
            retry_options=types.HttpRetryOptions(attempts=1),
            client_args={"follow_redirects": False, "trust_env": False,
                         "event_hooks": {"request": [self._pace_request]}},
        ))
        self.folder = folder
        self.request_limit = limit
        self.approve = approve
        self.request_id = None
        self.checkpoint_path = folder.parent / "requests.json"

    def _pace_request(self, _request):
        # HTTPX calls this after the ledger reservation and just before transport.
        if self._last_dispatch is not None:
            remaining = self.min_interval_seconds - (monotonic() - self._last_dispatch)
            if remaining > 0:
                sleep(remaining)
        self._last_dispatch = monotonic()

    def _target(self, step, feedback):
        self.step_ids = [step["id"]]
        self.attempt = 1
        if feedback is None:
            self.request_id = None
            return
        history = CandidateHistory(self.folder)
        repairs = [r for r in history.store.read_run(history.run_id)
                   if r["type"] == "repair_request" and r["step_ids"] == self.step_ids]
        current = repairs[-1]
        if current["feedback"] != feedback:
            raise ValueError("Repair feedback differs from its saved request")
        if self.request_id != current["record_id"]:
            accepted = self.approve(f"Send this feedback to Gemini for {step['id']}?", feedback) is True
            history.record({"type": "feedback_review", "repair_request_id": current["record_id"],
                            "approved": accepted})
            if not accepted:
                raise FeedbackDeclined("Declined sending repair feedback")
        self.request_id = current["record_id"]
        self.attempt += len(repairs)

    def translate_macro_definition(self, step, macro_name, feedback=None):
        self._target(step, feedback)
        return super().translate_macro_definition(step, macro_name, feedback)

    def translate_step(self, step, macro_vars, macros, feedback=None):
        self._target(step, feedback)
        return super().translate_step(step, macro_vars, macros, feedback)

    def _checkpoint(self):
        self.requests[-1]["repair_request_id"] = self.request_id
        try:
            write_json_atomic(self.checkpoint_path, {"request_limit": self.request_limit,
                                                    "api_requests": self.requests})
        except OSError as error:
            raise RuntimeError("Could not checkpoint request evidence") from error

    def _generate_content(self, **request):
        try:
            return super()._generate_content(**request)
        except genai.errors.APIError as error:
            # Preserve retry classification without persisting the SDK response or headers.
            failure = RuntimeError(f"Gemini returned HTTP status {error.code}")
            failure.code = error.code
            raise failure from None
        except (httpx.TimeoutException, httpx.ConnectError):
            raise ConnectionError("Gemini transport failed") from None
        except httpx.HTTPError:
            raise RuntimeError("Gemini HTTP request failed") from None


def _add_upstream_context(plan, datasets, variables):
    """Describe only supplied inputs still available at each Program 2 step."""
    schemas = {name.upper(): frame.dtypes.astype(str).to_dict() for name, frame in datasets.items()}
    available = dict(variables)
    macro_globals = {}
    for step in plan:
        declared = step.get("macro_vars", {})
        references = {name.casefold() for name in re.findall(r"&([A-Za-z_]\w*)", step["sas_code"])}
        if step["kind"] == "macro":
            formals = {key.casefold() for key, value in declared.items() if value == "macro parameter"}
            macro_globals[step["id"]] = references - formals
            references -= formals
        else:
            for dependency in step.get("depends_on", []):
                references.update(macro_globals.get(dependency, ()))
            # A local assignment supersedes the upstream value. Runtime reads do not.
            for key, value in declared.items():
                if not str(value).lower().startswith("runtime (") or "set in this step" in str(value).lower():
                    available = {k: v for k, v in available.items() if k.casefold() != key.casefold()}
        values = {k: v for k, v in available.items() if k.casefold() in references}
        if values:
            step["upstream_macro_vars"] = values
        inputs = {name: schemas[name.upper()] for name in step.get("inputs", []) if name.upper() in schemas}
        if inputs:
            step["input_schema"] = inputs
        for name in step.get("outputs", []):
            schemas.pop(name.upper(), None)


def _add_sort_key_contracts(plan):
    """Require each simple PROC SORT's BY columns at its direct dataset producer."""
    writers = {}
    name = r"[a-z_]\w*(?:\.[a-z_]\w*)?"
    sort = re.compile(rf"\s*proc\s+sort\s+data\s*=\s*({name})(?:\s+out\s*=\s*{name})?"
                      r"\s*;\s*by\s+([a-z_]\w*(?:\s+[a-z_]\w*)*)\s*;\s*run\s*;\s*",
                      re.IGNORECASE | re.ASCII)
    for step in plan:
        if step.get("sas_type") == "proc sort" and step["action"] == "translate" and len(step["inputs"]) == 1:
            sas = re.sub(r"/\*.*?\*/", " ", step["sas_code"], flags=re.DOTALL)
            match = sort.fullmatch(sas)
            dataset = step["inputs"][0].upper()
            producer = writers.get(dataset)
            if match and producer and producer["action"] == "translate" and producer["id"] in step["depends_on"]:
                named_input, by = match.groups()
                keys = by.upper().split()
                expected_input = dataset if "." in named_input else dataset.rsplit(".", 1)[-1]
                if named_input.upper() == expected_input and not {"DESCENDING", "NOTSORTED"}.intersection(keys):
                    consumers = producer.setdefault("sort_key_contracts", {}).setdefault(dataset, {})
                    consumers[step["id"]] = keys
        for dataset in step.get("outputs", []):
            writers[dataset.upper()] = step


def _add_merge_key_contracts(plan):
    """Require one published column per logical BY key for a plain two-input MERGE."""
    name = r"[a-z_]\w*(?:\.[a-z_]\w*)?"

    def qualify(table):
        return table.upper() if "." in table else f"WORK.{table.upper()}"

    for step in plan:
        if (step.get("sas_type") != "data" or step["action"] != "translate"
                or len(step["inputs"]) != 2 or len(step["outputs"]) != 1):
            continue
        statements, _ = scan_statements(step["sas_code"])
        if len(statements) != 4 or statements[-1].text.lower() != "run":
            continue
        header = re.fullmatch(rf"data\s+({name}|&[a-z_]\w*)", statements[0].text, re.I | re.ASCII)
        sources = re.fullmatch(rf"merge\s+({name})\s+({name})", statements[1].text, re.I | re.ASCII)
        by = re.fullmatch(r"by\s+([a-z_]\w*(?:\s+[a-z_]\w*)*)", statements[2].text, re.I | re.ASCII)
        output = header[1] if header else ""
        if output.startswith("&"):
            bindings = {k.upper(): v for k, v in step.get("macro_vars", {}).items()}
            output = bindings.get(output[1:].upper(), "")
        published = step["outputs"][0].upper()
        if (re.fullmatch(name, output, re.I | re.ASCII) and sources and by
                and (qualify(output) == published or ("." not in published and output.upper() == f"R.{published}"))
                and [qualify(n) for n in sources.groups()] == [n.upper() for n in step["inputs"]]):
            keys = by[1].upper().split()
            if not {"NOTSORTED", "DESCENDING"}.intersection(keys):
                step["merge_keys"] = keys


def _add_macro_keep_contracts(plan):
    """Carry a source-derived final KEEP list into its direct macro callers."""
    name = r"[a-z_][a-z_0-9]*"
    dataset = rf"{name}(?:\.{name})?"
    names = rf"{name}(?:\s+{name})*"
    flags = re.IGNORECASE | re.ASCII
    header_keep = re.compile(rf"data\s+&({name})\.?\s*\(\s*keep\s*=\s*({names})\s*\)", flags)
    final_data = re.compile(rf"data\s+&({name})\.?", flags)
    final_set = re.compile(rf"set\s+{dataset}\s*\(\s*keep\s*=\s*(&?{name}(?:\s+&?{name})*)\s*\)", flags)
    contracts = {}
    for step in plan:
        if step["action"] != "translate" or len(step["outputs"]) != 1:
            continue
        if step["kind"] == "macro":
            blocks, _ = parse_text(step["sas_code"])
            if len(blocks) != 1 or blocks[0].kind != "macro_def" or not blocks[0].inner:
                continue
            macro = blocks[0]
            body = macro.inner[-1]
            if body.kind != "data":
                continue
            statements = [st.text for st in body.statements]
            match = header_keep.fullmatch(statements[0])
            if (match and len(macro.inner) == 1
                    and step["outputs"][0].casefold() == f"<{match[1].casefold()} macro parameter>"
                    and not any(re.match(r"(?:keep|drop|rename)\b|%", st, flags) for st in statements[1:])):
                contracts[step["id"]] = (macro, match[1].lower(), match[2].split(), False)
            elif len(statements) == 3 and statements[2].lower() == "run":
                out, keep = final_data.fullmatch(statements[0]), final_set.fullmatch(statements[1])
                if out and keep and step["outputs"][0].casefold() == f"<{out[1].casefold()} macro parameter>":
                    contracts[step["id"]] = (macro, out[1].lower(), keep[1].split(), True)
            continue
        if step.get("sas_type") != "macro_call":
            continue
        linked = [dep for dep in step["depends_on"] if dep in contracts]
        blocks, _ = parse_text(step["sas_code"])
        if len(linked) != 1 or len(blocks) != 1 or blocks[0].kind != "macro_call":
            continue
        macro, out_param, keep, observe = contracts[linked[0]]
        if (blocks[0].macro_name.lower() != macro.macro_name.lower()
                or step["outputs"][0].startswith("<")):
            continue
        # Preserve the existing one-DATA-step literal contract. Resolving a terminal
        # SET projection additionally needs literal SAS arguments and dataset names.
        dynamic = {}
        if observe:
            if len(step["inputs"]) != 1:
                continue
            actual = {}
            params = [p.lower() for p in macro.params]
            for position, arg in enumerate(blocks[0].args):
                key, eq, value = arg.partition("=")
                if not eq and position >= len(params):
                    break
                key, value = (key.strip().lower(), value.strip()) if eq else (params[position], key.strip())
                if key not in params or key in actual or not re.fullmatch(dataset, value, flags):
                    break
                actual[key] = value
            else:
                input_name, output_name = (value.upper() for value in (step["inputs"][0], step["outputs"][0]))
                if actual.get(out_param, "").upper() not in {output_name, output_name.removeprefix("WORK.")}:
                    continue
                source_params = [p for p, v in actual.items() if p != out_param and
                                 v.upper() in {input_name, input_name.removeprefix("WORK.")}]
                if len(source_params) != 1:
                    continue
                dynamic = {c[1:].lower(): actual.get(c[1:].lower(), "") for c in keep if c.startswith("&")}
                if any(not re.fullmatch(name, value, flags) for value in dynamic.values()):
                    continue
                columns = [dynamic[c[1:].lower()] if c.startswith("&") else c for c in keep]
                observation = {
                    "macro_name": macro.macro_name.lower(), "target": linked[0], "arguments": dynamic,
                    "preserve": _macro_read_only_columns(macro, source_params[0], columns, dynamic.values()),
                }
                if observation["preserve"] and _projects_unfiltered_merge(macro):
                    observation["outer_merge"] = True
                step["macro_keep_observation"] = observation
            if "macro_keep_observation" not in step:
                continue
        else:
            columns = keep
        if ({c.upper() for c in columns} & {"_ALL_", "_NUMERIC_", "_CHARACTER_"}
                or len({c.upper() for c in columns}) != len(columns)):
            step.pop("macro_keep_observation", None)
            continue
        step["macro_keep_columns"] = {step["outputs"][0]: columns}


def _add_literal_macro_calls(plan):
    """Expose resolved named calls and simple final DATA KEEP=&parameter contracts."""
    name = r"[a-z_]\w*"
    identifier = rf"{name}(?:\.{name})?"
    flags = re.I | re.ASCII
    macros = {}
    for step in plan:
        if step["action"] != "translate":
            continue
        if step["kind"] == "macro":
            blocks, _ = parse_text(step["sas_code"])
            if len(blocks) == 1 and blocks[0].kind == "macro_def":
                macros[step["id"]] = (step, blocks[0])
            continue
        if step.get("sas_type") != "macro_call" or len(step["inputs"]) != 1 or len(step["outputs"]) != 1:
            continue
        linked = [dep for dep in step["depends_on"] if dep in macros]
        if len(linked) != 1:
            continue
        definition, macro = macros[linked[0]]
        blocks, _ = parse_text(step["sas_code"])
        if (len(blocks) != 1 or blocks[0].kind != "macro_call"
                or blocks[0].macro_name.lower() != macro.macro_name.lower()):
            continue
        bindings = {}
        for arg in blocks[0].args:
            formal, eq, value = arg.partition("=")
            formal, value = formal.strip().lower(), value.strip()
            if not eq or formal in bindings or not re.fullmatch(rf"&?{identifier}", value, flags):
                break
            bindings[formal] = value
        if set(bindings) != {p.lower() for p in macro.params} or len(bindings) != len(blocks[0].args):
            continue
        if len(definition["inputs"]) != 1 or len(definition["outputs"]) != 1:
            continue
        source = re.fullmatch(rf"<({name}) macro parameter>", definition["inputs"][0], flags)
        output = re.fullmatch(rf"<({name}) macro parameter>", definition["outputs"][0], flags)
        if not source or not output:
            continue
        input_arg, output_arg = source[1].lower(), output[1].lower()
        if input_arg not in bindings or output_arg not in bindings:
            continue
        value = bindings[input_arg]
        if value.startswith("&"):
            globals_by_name = {key.upper(): value for key, value in step["macro_vars"].items()}
            value = globals_by_name.get(value[1:].upper(), "")
        input_name, = step["inputs"]
        output_name, = step["outputs"]
        if (not isinstance(value, str) or not re.fullmatch(identifier, value, flags)
                or value.upper() not in {input_name.upper(), f"R.{input_name.upper()}",
                                         f"WORK.{input_name.upper()}"}
                or bindings[output_arg].upper() not in {output_name.upper(), output_name.upper().removeprefix("WORK.")}
                or any(value.startswith("&") for key, value in bindings.items() if key != input_arg)):
            continue
        call = {"macro": macro.macro_name.lower(), "dataset": {input_arg: input_name},
                "literals": {key: value for key, value in bindings.items() if key != input_arg},
                "publish": output_name}
        step["literal_macro_calls"] = [call]
        definition.setdefault("literal_macro_calls", []).append(call)
        if macro.inner:
            final = [st.text for st in macro.inner[-1].statements]
            keep = (re.fullmatch(rf"data\s+&{output_arg}\s*\(\s*keep\s*=\s*&({name})\s*\)", final[0], flags)
                    if len(final) == 3 else None)
            if (keep and re.fullmatch(rf"set\s+{identifier}", final[1], flags)
                    and final[2].lower() == "run"):
                col = bindings.get(keep[1].lower(), "")
                if re.fullmatch(name, col, flags):
                    step["macro_keep_columns"] = {output_name: [col]}


def _add_set_column_contracts(plan):
    """Carry known macro output columns through an unmodified multiple-input SET."""
    name = r"[a-z_]\w*(?:\.[a-z_]\w*)?"
    flags = re.I | re.ASCII
    keep = {}
    for step in plan:
        inputs, outputs = step["inputs"], step["outputs"]
        if (step["action"] == "translate" and step.get("sas_type") == "data"
                and len(inputs) > 1 and len(outputs) == 1 and all(n.upper() in keep for n in inputs)):
            statements, _ = scan_statements(step["sas_code"])
            if len(statements) == 3:
                data = re.fullmatch(rf"data\s+({name})", statements[0].text, flags)
                source = re.fullmatch(rf"set\s+({name}(?:\s+{name})+)", statements[1].text, flags)

                def qualify(table):
                    return table.upper() if "." in table else f"WORK.{table.upper()}"

                if (data and source and statements[2].text.lower() == "run"
                        and qualify(data[1]) == outputs[0].upper()
                        and [qualify(n) for n in source[1].split()] == [n.upper() for n in inputs]):
                    columns = {}
                    for n in inputs:
                        for col in keep[n.upper()]:
                            columns.setdefault(col.upper(), col)
                    step["set_columns"] = {outputs[0]: list(columns.values())}
        for n in outputs:
            keep.pop(n.upper(), None)
        keep.update({n.upper(): cols for n, cols in step.get("macro_keep_columns", {}).items()})


def _projects_unfiltered_merge(macro):
    """A terminal SET projects a plain MERGE BY, optionally after one in-place sort."""
    blocks = macro.inner[:-1]
    inputs = macro.inner[-1].inputs
    if len(inputs) != 1 or not blocks:
        return False
    table = inputs[0].lower()
    block = blocks[-1]
    if block.kind == "proc" and block.proc_name == "sort":
        statements = [st.text for st in block.statements]
        if (len(blocks) < 2 or len(statements) != 3
                or not re.fullmatch(rf"proc\s+sort\s+data\s*=\s*{re.escape(table)}", statements[0], re.I)
                or not re.fullmatch(r"by\s+[\w ]+", statements[1], re.I)):
            return False
        block = blocks[-2]
    statements = [st.text for st in block.statements]
    return (block.kind == "data" and [s.lower() for s in block.outputs] == [table]
            and len(statements) == 4
            and re.fullmatch(rf"data\s+{re.escape(table)}(?:\s*\(\s*drop\s*=\s*[\w ]+\))?", statements[0], re.I) is not None
            and re.fullmatch(r"merge\s+\w+(?:\s+\w+)+", statements[1], re.I) is not None
            and re.fullmatch(r"by\s+[\w ]+", statements[2], re.I) is not None
            and statements[3].lower() == "run")


def _macro_read_only_columns(macro, source_param, columns, dynamic):
    """Find projected columns used only in KEEP or BY fields before the output step."""
    available = {f"&{source_param}".upper()}
    for block in macro.inner[:-1]:
        if (block.kind not in {"data", "proc"}
                or block.kind == "proc" and block.proc_name not in {"sort", "univariate", "means", "fastclus", "print"}
                or any(name.upper() not in available for name in block.inputs)):
            return []
        available.update(name.upper() for name in block.outputs)
    body = [st.text for block in macro.inner[:-1] for st in block.statements]
    if any(st.startswith("%") or re.search(rf"&(?!{re.escape(source_param)}\b)", st, re.I) for st in body):
        return []
    references = [st for st in body if not re.fullmatch(
        r"(?:data\s+\w+\s*\(keep\s*=\s*[\w ]+\)|by\s+[\w ]+)", st, re.I)]
    preserved = {c.upper() for c in dynamic}
    for statement in body:
        if re.fullmatch(r"by\s+[\w ]+", statement, re.I):
            preserved.update(c.upper() for c in statement.split()[1:])
    return [c for c in columns if c.upper() in preserved
            and not any(re.search(rf"\b{re.escape(c)}\b", st, re.I) for st in references)]


def _add_character_filter_contracts(plan):
    """Recognize a DATA step whose sole operation is a literal character subsetting IF."""
    name = r"[a-z_][a-z_0-9]*"
    dataset = rf"{name}(?:\.{name})?"
    pattern = re.compile(
        rf"\s*(?:(?:/\*[\s\S]*?\*/|\*[^;]*;)\s*)*"
        rf"data\s+({dataset})\s*;\s*set\s+({dataset})\s*;\s*"
        rf"if\s+({name})\s*=\s*'([^'\r\n]+)'\s*;\s*run\s*;\s*",
        re.I | re.ASCII,
    )
    for step in plan:
        if step.get("sas_type") != "data" or len(step["inputs"]) != 1 or len(step["outputs"]) != 1:
            continue
        match = pattern.fullmatch(step["sas_code"])
        if not match or not match[4].rstrip(" "):
            continue
        output, source = (s.upper() for s in (step["outputs"][0], step["inputs"][0]))
        if (match[1].upper() in {output, output.removeprefix("WORK.")}
                and match[2].upper() in {source, source.removeprefix("WORK.")}):
            step["character_filter"] = {"column": match[3], "literal": match[4]}


def measure(program, run_dir, limit, *, review=_approve, select_repair_target=_select_repair_target,
            min_interval_seconds=DEFAULT_MIN_INTERVAL_SECONDS, select_validation_target=None):
    if program not in PROGRAM_OUTPUTS:
        raise ValueError("Choose Program 0 or 2")
    _check_request_limit(limit)
    _check_min_interval(min_interval_seconds)
    if select_repair_target is None:
        select_repair_target = _select_repair_target
    plan = build_step_plan(ROOT / "manifests" / f"program{program}.json")
    _add_sort_key_contracts(plan)
    _add_merge_key_contracts(plan)
    _add_macro_keep_contracts(plan)
    _add_literal_macro_calls(plan)
    _add_set_column_contracts(plan)
    _add_character_filter_contracts(plan)
    run_dir.mkdir(parents=True, exist_ok=False)
    folder = run_dir / "code"
    summary = {"program": program, "status": "INCOMPLETE", "run_id": None,
               "elapsed_seconds": None, "review_seconds": None, "request_limit": limit,
               "min_interval_seconds": min_interval_seconds}
    path = run_dir / "measurement.json"
    write_json_atomic(path, summary)
    review_seconds = 0.0

    def time_review(callback, *args, **kwargs):
        nonlocal review_seconds
        start = perf_counter()
        try:
            return callback(*args, **kwargs)
        finally:
            review_seconds += perf_counter() - start

    def approve(label, source):
        return time_review(review, label, source) is True

    start = perf_counter()
    service = None
    try:
        validator = StepDockerValidator(program, run_dir)
        datasets, variables = (({"HC.ALLDATA_2025JUL": data_io.load_input()}, {})
                               if program == 0 else program2_inputs())
        if program == 2:
            _add_upstream_context(plan, datasets, variables)
        # Read the references on the host. Give generation only names and order for
        # the public outputs each step writes, never reference rows.
        output_columns = {name: data_io.load_sas_output(name).columns.tolist()
                          for name in PROGRAM_OUTPUTS[program]}
        for step in plan:
            if program == 2 and step["action"] == "translate" and len(step["outputs"]) == 1:
                retained = translator._retained_array_members(step["sas_code"])
                if retained:
                    step["retained_columns"] = retained
            columns = {name: output_columns[name.upper()] for name in step.get("outputs", [])
                       if name.upper() in output_columns}
            if columns:
                step["output_columns"] = columns
        service = MeasuredSteps(folder, limit, approve, min_interval_seconds)
        summary["configuration"] = {
            "model_name": service.model_name, "prompt_version": hashlib.sha256(
                Path(translator.__file__).read_bytes()).hexdigest(), "repair_loop": True,
            "column_context": True, "fastclus_helper": True,
            "validation_repair": program == 2, "upstream_context": program == 2, "runtime_repair_policy": "contract-target-macro-keep-v5",
        }
        write_json_atomic(path, summary)
        files = generate_step_code(service, plan, folder, program=program,
                                   check_request_budget=service.check_request_budget, candidate_check=_candidate_problem)
        history = CandidateHistory(folder)
        summary["run_id"] = history.run_id
        approved = {}
        for step, file in files.items():
            source = file.read_bytes().decode("utf-8")
            if hashlib.sha256(source.encode()).hexdigest() != history.pointer["candidates"][step]["code_sha256"]:
                raise ValueError("Candidate file differs from recorded generation")
            accepted = approve(f"Run {step} in Docker?", source)
            history.record({"type": "review", "candidate_id": history.pointer["candidates"][step]["candidate_id"],
                            "approved": accepted})
            if not accepted:
                raise FeedbackDeclined()
            approved[step] = source

        def review_replacement(step, code):
            return approve(f"Run replacement for {step['id']} in Docker?", code)

        result = run_steps_with_repair(
            plan, folder, reviewed=True, program=program, translator_factory=lambda: service,
            review_repair=review_replacement,
            initial_macro_vars=variables, initial_datasets=datasets, approved_snapshot=approved,
            execute_snapshot=validator, check_request_budget=service.check_request_budget, candidate_check=_candidate_problem,
            select_repair_target=partial(time_review, select_repair_target),
            select_validation_target=partial(time_review, select_validation_target) if select_validation_target else None,
        )
        summary["status"] = result.get("repair_status", result["status"])
    except FeedbackDeclined:
        summary["status"] = "REVIEW_REQUIRED"
    except Exception as error:
        summary.update(status="ERROR", error_type=type(error).__name__)
        raise
    finally:
        summary.update(elapsed_seconds=perf_counter() - start - review_seconds, review_seconds=review_seconds)
        if (folder / "translation_history.json").is_file():
            summary["run_id"] = CandidateHistory(folder).run_id
        write_json_atomic(path, summary)
        if service is not None:
            service.client.close()
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", choices=(0, 2), type=int)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--request-limit", required=True, type=int)
    parser.add_argument("--min-interval", type=float, default=DEFAULT_MIN_INTERVAL_SECONDS,
                        metavar="SECONDS", help="seconds between POST starts (minimum and default: %(default)g)")
    args = parser.parse_args(argv)
    result = measure(args.program, args.run_dir, args.request_limit, select_repair_target=_select_repair_target,
                     min_interval_seconds=args.min_interval, select_validation_target=_select_validation_target)
    print(result["status"], args.run_dir)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
