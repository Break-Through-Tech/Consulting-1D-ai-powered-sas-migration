"""Step runner for run_step_plan: translate and run Program 0 and 2 steps (#61).

run_step_plan() walks a manifest in order and calls
execute_step(step, macro_vars, datasets) for each step. StepRunner is that
callback. For every step it asks the translator for Python, shows the code to a
reviewer, runs it in a prepared scope, and hands back the datasets and macro
variables the step produced.

Macro definitions are translated once into Python functions that are kept for
later steps. Steps that call a macro get those functions in their scope.

Generated code runs with exec(), so nothing runs until review_code approves it.
"""

from __future__ import annotations

import ast
import inspect
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import wraps
from pathlib import Path
from traceback import walk_tb
from typing import Callable, List
from uuid import uuid4

import numpy as np
import pandas as pd

from src import sas_procs
from src.orchestrate import run_step_plan
from src.pipeline_retry import RequestNotDispatched, retry_call
from src.translation_history import CandidateHistory, HistoryStorageError, error_details


_STEP_FILENAME_PREFIX = "<generated step "


class StepExecutionError(RuntimeError):
    """A translated step could not be reviewed, run or did not return its results."""

    def __init__(self, message, *, repair_hint=None, analysis_column=None):
        super().__init__(message)
        self.repair_hint = repair_hint
        self.analysis_column = analysis_column


def _analysis_shape(table, var):
    """Describe an analysis column without returning any observations."""
    labels = [label for label in table.columns if isinstance(label, str) and label.upper() == var.upper()]
    if len(labels) != 1:
        return f"{len(table)} rows, column {var!r} {'absent' if not labels else 'ambiguous'}"
    values = table[labels[0]]
    return f"{len(table)} rows, column {var!r} dtype {values.dtype}, {int(values.count())} nonmissing"


class StepSetupError(RuntimeError):
    """The runner cannot prepare this step for execution."""


def macro_name(step):
    """Name of the macro a `macro` step defines, e.g. 'kmeans' for %macro kmeans(...)."""
    match = re.search(r"%macro\s+(\w+)", step.get("sas_code", ""), re.IGNORECASE)
    if not match:
        raise StepSetupError(f"{step['id']}: no %macro definition found in the SAS code.")
    return match.group(1).lower()


def expand_name_list(text, columns=None):
    """Split a SAS variable list into names and expand ranges: 'A HAI_1-HAI_3' -> A HAI_1 HAI_2 HAI_3.

    A range is NAME<number>-NAME<number> (or NAME<number>-<number>) with the same
    NAME on both sides, counting up. Generated code gets this in its scope because
    every step that reads &measure_all needs it, and it is easy to get wrong.

    With columns (for example df.columns), each name is returned spelled as in
    columns, ignoring case, because SAS does: &measure_all says OP_18b and the data
    column is OP_18B. A name with no matching column is returned as written.
    """
    if isinstance(text, (list, tuple)):
        raise TypeError("expand_name_list expects SAS name-list text. Pass the original string and expand it once.")
    names = _expand_ranges(text)
    if columns is None:
        return names

    spelling = {}
    for column in columns:
        if isinstance(column, str):
            spelling.setdefault(column.upper(), column)
    return [spelling.get(name.upper(), name) for name in names]


def _expand_ranges(text):
    names = []
    for token in str(text).split():
        if "-" not in token:
            names.append(token)
            continue
        left, right = token.split("-", 1)
        start = re.fullmatch(r"(.*?)(\d+)", left)
        end = re.fullmatch(r"(.*?)(\d+)", right)
        if not start or not end or end.group(1) not in ("", start.group(1)):
            raise ValueError(f"Cannot expand the SAS name range {token!r}.")
        first, last = int(start.group(2)), int(end.group(2))
        if last < first:
            raise ValueError(f"Cannot expand the SAS name range {token!r}: it counts down.")
        names.extend(f"{start.group(1)}{number}" for number in range(first, last + 1))
    return names


def _column_labels(frame):
    return {column.upper() for column in frame.columns if isinstance(column, str)}


def project_output_columns(frame: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Return a projected DataFrame in the requested SAS spelling and column order.

    The names select existing columns case-insensitively. Missing and ambiguous
    names raise errors. Use the returned frame directly as the projection result.
    """
    labels = {}
    for column in frame.columns:
        if isinstance(column, str):
            labels.setdefault(column.upper(), []).append(column)

    sources = []
    for name in names:
        matches = labels.get(name.upper(), [])
        if not matches:
            raise KeyError(f"Required SAS output column {name!r} is missing from the source table.")
        if len(matches) > 1:
            raise ValueError(f"Required SAS output column {name!r} matches multiple source columns: {matches!r}.")
        sources.append(matches[0])
    return frame.loc[:, sources].set_axis(names, axis="columns")


def _macro_output_issues(frame, required, source, preserved, *, outer_merge=False):
    """Check required names and verify source-backed fields without disclosing values."""
    labels = Counter(c.upper() for c in frame.columns if isinstance(c, str))
    absent = [c.upper() for c in required if not labels[c.upper()]]
    ambiguous = [c.upper() for c in required if labels[c.upper()] > 1]
    changed = []
    if preserved and len(frame) and not absent and not ambiguous:
        try:
            original = project_output_columns(source, preserved)
        except (KeyError, ValueError):
            return absent, ambiguous, changed
        result = project_output_columns(frame, preserved)
        matched = pd.MultiIndex.from_frame(result).isin(pd.MultiIndex.from_frame(original))
        if not matched.all():
            # An unfiltered SAS MERGE can add BY groups with no provider-side row.
            # Only set aside wholly missing additions when every original tuple,
            # including duplicates and partial missing values, is still present.
            if outer_merge and result.loc[~matched].isna().all(axis=None):
                def counts(table):
                    rows = table.astype(object).where(table.notna(), None)
                    return Counter(rows.itertuples(index=False, name=None))

                if counts(result.loc[matched]) == counts(original):
                    return absent, ambiguous, changed
            changed = preserved
    return absent, ambiguous, changed


def _check_merge_preserves_right_values(step, datasets, output):
    """Catch an invented missing column in a plain one-key MERGE with unique keys."""
    keys = step["merge_keys"]
    if len(keys) != 1:
        return
    left, right = (datasets[name] for name in step["inputs"])

    def keyed(frame, columns):
        values = project_output_columns(frame, [*keys, *columns]).set_index(keys[0])
        return values.loc[values.index.notna()]

    left_labels, right_labels = _column_labels(left), _column_labels(right)
    fields = sorted(right_labels - left_labels - set(keys))
    if not fields:
        return
    try:
        expected = keyed(right, fields)
        left_rows, actual = keyed(left, []), keyed(output, [])
    except (KeyError, ValueError):
        return  # Ambiguous inputs or keys do not establish this value-preservation check.
    if not (expected.index.is_unique and left_rows.index.is_unique and actual.index.is_unique):
        return
    output_labels = Counter(c.upper() for c in output.columns if isinstance(c, str))
    lost = {}
    for field in fields:
        present = expected[field].notna()
        if output_labels[field] == 1:
            missing = keyed(output, [field])[field].reindex(expected.index).isna()
            present &= missing
        if present.any():
            lost[field] = int(present.sum())
    if lost:
        reason = ("A plain SAS MERGE must retain right-source nonmissing values for matching BY keys. "
                  "Resolve SAS-equivalent names from the existing source before projection. "
                  "Do not create missing stand-ins for required columns.")
        raise StepExecutionError(f"{step['id']}: lost right-source values by column {lost}. {reason}",
                                 repair_hint={"target": step["id"], "automatic": True, "reason": reason})


def _check_character_filter(step, datasets, outputs):
    source, = step["inputs"]
    output, = step["outputs"]
    original, result = datasets[source], outputs[output]
    predicate = step["character_filter"]
    column, literal = predicate["column"], predicate["literal"]
    try:
        before = project_output_columns(original, [column])[column]
    except (KeyError, ValueError):
        return  # The incoming column contract cannot be established here.
    if pd.api.types.infer_dtype(before, skipna=True) not in {"string", "empty"}:
        return  # An inferred numeric or mixed column has no proven character comparison contract.
    try:
        after = project_output_columns(result, [column])[column]
    except (KeyError, ValueError) as error:
        raise StepExecutionError(
            f"{step['id']}: SAS character filter must preserve {column!r} in {output}: {error}"
        ) from error
    expected_label = literal.rstrip(" ")
    expected = int(before.astype("string").str.rstrip(" ").eq(expected_label).sum())
    matched = int(after.astype("string").str.rstrip(" ").eq(expected_label).sum())
    missing = sorted(_column_labels(original) - _column_labels(result))
    if expected != len(result) or matched != len(result) or missing:
        raise StepExecutionError(
            f"{step['id']}: SAS subsetting IF {column} = {literal!r} matches {expected} of "
            f"{len(original)} rows in {source}; {output} returned {len(result)} rows "
            f"({matched} match the SAS predicate). Missing source columns: {missing}. "
            "Preserve the full literal including its prefix, compare ignoring trailing spaces only, "
            "and retain the selected input observations and columns."
        )


def _match_column(columns, key):
    """The column that `key` means, ignoring case, or `key` itself.

    Only a text name that is not an exact column, and that matches exactly one column
    ignoring case, is changed. Anything else is left for pandas to handle.
    """
    if isinstance(key, str) and key not in columns:
        matches = [c for c in columns if isinstance(c, str) and c.upper() == key.upper()]
        if len(matches) == 1:
            return matches[0]
    return key


def _match_columns(columns, keys):
    """_match_column for one name or a list of names. Other objects (masks, functions) pass through."""
    if isinstance(keys, (list, tuple)):
        return type(keys)(_match_column(columns, key) for key in keys)
    return _match_column(columns, keys)


class SasFrame(pd.DataFrame):
    """A DataFrame whose column names ignore case, like SAS (df['Measure_Name'] finds measure_name).

    Works for df[name], df[[names]], df[name] = value, sort_values(by=), drop(columns=),
    dictionary-based rename(columns=), groupby(by), dropna(subset=), drop_duplicates(subset=)
    and merge(on=, left_on=, right_on=).
    A name is changed only when the exact name is missing and exactly one column matches
    ignoring case. Generated code reads columns under a different case than the one that
    made them, and SAS accepts that.

    Not covered: `'x' in df.columns` (use expand_name_list for name lists), `pd.merge(a, b, on=)`
    as a function, and the column picked after a groupby (`df.groupby('g')['V']`).
    """

    @property
    def _constructor(self):
        return SasFrame

    def _match(self, key):
        return _match_columns(self.columns, key)

    def __getitem__(self, key):
        return super().__getitem__(self._match(key))

    def __setitem__(self, key, value):
        super().__setitem__(self._match(key), value)

    def sort_values(self, by=None, *args, **kwargs):
        if kwargs.get("axis", 0) in (0, "index"):
            by = self._match(by)
        return super().sort_values(by, *args, **kwargs)

    def drop(self, labels=None, *args, **kwargs):
        if kwargs.get("axis", 0) in (1, "columns"):
            labels = self._match(labels)
        if "columns" in kwargs:
            kwargs["columns"] = self._match(kwargs["columns"])
        return super().drop(labels, *args, **kwargs)

    def rename(self, *args, columns=None, **kwargs):
        if isinstance(columns, Mapping):
            columns = {_match_column(self.columns, name): replacement
                       for name, replacement in columns.items()}
        return super().rename(*args, columns=columns, **kwargs)

    def groupby(self, by=None, *args, **kwargs):
        return super().groupby(self._match(by), *args, **kwargs)

    def dropna(self, *args, **kwargs):
        if "subset" in kwargs:
            kwargs["subset"] = self._match(kwargs["subset"])
        return super().dropna(*args, **kwargs)

    def drop_duplicates(self, *args, **kwargs):
        if "subset" in kwargs:
            kwargs["subset"] = self._match(kwargs["subset"])
        return super().drop_duplicates(*args, **kwargs)

    def merge(self, right, *args, **kwargs):
        # SAS MERGE ... BY x matches x in both data sets whatever their case. When the
        # two spellings differ, the right data set's column takes the left one's spelling.
        if isinstance(right, pd.DataFrame):
            if kwargs.get("on") is not None:
                keys = kwargs["on"] if isinstance(kwargs["on"], (list, tuple)) else [kwargs["on"]]
                renames = {}
                for key in keys:
                    left_name = _match_column(self.columns, key)
                    right_name = _match_column(right.columns, key)
                    if left_name != right_name and right_name in right.columns:
                        renames[right_name] = left_name
                if renames:
                    right = right.rename(columns=renames)
                kwargs["on"] = _match_columns(self.columns, kwargs["on"])
            if kwargs.get("left_on") is not None:
                kwargs["left_on"] = self._match(kwargs["left_on"])
            if kwargs.get("right_on") is not None:
                kwargs["right_on"] = _match_columns(right.columns, kwargs["right_on"])
        return super().merge(right, *args, **kwargs)


class SasNames(dict):
    """A dict whose keys ignore case, like SAS dataset names (WORK.X is work.x).

    Generated code often builds a dataset name from a macro variable such as
    quarter ('Jul'), which gives a different case than the manifest ('JUL').
    """

    def __init__(self, items=()):
        super().__init__()
        self.update(items)

    @staticmethod
    def _key(key):
        return key.upper() if isinstance(key, str) else key

    def __getitem__(self, key):
        return super().__getitem__(self._key(key))

    def __setitem__(self, key, value):
        super().__setitem__(self._key(key), value)

    def __contains__(self, key):
        return super().__contains__(self._key(key))

    def __delitem__(self, key):
        super().__delitem__(self._key(key))

    def get(self, key, default=None):
        return super().get(self._key(key), default)

    def pop(self, key, *default):
        return super().pop(self._key(key), *default)

    def setdefault(self, key, default=None):
        return super().setdefault(self._key(key), default)

    def update(self, items=(), **named):
        for key, value in dict(items, **named).items():
            self[key] = value


class StepRunner:
    """Callable for run_step_plan(plan, runner, ...).

    translator: needs translate_macro_definition(step, name) and
        translate_step(step, macro_vars, macros), as GeminiSASTranslator has.
    review_code: review_code(step, code) -> True to allow the code to run.
        There is no default, so generated code cannot run unreviewed.
    code_dir: when given, each step's reviewed code is saved as <step id>.py.
    """

    def __init__(
        self,
        translator,
        review_code: Callable[[dict, str], bool],
        *,
        code_dir=None,
        max_attempts=3,
        retry_delay_seconds=2.0,
    ):
        if not callable(review_code):
            raise TypeError("review_code must be a function (step, code) -> bool.")
        self.translator = translator
        self.review_code = review_code
        self.code_dir = Path(code_dir) if code_dir else None
        self.max_attempts = max_attempts
        self.retry_delay_seconds = retry_delay_seconds
        self.macros = {}
        self.generated_code = {}

    def __call__(self, step, macro_vars, datasets):
        return self.execute_step(step, macro_vars, datasets)

    def execute_step(self, step, macro_vars, datasets):
        if step["kind"] == "macro":
            return self._define_macro(step)
        return self._run_step(step, macro_vars, datasets)

    # -- internals -----------------------------------------------------------

    def _request(self, operation):
        # Temporary API failures are retried; other errors are raised as they are.
        code, _attempts = retry_call(
            operation, max_attempts=self.max_attempts, delay_seconds=self.retry_delay_seconds,
        )
        return code

    def _scope(self):
        # Fresh scope per step, so one step cannot see another step's variables.
        return {"pd": pd, "np": np, "List": List, "sas_procs": sas_procs,
                "expand_name_list": expand_name_list, "project_output_columns": project_output_columns,
                **self.macros}

    def _approve(self, step, code):
        if not isinstance(code, str) or not code.strip():
            raise StepExecutionError(f"{step['id']}: the translator returned no Python code.")
        if self.review_code(step, code) is not True:
            raise StepExecutionError(f"{step['id']}: generated code was not approved.")
        self.generated_code[step["id"]] = code
        if self.code_dir is not None:
            self.code_dir.mkdir(parents=True, exist_ok=True)
            (self.code_dir / f"{step['id']}.py").write_bytes(code.encode("utf-8"))

    def _caller_global_error(self, step, scope, caller_frame, macro_frame, line, leaf):
        """Check an actual macro argument against its configured SAS global."""
        if not step.get("upstream_macro_vars"):
            return None
        columns, missing = set(), set()
        expanded_arg = None
        if leaf.f_code is expand_name_list.__code__:
            expanded_arg = leaf.f_locals.get("text")
            if type(expanded_arg) not in (list, tuple):
                return None
        else:
            missing_lookup = getattr(pd.Index, "_raise_if_missing", None)
            if leaf.f_code is not getattr(missing_lookup, "__code__", None) or leaf.f_locals.get("axis_name") != "columns":
                return None
            index, keys = leaf.f_locals.get("self"), leaf.f_locals.get("key")
            if not isinstance(index, pd.Index) or not isinstance(keys, (pd.Index, list, np.ndarray)):
                return None
            columns = {s.upper() for s in index if isinstance(s, str)}
            requested = {s.upper() for s in keys if isinstance(s, str)}
            missing = requested - columns
            if not missing:
                return None
        tree = ast.parse(self.generated_code[step["id"]])
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.lineno <= line <= n.end_lineno]
        if len(calls) != 1 or not isinstance(calls[0].func, ast.Name):
            return None
        call = calls[0]
        fn = self.macros.get(call.func.id)
        if not inspect.isfunction(fn) or fn.__code__ is not macro_frame.f_code or "__signature__" in fn.__dict__:
            return None
        if any(kw.arg is None for kw in call.keywords) or any(isinstance(a, ast.Starred) for a in call.args):
            return None
        try:
            signature = inspect.signature(fn, follow_wrapped=False)
            bound = signature.bind(*call.args, **{kw.arg: kw.value for kw in call.keywords})
        except (TypeError, ValueError):
            return None
        for name in step["upstream_macro_vars"]:
            arg = bound.arguments.get(name)
            if isinstance(arg, ast.Name):
                supplied = caller_frame.f_locals.get(arg.id)
            elif isinstance(arg, ast.Constant):
                supplied = arg.value
            else:
                continue
            expected = step["upstream_macro_vars"][name]
            if (type(expected) is not str or type(scope["macro_vars"].get(name)) is not str
                    or scope["macro_vars"][name] != expected):
                continue
            received = macro_frame.f_locals.get(name)
            wrong_type = expanded_arg is not None and supplied is received is expanded_arg
            wrong_columns = (type(supplied) is str and type(received) is str and received == supplied
                             and set(expected.upper().split()) <= columns
                             and missing.intersection(supplied.upper().split()))
            if wrong_type or wrong_columns:
                return {"target": step["id"], "automatic": True,
                        "reason": f"The caller supplied a different name list for {name}. "
                                  f"Pass macro_vars[{name!r}] to the macro."}
        return None

    def _merge_repair_hint(self, call, merge, key, source_id, merge_keys):
        """Resolve both operands of a failed literal-key pandas merge."""
        if (not isinstance(call.func, ast.Attribute) or call.func.attr != "merge"
                or not isinstance(call.func.value, ast.Name) or call.func.value.id != "pd"):
            return None
        keywords = {kw.arg: kw.value.value for kw in call.keywords
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)}
        common = keywords.get("on")
        requested = (common, common) if common is not None else (keywords.get("left_on"), keywords.get("right_on"))
        if None in requested or key not in requested:
            return None
        actual = []
        for side, name in zip(("left", "right"), requested):
            frame = merge.f_locals.get(side)
            if type(frame) not in (pd.DataFrame, SasFrame) or name in frame.index.names:
                return None
            matches = [col for col in frame.columns if isinstance(col, str) and col.upper() == name.upper()]
            if len(matches) != 1 or matches[0] in frame.index.names:
                return None
            actual.append(matches[0])
        if tuple(actual) == requested:
            return None
        guidance = (
            f"Use left_on={actual[0]!r}, right_on={actual[1]!r} and preserve the other arguments."
            if common is None else
            f"Use left_on={actual[0]!r}, right_on={actual[1]!r} or align both labels before using on. "
            "Keep one SAS BY column with the left spelling."
        )
        if common is not None and common.upper() in merge_keys:
            guidance = ("Align the exact key labels before a shared-key merge, or use the SAS-aware "
                        "left.merge(right, on=..., how=...) with the existing merge arguments. "
                        "Keep one BY column with the IDs from both inputs, including unmatched rows.")
        cluster_keys = (actual[0] == "CLUSTER" and actual[1].upper() == "CLUSTER"
                        and "sas_procs.fastclus" in self.generated_code[source_id])
        if cluster_keys:
            guidance = ("Keep the left row key 'CLUSTER' and align the ranked center lookup to 'CLUSTER' "
                        "before merging with on='CLUSTER'. A case-only assignment on SasFrame does not "
                        "rename the row key. For the SAS rank/ABS/outer MERGE pattern, use "
                        "sas_procs.rank_fastclus_rows on the unmodified second FASTCLUS result.")
        return {
            "target": source_id, "automatic": True, "kind": "fastclus_merge_key_case" if cluster_keys else "merge_key_case",
            "reason": (f"pd.merge requires exact labels. Left key is {actual[0]!r}; right key is {actual[1]!r}. "
                       f"Failing call: {ast.unparse(call)}\n{guidance}"),
        }

    def _column_case_hint(self, source, source_id, source_frame, line, frames, key):
        lookup = next((frame for frame, _ in reversed(frames)
                       if frame.f_code is pd.DataFrame.__getitem__.__code__), None)
        lookup_key = lookup.f_locals.get("key") if lookup is not None else None
        if type(lookup_key) is not str or lookup_key != key:
            return None
        table = lookup.f_locals.get("self")
        if type(table) is not pd.DataFrame or key in table.columns:
            return None
        matches = [label for label in table.columns if isinstance(label, str) and label.upper() == key.upper()]
        if len(matches) != 1:
            return None
        accesses = [node for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.Subscript) and node.lineno <= line <= node.end_lineno
                    and isinstance(node.value, ast.Name) and source_frame.f_locals.get(node.value.id) is table
                    and isinstance(node.slice, ast.Constant) and node.slice.value == key]
        if len(accesses) == 1:
            return {"target": source_id, "automatic": True,
                    "reason": f"Plain pandas lookup uses {key!r}; the unique SAS-equivalent column is {matches[0]!r}."}
        return None

    def _repair_hint(self, step, scope, error, frames, generated):
        """Recognize direct contract violations without evaluating source or sending values."""
        step_id = step["id"]
        source_id, source_frame, line = generated[-1]
        source = self.generated_code[source_id]
        leaf = frames[-1][0]
        dataset_error = (type(error) is KeyError and source_id == step_id
                         and leaf.f_code is SasNames.__getitem__.__code__
                         and leaf.f_locals.get("self") is scope.get("datasets"))
        fastclus_error = (type(error) is NotImplementedError
                          and leaf.f_code is getattr(sas_procs.fastclus, "__code__", None)
                          and not isinstance(leaf.f_locals.get("var"), str))
        if (type(error) in (KeyError, TypeError) and len(generated) == 2 and generated[0][0] == step_id
                and source_id in step.get("depends_on", ())):
            hint = self._caller_global_error(step, scope, generated[0][1], source_frame, generated[0][2], leaf)
            if hint:
                return hint
        merge = None
        if (type(error) is KeyError and len(error.args) == 1 and type(error.args[0]) is str
                and leaf.f_code is getattr(getattr(pd.DataFrame, "_get_label_or_level_values", None), "__code__", None)):
            merge = next((frame for frame, _ in reversed(frames)
                          if frame.f_code is getattr(pd.merge, "__code__", None)), None)
        if merge is None and type(error) is KeyError and len(error.args) == 1 and type(error.args[0]) is str:
            hint = self._column_case_hint(source, source_id, source_frame, line, frames, error.args[0])
            if hint:
                return hint
        binding_error = type(error) is TypeError and source_id == step_id and leaf is source_frame
        if not (dataset_error or fastclus_error or binding_error or merge is not None):
            return None
        tree = ast.parse(source)
        if dataset_error:
            key = error.args[0]
            if not isinstance(key, str) or key in {name.upper() for name in step.get("inputs", ())}:
                return None
            for node in ast.walk(tree):
                if (isinstance(node, ast.Subscript) and node.lineno <= line <= node.end_lineno
                        and isinstance(node.value, ast.Name) and node.value.id == "datasets"
                        and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)
                        and node.slice.value.upper() == key):
                    return {"target": step_id, "automatic": True, "reason": f"Dataset {key!r} is absent from the step's declared inputs."}
            return None

        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and node.lineno <= line <= node.end_lineno]
        if len(calls) != 1:
            return None
        call = calls[0]
        if merge is not None:
            return self._merge_repair_hint(call, merge, error.args[0], source_id,
                                           step.get("merge_keys", ()) if source_id == step_id else ())
        if (fastclus_error and isinstance(call.func, ast.Attribute) and call.func.attr == "fastclus"
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "sas_procs"
                and not any(isinstance(arg, ast.Starred) for arg in call.args)):
            var = (call.args[1] if len(call.args) > 1
                   else next((kw.value for kw in call.keywords if kw.arg == "var"), None))
            if isinstance(var, (ast.List, ast.Tuple, ast.Dict, ast.Set)) or (
                    isinstance(var, ast.Constant) and not isinstance(var.value, str)):
                return {"target": source_id, "automatic": True, "reason": "This code passes a non-string literal as FASTCLUS VAR."}
        if (binding_error and isinstance(call.func, ast.Name)
                and any(isinstance(node, (ast.Assign, ast.Expr, ast.Return, ast.AnnAssign)) and node.value is call
                        for node in ast.walk(tree))):
            macro = self.macros.get(call.func.id)
            # Restrict this to simple direct calls with a known function and
            # no argument expansion or expressions that can themselves fail.
            if (inspect.isfunction(macro) and source_frame.f_locals.get(call.func.id) is macro
                    and "__signature__" not in macro.__dict__
                    and all(isinstance(arg, (ast.Name, ast.Constant)) for arg in call.args)
                    and all(kw.arg and isinstance(kw.value, (ast.Name, ast.Constant)) for kw in call.keywords)):
                try:
                    signature = inspect.signature(macro, follow_wrapped=False)
                except (TypeError, ValueError):
                    return None
                try:
                    signature.bind(*([None] * len(call.args)), **dict.fromkeys(kw.arg for kw in call.keywords))
                except TypeError:
                    return {"target": step_id, "reason": f"The call does not bind to the {call.func.id} signature."}
        return None

    def _exec(self, step, code, scope):
        try:
            exec(compile(code, f"{_STEP_FILENAME_PREFIX}{step['id']}>", "exec"), scope)
        except Exception as error:
            frames = list(walk_tb(error.__traceback__))
            locations = [
                (frame.f_code.co_filename[len(_STEP_FILENAME_PREFIX):-1], frame, line)
                for frame, line in frames
                if frame.f_code.co_filename.startswith(_STEP_FILENAME_PREFIX)
            ]
            trace = ""
            hint = None
            analysis_column = None
            if locations:
                trace = " (generated code: " + " -> ".join(f"{name}:{line}" for name, _, line in locations) + ")"
                name, _, line = locations[-1]
                lines = self.generated_code.get(name, "").splitlines()
                if 1 <= line <= len(lines):
                    trace += f"\nGenerated source at {name}:{line}: {lines[line - 1].strip()}"
                    hint = self._repair_hint(step, scope, error, frames, locations)
                    univariate = next((frame for frame, _ in frames
                                       if frame.f_code is getattr(sas_procs.univariate_percentiles, "__code__", None)), None)
                    if univariate is not None:
                        data, var = (univariate.f_locals.get(key) for key in ("data", "var"))
                        if isinstance(data, pd.DataFrame) and isinstance(var, str):
                            trace += f"\nUNIVARIATE analysis input: {_analysis_shape(data, var)}."
                            trace += "\nCheck whether the published input or the macro's transformation removed observations."
                            analysis_column = var
                    leaf = frames[-1][0]
                    if (type(error) is AttributeError and error.name == "isna"
                            and type(error.obj) is np.ndarray):
                        trace += ("\nThe .isna() receiver is an ndarray. np.where returns an ndarray; "
                                  "use pd.isna(array) or preserve the source Series index with Series.where.")
                    if type(error) is ValueError and leaf.f_code is project_output_columns.__code__:
                        key = leaf.f_locals.get("name")
                        matches = leaf.f_locals.get("matches", ())
                        if isinstance(key, str) and len(matches) > 1:
                            if key.upper() == "CLUSTER" and "sas_procs.fastclus" in self.generated_code[name]:
                                trace += (f"\nThe projection operand has case-equivalent cluster labels {matches!r}. "
                                          "Rank and join the unmodified second FASTCLUS result with "
                                          "sas_procs.rank_fastclus_rows for the SAS rank/ABS/outer MERGE pattern.")
                            declared = {}
                            inputs = scope.get("datasets")
                            if type(inputs) is SasNames:
                                for table in step["inputs"]:
                                    frame = inputs.get(table)
                                    if type(frame) in (pd.DataFrame, SasFrame):
                                        declared[table] = [c for c in frame.columns
                                                           if isinstance(c, str) and c.upper() == key.upper()][:8]
                            trace += (f"\nProjection key matches in the step's declared inputs: {declared!r}. "
                                      "Find the first producer of the ambiguity. Preserve the source-backed "
                                      "values for every row before projecting a single column.")
                    if (type(error) is KeyError and len(error.args) == 1 and isinstance(error.args[0], str)
                            and error.args[0].upper() == "CLUSTER" and "sas_procs.fastclus" in self.generated_code[name]
                            and leaf.f_code is getattr(pd.DataFrame._get_label_or_level_values, "__code__", None)):
                        operand = leaf.f_locals.get("self")
                        if (type(operand) is SasFrame
                                and any(f.f_code is pd.DataFrame.sort_values.__code__
                                        and f.f_locals.get("self") is operand for f, _ in frames)
                                and not any(isinstance(c, str) and c.upper() == "CLUSTER" for c in operand.columns)):
                            trace += ("\nFASTCLUS row sort: the sort operand has no cluster column in any case. "
                                      "Check the preceding drop. On SasFrame, assigning 'Cluster' updates 'CLUSTER'; "
                                      "write abs() to 'CLUSTER' when SAS requires it and keep that column through the join.")
                    if (isinstance(error, ValueError) and
                            leaf.f_code is getattr(pd.DataFrame._get_label_or_level_values, "__code__", None)):
                        table, key = (leaf.f_locals.get(k) for k in ("self", "key"))
                        if isinstance(table, pd.DataFrame) and isinstance(key, str) and list(table.columns).count(key) > 1:
                            trace += (f"\nThe failing operand contains duplicate labels for {key!r}. "
                                      "Replace or drop the old key before renaming a new column to its name.")
                    if (isinstance(error, TypeError) and "for dtype 'float64'" in str(error)
                            and re.fullmatch(r"""\s*\w+\.loc\[.+\]\s*=\s*(?:'[^'\\]*'|"[^"\\]*")\s*""",
                                             lines[line - 1])):
                        trace += ("\nA literal character label cannot be assigned to this float64 column. "
                                  "For a new SAS character variable, initialize an index-aligned "
                                  "pd.Series(pd.NA, index=df.index, dtype='object') before assigning labels.")
            raise StepExecutionError(
                f"{step['id']}: generated code failed: {type(error).__name__}: {error}{trace}",
                repair_hint=hint, analysis_column=analysis_column,
            ) from error

    def _define_macro(self, step):
        name = macro_name(step)
        code = self._request(lambda: self.translator.translate_macro_definition(step, name))
        self._approve(step, code)

        scope = self._scope()
        self._exec(step, code, scope)
        function = scope.get(name)
        if not callable(function):
            raise StepExecutionError(
                f"{step['id']}: generated code must define a function named {name!r}."
            )
        self.macros[name] = function
        return {}

    def _run_step(self, step, macro_vars, datasets):
        for name in step.get("inputs", []):
            if not isinstance(datasets.get(name), pd.DataFrame):
                raise StepSetupError(f"{step['id']}: required input {name!r} is missing or is not a DataFrame.")
        signatures = {name: f"{name}{inspect.signature(fn)}" for name, fn in self.macros.items()}
        code = self._request(
            lambda: self.translator.translate_step(step, dict(macro_vars), signatures)
        )
        self._approve(step, code)

        scope = self._scope()
        # Copies, so a step cannot change a dataset that later steps still need.
        scope["datasets"] = SasNames(
            {name: SasFrame(datasets[name].copy(deep=True)) for name in step.get("inputs", [])}
        )
        scope["macro_vars"] = dict(macro_vars)
        projection = None
        if step.get("macro_keep_columns"):
            def observe_projection(frame, names):
                nonlocal projection
                result = project_output_columns(frame, names)
                projection = (result, _column_labels(frame) - _column_labels(result))
                return result

            scope["project_output_columns"] = observe_projection
        observation = step.get("macro_keep_observation")
        macro_returns = []
        if observation and inspect.isfunction(scope.get(observation["macro_name"])):
            name = observation["macro_name"]
            macro = scope[name]
            source_name, = step["inputs"]
            output_name, = step["outputs"]
            source = datasets[source_name]
            source_view = scope["datasets"][source_name]
            signature = inspect.signature(macro)
            required = step["macro_keep_columns"][output_name]

            @wraps(macro)
            def observe_macro(*args, **kwargs):
                bound = signature.bind(*args, **kwargs).arguments
                supplied = [v for v in bound.values() if isinstance(v, pd.DataFrame)]
                correct_input = (len(supplied) == 1 and supplied[0] is source_view
                                 and pd.DataFrame(source_view).equals(source))
                correct_arguments = all(isinstance(bound.get(k), str) and bound[k].upper() == v.upper()
                                        for k, v in observation["arguments"].items())
                result = macro(*args, **kwargs)
                issues = None
                if correct_input and correct_arguments and isinstance(result, pd.DataFrame):
                    issues = _macro_output_issues(result, required, source, observation["preserve"],
                                                 outer_merge=observation.get("outer_merge", False))
                macro_returns.append((result, issues))
                return result

            scope[name] = observe_macro
        self._exec(step, code, scope)

        outputs = scope.get("outputs")
        if not isinstance(outputs, dict):
            raise StepExecutionError(f"{step['id']}: generated code must assign a dict named 'outputs'.")
        outputs = SasNames(outputs)
        missing = [name for name in step.get("outputs", []) if name not in outputs]
        if missing:
            raise StepExecutionError(f"{step['id']}: outputs is missing {missing}.")
        not_frames = [name for name in step.get("outputs", [])
                      if not isinstance(outputs[name], pd.DataFrame)]
        if not_frames:
            types = {name: type(outputs[name]).__name__ for name in not_frames}
            raise StepExecutionError(f"{step['id']}: outputs {not_frames} are not DataFrames. Got {types}.")

        if step.get("character_filter"):
            _check_character_filter(step, datasets, outputs)

        sort_keys = step.get("sort_key_contracts", {})
        macro_keep = step.get("macro_keep_columns", {})
        set_columns = step.get("set_columns", {})
        merge_keys = {step["outputs"][0]: step["merge_keys"]} if step.get("merge_keys") else {}
        for dataset in dict.fromkeys((*macro_keep, *sort_keys, *set_columns, *merge_keys)):
            frame = outputs[dataset]
            labels = _column_labels(frame)
            checks = [("SAS BY columns", f" required by {consumer}", keys)
                      for consumer, keys in sort_keys.get(dataset, {}).items()]
            if dataset in macro_keep:
                checks.insert(0, ("SAS macro KEEP columns", "", macro_keep[dataset]))
            if dataset in merge_keys:
                checks.insert(0, ("SAS MERGE BY columns", "", merge_keys[dataset]))
            if dataset in set_columns:
                checks.insert(0, ("SAS SET columns", "", set_columns[dataset]))
            for contract, consumer, required in checks:
                absent = [name.upper() for name in required if name.upper() not in labels]
                ambiguous, changed = [], []
                if dataset in macro_keep and contract == "SAS macro KEEP columns":
                    preserved = observation["preserve"] if observation else []
                    source = datasets[step["inputs"][0]] if preserved else None
                    absent, ambiguous, changed = _macro_output_issues(
                        frame, required, source, preserved, outer_merge=bool(observation and observation.get("outer_merge"))
                    )
                if contract in ("SAS SET columns", "SAS MERGE BY columns"):
                    absent, ambiguous, _ = _macro_output_issues(frame, required, None, [])
                if absent or ambiguous or changed:
                    columns = [name[:128] for name in frame.columns[:64] if isinstance(name, str)]
                    affected = {*absent, *ambiguous, *(c.upper() for c in changed)}
                    input_matches = {
                        name: [column for column in datasets[name].columns
                               if isinstance(column, str) and column.upper() in affected]
                        for name in step.get("inputs", [])
                    }
                    hint = None
                    detail = ""
                    if contract == "SAS SET columns":
                        detail = (" A plain multiple-input SET appends observations and preserves the input columns. "
                                  "A downstream BY list specifies only the sort keys.")
                        hint = {"target": step["id"], "automatic": True, "reason": detail.strip()}
                    if contract == "SAS MERGE BY columns":
                        detail = (" Align the input key labels before merging to keep one source-backed "
                                  "BY column. Preserve key values from both inputs, including unmatched rows.")
                        if ambiguous and all(
                            sum(isinstance(c, str) and c.upper() == key for c in datasets[name].columns) == 1
                            for key in required for name in step["inputs"]
                        ):
                            hint = {"target": step["id"], "automatic": True, "reason": detail.strip()}
                    if (absent and not (ambiguous or changed) and projection is not None
                            and projection[0] is frame and set(absent) <= projection[1]):
                        detail = (" The caller's project_output_columns dropped these required columns from "
                                  "its source table. Publish the full result required by the SAS macro KEEP list.")
                        hint = {"target": step["id"], "automatic": True, "reason": detail.strip()}
                    if observation and len(macro_returns) == 1 and macro_returns[0][0] is frame:
                        returned_issues = macro_returns[0][1]
                        if returned_issues == (absent, ambiguous, changed):
                            detail = (" The linked macro returned this same defective frame for the declared input "
                                      "and literal column arguments. Preserve required columns and source values "
                                      "at the macro return.")
                            hint = {"target": observation["target"], "automatic": True, "reason": detail.strip()}
                        elif returned_issues == ([], [], []):
                            detail = " The caller changed a conforming macro result before publishing it."
                            hint = {"target": step["id"], "automatic": True, "reason": detail.strip()}
                    problem = f"lacks {contract} {absent}{consumer}" if absent else f"violates {contract}{consumer}"
                    if ambiguous:
                        problem += f" (ambiguous required names: {ambiguous})"
                    if changed:
                        problem += f" (invalid preserved values for columns {changed})"
                    raise StepExecutionError(
                        f"{step['id']}: output {dataset} {problem}. "
                        f"Produced {len(frame)} rows with {len(frame.columns)} columns "
                        f"(up to 64 shown): {columns}. Matching columns in declared inputs: {input_matches}. "
                        f"Preserve the required columns even for zero rows.{detail}",
                        repair_hint=hint,
                    )

        if merge_keys:
            _check_merge_preserves_right_values(step, datasets, outputs[step["outputs"][0]])

        new_macro_vars = scope.get("new_macro_vars", {})
        if not isinstance(new_macro_vars, dict):
            raise StepExecutionError(f"{step['id']}: 'new_macro_vars' must be a dict.")

        # Only the declared outputs leave the step.
        return {
            "macro_vars": dict(new_macro_vars),
            # Plain DataFrames, so the case-insensitive lookups stay inside the step.
            "datasets": {name: pd.DataFrame(outputs[name]) for name in step.get("outputs", [])},
        }


# -- Generate, review, then run (#73) ---------------------------------------
#
# Same flow as Program 1: generate_step_code() saves one file per step without
# running anything, a person reads the files, and run_saved_steps() runs those
# exact files. A later run reuses the files and makes no Gemini calls.


def _signature(name, code):
    """Signature of the function `name` in macro code, read without running it."""
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            signature = f"{name}({ast.unparse(node.args)})"
            return f"{signature} -> {ast.unparse(node.returns)}" if node.returns else signature
    return None


def _code_problem(code):
    """Why saved code would be rejected, or None. Compiles only; nothing runs."""
    if not isinstance(code, str) or not code.strip():
        return "the translator returned no Python code."
    try:
        compile(code, "step.py", "exec")
    except SyntaxError as error:
        line = f"\nRejected source line: {error.text.strip()}" if error.text and error.text.strip() else ""
        offset = error.offset or 0
        if (error.msg == "unexpected character after line continuation character" and error.text and offset >= 2
                and error.text[offset - 2:offset] in (r"\n", r"\r")):
            line += ("\nA literal newline escape occurs between Python statements. Return physical line breaks "
                     "in the decoded python_code. Preserve legitimate escapes inside Python strings.")
        return f"generated code is not valid Python: {error}{line}"
    return None


def request_step_candidate(translator, step, signatures, history, *, feedback=None, execution_id=None,
                           previous_candidate_id=None, macro_candidates=None, triggering_caller=None,
                           validation_trigger=None, check_request_budget=None, candidate_check=None,
                           max_attempts=3, retry_delay_seconds=2.0):
    """Record one candidate request. Transport retries do not create extra candidates."""
    step_id = step["id"]
    request_id = None
    repair = {}
    if feedback is not None:
        prior = history.pointer["candidates"].get(step_id)
        if previous_candidate_id is None and prior:
            previous_candidate_id = prior["candidate_id"]
        repair = {
            "type": "repair_request", "step_ids": [step_id], "feedback": feedback,
            "previous_candidate_id": previous_candidate_id,
        }
        if execution_id is not None:
            repair["execution_id"] = execution_id
        if macro_candidates:
            repair["macro_candidates"] = macro_candidates
        if triggering_caller is not None:
            repair["triggering_caller"] = triggering_caller
        if validation_trigger is not None:
            repair["validation_trigger"] = validation_trigger
    if check_request_budget is not None:
        try:
            check_request_budget()
        except RequestNotDispatched as error:
            history.record({**repair, "type": "request_rejected", "step_id": step_id,
                            "request_number": 1, "error": error_details(error)})
            raise
    if repair:
        request_id = history.record(repair)
    requests = 0

    def request():
        nonlocal requests
        requests += 1
        extra = {"feedback": feedback} if feedback is not None else {}
        try:
            if step["kind"] == "macro":
                return translator.translate_macro_definition(step, macro_name(step), **extra)
            return translator.translate_step(step, dict(step.get("macro_vars", {})), dict(signatures), **extra)
        except Exception as error:
            try:
                kind = "request_rejected" if isinstance(error, RequestNotDispatched) else "request_error"
                history.record({"type": kind, "step_id": step_id,
                                "repair_request_id": request_id, "request_number": requests,
                                "error": error_details(error)})
            except Exception as storage_error:
                raise HistoryStorageError(str(storage_error)) from storage_error
            raise

    code, _ = retry_call(request, max_attempts=max_attempts, delay_seconds=retry_delay_seconds)
    candidate_id = None
    if isinstance(code, str):
        # A repair after a non-string response is not a first-generation success.
        origin = "generated" if request_id is None else "repair"
        candidate_id = history.candidate(
            step, code, origin=origin, previous_candidate_id=previous_candidate_id,
            repair_request_id=request_id, select=execution_id is None,
        )
    problem = _code_problem(code)
    if not problem and candidate_check is not None:
        problem = candidate_check(code, step)
    if not problem and step["kind"] == "macro" and _signature(macro_name(step), code) is None:
        problem = f"generated code must define a function named {macro_name(step)!r}."
    if problem:
        history.record({"type": "generation_error", "step_id": step_id,
                        "candidate_id": candidate_id, "repair_request_id": request_id,
                        "error": {"type": "ValueError", "message": problem}})
    return code, problem, candidate_id


def generate_step_code(
    translator,
    plan,
    code_dir,
    *,
    max_attempts=3,
    retry_delay_seconds=2.0,
    min_interval_seconds=0.0,
    max_syntax_attempts=3,
    program=None,
    check_request_budget=None,
    candidate_check=None,
):
    """Translate every step of a plan and save <step id>.py files. Runs no generated code.

    Returns {step id: path}. The directory must be new or empty, so versions
    are never mixed. min_interval_seconds waits between requests, for API plans
    with a per-minute limit (the Gemini free tier allows 15 requests a minute).
    """
    if type(max_syntax_attempts) is not int or not 1 <= max_syntax_attempts <= 3:
        raise ValueError("max_syntax_attempts must be an integer between 1 and 3.")
    if min_interval_seconds < 0:
        raise ValueError("min_interval_seconds cannot be negative.")
    code_dir = Path(code_dir)
    if code_dir.exists() and any(code_dir.iterdir()):
        raise FileExistsError(
            f"Code directory is not empty: {code_dir}. Use a new directory."
        )
    code_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"repair_history": True}
    if program is not None:
        metadata["program"] = program
    if isinstance(getattr(translator, "model_name", None), str):
        metadata["model_name"] = translator.model_name
    history = CandidateHistory(code_dir, metadata=metadata, new=True)

    signatures = {}
    files = {}
    first_request = True
    for step in plan:
        if step.get("action") != "translate":
            continue

        if min_interval_seconds and not first_request:
            time.sleep(min_interval_seconds)
        first_request = False

        name = macro_name(step) if step["kind"] == "macro" else None

        feedback = None
        for syntax_attempt in range(1, max_syntax_attempts + 1):
            code, problem, candidate_id = request_step_candidate(
                translator, step, signatures, history, feedback=feedback,
                max_attempts=max_attempts, retry_delay_seconds=retry_delay_seconds,
                check_request_budget=check_request_budget, candidate_check=candidate_check,
            )
            if problem is None:
                break
            # A syntactically valid answer missing its macro has always stopped generation.
            missing_macro = name and _code_problem(code) is None and _signature(name, code) is None
            if syntax_attempt == max_syntax_attempts or missing_macro:
                raise ValueError(f"{step['id']}: {problem}")
            # At temperature 0 the same request gives the same answer, so say what was wrong.
            rejection = (f"Candidate {candidate_id} rejected: {problem}\n"
                         "Make the smallest correction and preserve SAS logic and output columns.")
            feedback = f"{feedback}\n{rejection}" if feedback else rejection

        if step["kind"] == "macro":
            signatures[name] = _signature(name, code)

        path = code_dir / f"{step['id']}.py"
        path.write_bytes(code.encode("utf-8"))
        files[step["id"]] = path

    return files


class SavedStepCode:
    """Translator stand-in that reads saved files, so no Gemini call is made."""

    def __init__(self, code_dir):
        self.code_dir = Path(code_dir)
        self.snapshot = {}
        if not self.code_dir.is_dir():
            raise FileNotFoundError(f"Code directory not found: {self.code_dir}")

    def check(self, plan):
        """Raise before anything runs if any translated step has no saved file."""
        missing = [
            step["id"] for step in plan
            if step.get("action") == "translate" and not (self.code_dir / f"{step['id']}.py").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing saved code for steps: {missing}")

    def _read(self, step):
        if step["id"] in self.snapshot:
            return self.snapshot[step["id"]]
        return (self.code_dir / f"{step['id']}.py").read_bytes().decode("utf-8")

    def freeze(self, plan):
        self.check(plan)
        self.snapshot = {step["id"]: self._read(step) for step in plan if step["action"] == "translate"}

    def translate_macro_definition(self, step, macro_name):
        return self._read(step)

    def translate_step(self, step, macro_vars, macros):
        return self._read(step)


def _start_execution(plan, saved, history):
    execution_id = uuid4().hex
    candidates = {
        step["id"]: history.candidate(step, saved.snapshot[step["id"]], origin="reviewed_file", reuse=True)
        for step in plan if step["action"] == "translate"
    }
    history.record({"type": "execution_started", "execution_id": execution_id,
                    "candidates": candidates, "execution_plan": plan,
                    "review_status": "caller_supplied_reviewed_code"})
    return execution_id, candidates


def run_saved_steps(
    plan,
    code_dir,
    *,
    reviewed,
    initial_macro_vars=None,
    initial_datasets=None,
):
    """Run a plan from saved code files. `reviewed` must be True: read the files first.

    Generated code runs with full access to this computer, as in Program 1.
    """
    if reviewed is not True:
        raise StepExecutionError(
            "Saved code has not been marked as reviewed. Read the files in "
            f"{code_dir} first, then pass reviewed=True."
        )
    saved = SavedStepCode(code_dir)
    saved.freeze(plan)
    runner = StepRunner(saved, lambda step, code: True, max_attempts=1)
    inputs = dict(initial_macro_vars=initial_macro_vars, initial_datasets=initial_datasets)
    if not (Path(code_dir) / "translation_history.json").exists():
        return run_step_plan(plan, runner, **inputs)

    history = CandidateHistory(code_dir)
    execution_id, candidates = _start_execution(plan, saved, history)
    active = None
    failure_status = "failed"

    def execute(step, macro_vars, datasets):
        nonlocal active, failure_status
        active = step
        try:
            return runner(step, macro_vars, datasets)
        except Exception as error:
            failure_status = "failed" if isinstance(error, StepExecutionError) else "blocked"
            raise

    def outcome(step, status="ok", error=None):
        nonlocal active
        active = None
        history.record({"type": "outcome", "execution_id": execution_id,
                        "candidate_id": candidates[step["id"]], "validation_status": "not_run",
                        "result": {"id": step["id"], "kind": step["kind"], "status": status, "error": error}})

    try:
        return run_step_plan(plan, execute, on_step_complete=outcome, **inputs)
    except Exception as error:
        if active is not None:
            outcome(active, failure_status, str(error))
        history.record({"type": "execution_error", "execution_id": execution_id, "error": error_details(error)})
        raise


def run_steps_report(
    plan,
    code_dir,
    *,
    reviewed,
    initial_macro_vars=None,
    initial_datasets=None,
):
    """Run saved code like run_saved_steps, but never stop at a failing step.

    run_step_plan raises at the first failure. This keeps going and returns what
    happened to every step, so a person (or a repair loop, #66) can see which step
    failed and why, and which later steps could not run because of it.

    Returns a dict:
      steps       one entry per step, in plan order:
                  {"id", "kind", "status", "error", "blocked_by"}
                  status is "ok", "skipped" (a context step), "failed" or "blocked".
                  error is the message of a failed or blocked step, else None.
                  blocked_by lists the steps (or macro variables) that stopped it.
      counts      how many steps have each status.
      datasets    every dataset produced, plus the ones passed in.
      macro_vars  every macro variable resolved, plus the ones passed in.

    `reviewed` must be True: read the files first. Generated code runs with full
    access to this computer.
    """
    if reviewed is not True:
        raise StepExecutionError(
            "Saved code has not been marked as reviewed. Read the files in "
            f"{code_dir} first, then pass reviewed=True."
        )
    saved = SavedStepCode(code_dir)
    saved.freeze(plan)
    history = CandidateHistory(code_dir) if (Path(code_dir) / "translation_history.json").exists() else None
    return _report_snapshot(plan, saved, history, initial_macro_vars, initial_datasets)


def _report_snapshot(plan, saved, history, initial_macro_vars, initial_datasets):
    candidates = {}
    if history:
        execution_id, candidates = _start_execution(plan, saved, history)
    runner = StepRunner(saved, lambda step, code: True, max_attempts=1)

    macro_vars = dict(initial_macro_vars or {})
    datasets = dict(initial_datasets or {})
    steps = []
    status_of = {}
    publishers = {}

    for step in plan:
        entry = {"id": step["id"], "kind": step["kind"], "status": None, "error": None, "blocked_by": []}
        steps.append(entry)

        # Resolve macro variables the way run_step_plan does.
        must_set, unresolved = [], []
        for name, value in step.get("macro_vars", {}).items():
            if isinstance(value, str):
                description = value.strip().lower()
                if description == "macro parameter":
                    continue
                if description.startswith("runtime ("):
                    if "set in this step" in description:
                        must_set.append(name)
                    elif name not in macro_vars:
                        unresolved.append(name)
                    continue
            macro_vars[name] = value

        if step.get("action") == "skip":
            entry["status"] = "skipped"
        else:
            blocked_by = [
                dependency for dependency in step.get("depends_on", [])
                if status_of.get(dependency) not in ("ok", "skipped")
            ]
            if blocked_by or unresolved:
                entry["status"] = "blocked"
                entry["blocked_by"] = blocked_by + [f"macro variable {name}" for name in unresolved]
                entry["error"] = "waiting for " + ", ".join(entry["blocked_by"])
            else:
                try:
                    result = runner.execute_step(step, dict(macro_vars), dict(datasets))
                    returned = result.get("macro_vars", {})
                    not_set = [name for name in must_set if name not in returned]
                    if not_set:
                        raise StepExecutionError(f"{step['id']}: runtime macro variables not set: {not_set}.")
                    if step.get("retained_columns"):
                        table = result["datasets"][step["outputs"][0]]
                        labels = _column_labels(table)
                        entry["absent_retained_columns"] = [col.upper() for col in step["retained_columns"]
                                                            if col.upper() not in labels]
                    datasets.update(result.get("datasets", {}))
                    publishers.update({name.upper(): step["id"] for name in result.get("datasets", {})})
                    macro_vars.update(returned)
                    entry["status"] = "ok"
                except StepExecutionError as error:
                    entry["status"] = "failed"
                    entry["error"] = f"{type(error).__name__}: {error}"
                    if error.analysis_column is not None:
                        var = error.analysis_column
                        for name in step.get("inputs", ()):
                            table = datasets.get(name)
                            if isinstance(table, pd.DataFrame):
                                producer = publishers.get(name.upper(), "staged input")
                                entry["error"] += (f"\nDeclared input {name} (producer: {producer}): "
                                                   f"{_analysis_shape(table, var)}.")
                    if error.repair_hint is not None:
                        entry["repair_hint"] = error.repair_hint
                except Exception as error:
                    entry["status"] = "blocked"
                    entry["error"] = f"{type(error).__name__}: {error}"
                    entry["blocked_by"] = ["step setup"]
        status_of[step["id"]] = entry["status"]
        if step["id"] in candidates:
            history.record({"type": "outcome", "candidate_id": candidates[step["id"]],
                            "execution_id": execution_id, "result": entry, "validation_status": "not_run"})

    counts = {status: sum(entry["status"] == status for entry in steps)
              for status in ("ok", "skipped", "failed", "blocked")}
    report = {"steps": steps, "counts": counts, "datasets": datasets, "macro_vars": macro_vars}
    if history:
        report["execution_id"] = execution_id
    return report
