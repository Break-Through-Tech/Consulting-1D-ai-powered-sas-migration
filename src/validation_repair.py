"""Local classification and producer selection for a completed Program 2 comparison."""
import json
import re

import pandas as pd


def comparison_summary(entry, actual, reference):
    """Return structural facts only. Unexpected labels and reference rows stay local."""
    result = entry["validation"]
    names = {str(c).strip().upper(): c for c in reference}
    observed = {str(c).strip().upper(): c for c in actual}
    common = [c for c in names if c in observed]
    categories = {}
    if not result["row_count_match"]:
        categories["row_count"] = True
    if result["missing_columns"]:
        categories["missing_columns"] = result["missing_columns"]
    if result["extra_columns"]:
        categories["extra_column_count"] = len(result["extra_columns"])
    if common != [c for c in observed if c in names]:
        categories["column_order"] = True
    casing = [c for c in common if names[c] != observed[c]]
    if casing:
        categories["column_spelling"] = casing
    types = {c: [str(actual[observed[c]].dtype), str(reference[names[c]].dtype)] for c in common
             if str(actual[observed[c]].dtype) != str(reference[names[c]].dtype)}
    if types:
        categories["dtype_observations"] = types
    for field in ("missing_ids", "extra_ids", "duplicate_python_ids", "duplicate_sas_ids"):
        if result[field]:
            categories[field + "_count"] = len(result[field])
    for field in ("blank_python_keys", "blank_sas_keys"):
        if result[field]:
            categories[field] = result[field]
    key = entry["key"]
    if key in common and not result["missing_ids"] and not result["extra_ids"]:
        if actual[observed[key]].astype(str).str.strip().tolist() != reference[names[key]].astype(str).str.strip().tolist():
            categories["keyed_row_order_observation"] = True
    elif key is None and len(actual) == len(reference) and len(common) == len(actual.columns) == len(reference.columns):
        # Without a key only a permutation of complete rows proves a positional difference.
        left = pd.util.hash_pandas_object(actual[[observed[c] for c in common]], index=False)
        right = pd.util.hash_pandas_object(reference[[names[c] for c in common]], index=False)
        if left.tolist() != right.tolist() and sorted(left) == sorted(right):
            categories["positional_row_order"] = True
    for col, mismatch in result["mismatches"].items():
        missing = mismatch["python_missing"] + mismatch["sas_missing"]
        if missing:
            categories.setdefault("missing_values", {})[col] = [mismatch["python_missing"], mismatch["sas_missing"]]
            if mismatch["python_missing"] and actual[observed[col]].isna().all():
                categories.setdefault("entirely_missing_columns", []).append(col)
        if mismatch["count"] > missing:
            kind = ("numeric_values" if col in result["column_stats"] else
                    "character_values" if col in entry["sas_text_columns"] else "incompatible_values")
            categories.setdefault(kind, {})[col] = mismatch["count"] - missing
    return {"rows_python_sas": [result["python_rows"], result["sas_rows"]],
            "expected_columns": list(reference.columns), "categories": categories}


def validation_target(report, steps, saved, candidates, fixes, limit, select):
    """Identify a witnessed contract violation or obtain an evidence-based local choice."""
    outcomes = {row["id"]: row for row in report["steps"]}
    # Invalid reference keys make a keyed comparison unsuitable for repair.
    if any(s["categories"].get(field) for s in report["comparison_failures"].values()
           for field in ("duplicate_sas_ids_count", "blank_sas_keys")):
        return None
    for output, summary in report["comparison_failures"].items():
        writers = [s["id"] for s in steps.values() if output in s.get("outputs", ())]
        if not writers:
            continue
        publisher = writers[-1]
        ancestors = {publisher}
        for step in reversed(list(steps.values())):
            if step["id"] in ancestors:
                ancestors.update(step.get("depends_on", ()))
        eligible = [s for s in steps if s in ancestors and s in saved.snapshot]
        # Trace a column automatically only across unqualified copies. Joins,
        # assignments, projections and macro calls need a local attribution review.
        # An ordering or macro dependency alone does not carry the measured table.
        # Resolve each input to its last writer, including in-place rewrites.
        dataset = output.upper()
        data_path = set()
        sas_name = r"[a-z_]\w*(?:\.[a-z_]\w*)?"
        for step in reversed(list(steps.values())):
            outputs = {name.upper() for name in step.get("outputs", ())}
            if dataset not in outputs:
                continue
            data_path.add(step["id"])
            copy = re.fullmatch(rf"\s*data\s+({sas_name})\s*;\s*set\s+({sas_name})\s*;\s*run\s*;\s*",
                                step["sas_code"], re.I | re.ASCII)
            if not copy or len(outputs) != 1 or len(step.get("inputs", ())) != 1:
                break
            source = step["inputs"][0].upper()
            if copy[1].upper() not in {dataset, dataset.removeprefix("WORK.")} or (
                    copy[2].upper() not in {source, source.removeprefix("WORK.")}):
                break
            dataset = source
        categories = summary["categories"]
        missing = set(categories.get("missing_columns", ()))
        missing.update(categories.get("entirely_missing_columns", ()))
        violations = {}
        for target in data_path.intersection(eligible):
            # Intersect worker observations with host-derived contract names and comparator facts.
            required = {c.upper() for c in steps[target].get("retained_columns", ())}
            absent = outcomes[target].get("absent_retained_columns", [])
            cols = sorted(required.intersection(absent, missing))
            if cols:
                violations[target] = cols
        if len(violations) == 1:
            target, cols = next(iter(violations.items()))
            reason = f"Producer omitted retained SAS ARRAY members {cols} also missing in {output}."
            mode = "contract"
        else:
            choices = {s: max(0, limit - fixes[s]) for s in eligible}
            if not any(choices.values()) or select is None:
                continue
            evidence = json.dumps(summary) + "\n" + "\n".join(
                f"{s} ({candidates[s]['candidate_id']})\n"
                f"Absent retained columns: {outcomes[s].get('absent_retained_columns', [])}\nSAS:\n{steps[s]['sas_code']}\nPython:\n{saved.snapshot[s]}"
                for s in eligible)
            decision = select(output, evidence, choices)
            if decision is None:
                return None
            target, reason = decision
            if target not in eligible or not isinstance(reason, str) or not reason.strip():
                raise ValueError("Validation repair requires an eligible producer and a local attribution rationale")
            mode = "reviewer"
        return {"output": output, "publisher": publisher, "target": target, "attribution": mode,
                "reason": reason, "comparison": summary, "candidate_id": candidates[target]["candidate_id"]}
    return None
