# Programs 0 and 2: step translation and the step runner

How Gemini translates the `step` manifests of Programs 0 and 2, and how that code is run and checked. Program 1 has its own path (`docs/program1_integration.md`).

Where things are: `src/translator.py` (prompts and the two translation methods), `src/step_runner.py` (the runner), `src/generate_steps.py` and `src/run_program.py` (commands), `src/validation_report.py` (the check).

## The flow

```
python -m src.generate_steps 0 --min-interval 5     writes one <step id>.py per step. Needs GEMINI_API_KEY in .env
(read every file: it runs with full access to this computer)
python -m src.run_program 0 --code-dir output/program0_generated_code --reviewed
```

1. **Generate.** `generate_step_code` asks Gemini for each step in manifest order and saves `<step id>.py`. It checks that each file is valid Python (it only compiles it, nothing runs). If it is not, it asks again and quotes the error. Temporary API errors are retried.
2. **Review.** A person reads every file. `--reviewed` (or `reviewed=True`) says that you did. Nothing runs without it.
3. **Run.** `run_steps_report` runs the saved files in order and returns what happened to every step. It never calls Gemini, so a second run costs nothing.
4. **Check.** `src/run_program.py` passes the tables to `validation_report` and prints the result. Exit code 0 means every step ran and every output of that program matches SAS.

`--min-interval 5` sets the minimum time between generation requests. The [measurement path](migration_results.md#5-collecting-programs-0-and-2) also enforces a request budget.

### Optional runtime repair

After reviewing the generated files, add `--repair` to the run command to enable
Gemini repair for that working directory. This applies to Programs 0 and 2.

```sh
python -m src.run_program 0 --code-dir output/program0_generated_code --reviewed --repair
```

Only failed steps receive a new request, with the error and previous code.
For a caller, the feedback also includes its directly required macro source and
the saved macro candidate ID.
Review each replacement before approving it. Approved replacements update the
working files and the plan runs again from its original inputs. Blocked steps
reuse their code after their dependencies recover. Missing input tables and
runner setup errors are recorded as blocked. Each step has at most two
fix requests after initial generation, including syntax fixes already in its
history. Transient request retries are counted separately. This host command repairs runtime failures. [Measured Program 2 runs](migration_results.md#5-collecting-programs-0-and-2) can also repair specific SAS comparison failures after review.

For older reviewed files or fixtures with no history, repair starts a working
copy under `output/step_repairs/` and prints its path. First-generation success
is unknown for imported files. Fix counts start at import. Reuse that working
copy to retain its remaining attempt budget. Replays without
`--repair` never request new code. Execution uses the existing host runner
with the current process's permissions, including during repair.

## What generated code can use

Each step's code runs in a fresh scope with:

| Name | What it is |
|---|---|
| `datasets` | The step's input datasets, as copies, keyed by the names in the manifest (`'WORK.ALL_DATA_2025JUL'`). Key lookups ignore case. |
| `macro_vars` | SAS macro variables as strings (`macro_vars['measure_in']`). |
| `pd`, `np`, `List` | pandas, numpy and typing's `List`. |
| `sas_procs` | `fastclus` and `univariate_percentiles` implement the supported PROC FASTCLUS and PROC UNIVARIATE options. `transpose_id(data, var, id_col, prefix)` transposes one unlabelled VAR with one ID and no BY, retaining missing VAR values and using formatted IDs in input order. |
| `expand_name_list(text, columns)` | Splits a SAS name list, expands ranges (`HAI_1-HAI_6`) and spells each name as the dataset's column is spelled. |
| `project_output_columns(frame: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame` | Returns a projected DataFrame in the requested SAS order and spelling. Pass the source frame first and the requested names second. Missing or ambiguous source columns raise errors. Use the returned frame directly. |
| macro functions | One Python function for each macro already defined (`keep_hos`, `report`, `kmeans`, ...). |

A step must assign:

- `outputs`: a dict with every output dataset listed for the step, as DataFrames. Only the declared outputs leave the step.
- `new_macro_vars`: a dict, only for steps that set macro variables (CALL SYMPUT, PROC SQL INTO). Every variable the manifest says the step sets must be in it.

A macro definition step must define one function named after the macro. A macro takes the DataFrames, name lists (whitespace-separated strings) and counts that the SAS macro call passes.

## SAS ignores case, pandas does not

- **Dataset names** ignore case (`SasNames`). `WORK.ALL_DATA_2025Jul` finds `WORK.ALL_DATA_2025JUL`.
- **Column names** ignore case when exactly one column matches (`SasFrame`): `df['measure_Name']` finds `measure_name`. This works for a single name, a list (`df[['A', 'B']]`), `sort_values(by=)`, `drop(columns=)`, mapping keys in `rename(columns=)`, `groupby(by)`, `dropna(subset=)`, `drop_duplicates(subset=)` and `merge(on=, left_on=, right_on=)`. In a merge, the right frame's column takes the left frame's spelling, as in SAS.
- **Not covered:** `'x' in df.columns` (so name lists go through `expand_name_list(text, df.columns)`, which returns the real spelling), `pd.merge(a, b, on=)` as a function, and the column picked after a groupby (`df.groupby('g')['V']`).

## Results of a run

`run_steps_report` returns, for every step, `{"id", "kind", "status", "error", "blocked_by"}`:

- `ok`: ran and returned what it promised.
- `failed`: the code raised, or did not return its outputs or macro variables. `error` has the reason.
- `blocked`: not run because a step it depends on did not finish, or a macro variable nobody set. `blocked_by` says which.
- `skipped`: a context step (setup, `%LET`, `%INCLUDE`), which is not translated.

It also returns `counts`, every `datasets` produced and every `macro_vars` resolved. `run_saved_steps` is the same flow, but stops at the first failure and raises.

## The translator

`GeminiSASTranslator` in `src/translator.py` has two sets of methods:

| Program | Methods | Used by |
|---|---|---|
| 1 | `translate_macro`, `translate_group_step`, `repair_program1` | `src/program1_integration.py` (`docs/program1_integration.md`) |
| 0 and 2 | `translate_macro_definition`, `translate_step` | `generate_step_code` in `src/step_runner.py` |

Both sets share `_generate_code`, which makes the request. The Program 1 methods were not changed for Programs 0 and 2.

The prompt constants in `src/translator.py` cover SAS semantics, naming and output shape, helper contracts, steps and macro definitions. Both step translation methods accept `feedback=` for a corrective request. Regenerate `manifests/*.json` with the parser when the SAS changes.

## Reviewed fixtures and full-chain replay

The checked-in Program 0 and 2 fixtures support offline execution and SAS comparison. A standalone `run_program 2` uses SAS-produced upstream inputs. `python -m src.run_pipeline --reviewed` executes all three reviewed code directories and passes the generated upstream outputs to Program 2. Review those files before running the command on the host.

See the [verification results](migration_results.md#verification) and the [final controlled Program 2 evaluation](migration_results.md#final-controlled-program-2-evaluation).
