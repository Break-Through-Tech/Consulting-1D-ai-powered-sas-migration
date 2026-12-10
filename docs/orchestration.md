# Pipeline orchestration

The orchestrator connects Programs 0, 1, and 2 into a single
workflow using saved, reviewed Python translations. It manages
execution plans, dependencies, intermediate datasets, macro
variables, and validation against the original SAS results.

## Pipeline architecture

```mermaid
flowchart TD
    A[Original hospital data] --> B[Program 0]
    B -->|Standardized measurements| C[Program 1]
    B -->|Standardized data and measure lists| D[Program 2]
    C -->|Five quality group tables| D
    D --> E[Hospital star ratings and national averages]
    B --> F[Validation against SAS]
    C --> F
    D --> F
```

| Program | Responsibility | Validated outputs |
|---|---|---|
| Program 0 | Prepare and standardize hospital measurements | 3 |
| Program 1 | Calculate the five quality measure groups | 5 |
| Program 2 | Calculate hospital star ratings and national averages | 2 |
| Total | Complete pipeline | 10 |

Unlike standalone program execution, the full pipeline passes
Python-generated intermediate results between programs rather than
substituting SAS reference outputs.

## Manifest-driven execution

Execution plans are built from the manifests in `manifests/`.
The manifests describe processing steps, required inputs,
produced outputs, macros, and dependencies.

- Programs 0 and 2 use `build_step_plan()`.
- Program 1 uses `build_program1_plan()` and the measure group
  configuration in `config/measure_groups.json`.
- Execution runners use these plans to manage step dependencies
  and determine which steps are ready to execute.

See [SAS Reader documentation](DOCUMENTATION_sas_reader.md)
for more information about the manifests.

## Cross-program data handoffs

### Program 0 to Program 1

Program 0 starts with the original hospital input dataset.
Its generated `STD_DATA_2025JUL_ANALYSIS.csv` becomes the input
to Program 1.

### Program 0 and Program 1 to Program 2

Program 1 produces five quality group tables:

- Mortality
- Safety of care
- Readmission
- Patient experience
- Process of care

Program 2 receives these generated tables, the standardized
dataset from Program 0, and the required measure lists and counts.

Before execution, the pipeline checks that each group's
standardized measure columns match the measure list generated
by Program 0.

Provider IDs are loaded as strings and padded to six digits
when reading Program 1 outputs.

## Running the full pipeline

Follow the setup instructions in the main [README](../README.md).
Run the following commands from the repository root using
the project's configured Python environment.

Both execution options require the original hospital input
dataset and SAS reference outputs in their expected locations
under `data/Project_1/`.

### Option 1: Run saved translations without a Gemini API key

The repository includes saved Python translations for all three
programs in `tests/fixtures/`.

Review every Python file before execution. Copy the Program 1
fixture into a separate working directory to avoid modifying
the committed fixture during execution.

On macOS or Linux:

```bash
mkdir -p output
WORK_DIR=$(mktemp -d output/orchestration.XXXXXX)

cp -R tests/fixtures/program1_generated "$WORK_DIR/program1_code"

python -m src.run_pipeline \
    --program0-code tests/fixtures/program0_generated \
    --program1-code "$WORK_DIR/program1_code" \
    --program2-code tests/fixtures/program2_generated \
    --reviewed
```

The pipeline prints its validation results and the location
of the saved run.

### Option 2: Run newly generated translations

Generate and review Python code for all three programs using:

- [Step runner guide](step_runner.md)
- [Program 1 integration guide](program1_integration.md)

Once all three code directories have been reviewed:

```bash
python -m src.run_pipeline --reviewed
```

The default code directories are:

| Program | Directory |
|---|---|
| 0 | `output/program0_generated_code/` |
| 1 | `output/program1_reviewed_code/` |
| 2 | `output/program2_generated_code/` |

Use `--program0-code`, `--program1-code`, and
`--program2-code` to select different directories.

Use `--run-dir` to specify a new run directory.
The directory must not already exist.

### Execution safety

The full-chain runner executes previously generated Python
code and does not make Gemini API requests.

Generated Python runs through `exec()`, which is not a sandbox.
Review all generated files and execute them in an isolated
environment without accessible secrets or unrelated sensitive files.

The `--reviewed` flag confirms that the caller has inspected
the code. It does not perform the review itself.

## Execution safeguards and error handling

The pipeline checks that all required saved Python files exist
before execution.

Additional safeguards include:

- Checking required generated datasets and macro variables.
- Rejecting missing or ambiguous required outputs.
- Checking that required datasets are pandas DataFrames.
- Checking measure list consistency between programs.
- Recording failed and blocked execution steps.
- Stopping subsequent programs when a preceding program has
  failed or blocked execution steps.
- Checking generated source code for obvious references to
  SAS answer files or hand-written baselines.

The source-code check is an additional safeguard, not a
security boundary or proof of correctness.

The pipeline does not fall back to SAS reference outputs
when required generated intermediate results are missing.

A numerical validation mismatch is different from an execution
failure. Validation mismatches do not automatically stop downstream
execution, allowing discrepancies across the pipeline to be examined.

## Saved outputs

Each full pipeline run is saved in a unique directory under
`output/chain_runs/` by default.

| File or directory | Contents |
|---|---|
| `data/` | Generated output CSV files |
| `program0_steps.json` | Program 0 execution results |
| `program1_steps.json` | Program 1 execution results |
| `program2_steps.json` | Program 2 execution results |
| `validation/validation_report.json` | Machine-readable validation report |
| `validation/validation_report.txt` | Human-readable validation report |
| `handoff_summary.json` | Input provenance, code directories, data handoffs, macro variable names, and validation summary |

Incomplete runs may contain only the files produced before
execution stopped. Inspect the step reports and reported errors
to identify where execution failed.

The CLI returns exit code 0 when validation passes and 1 when
validation fails or a handled pipeline error prevents completion.

## Validation results

The full pipeline compares all ten generated output tables
against the original SAS reference results.

The full-chain fixture tests verify that all ten outputs
match SAS and that no execution steps fail or are blocked.

These results demonstrate reproducibility using saved,
reviewed translations. They do not guarantee that newly
generated Gemini translations will produce identical results.

See [validation report documentation](validation_report.md)
for comparison criteria and report interpretation.

## Dependency tracing

`src/dependency_trace.py` helps investigate validation discrepancies
using existing execution plans.

It identifies:

- The step that last produced a failing output.
- Direct dependencies and upstream candidate steps.
- Steps and outputs potentially affected downstream.
- The earliest program with an observed validation failure.

Replace `RUN_DIR` in the following example with the path
printed by the pipeline after execution:

```bash
python -m src.dependency_trace RUN_DIR/validation/validation_report.json
```

To save the diagnostic results:

```bash
python -m src.dependency_trace RUN_DIR/validation/validation_report.json \
    --out RUN_DIR/dependency_trace.json
```

Dependency tracing uses explicit dependencies and dataset
input/output relationships from the execution plans.

The earliest failing stage is the first observed discrepancy
among validated outputs, not necessarily the original cause.

The trace identifies possible contributing steps and downstream
effects. It does not establish causality or automatically repair code.

## Hospital-level diagnostics

Hospital-level auditing and discrepancy investigation complement
table-level validation and dependency tracing.

`src/hospital_audit.py` and `src/hospital_discrepancy.py`
support investigation of hospital-level results and discrepancies.

See the [Migration Studio guide](../demo/README_migration_studio.md)
for exploring saved pipeline results through the interactive demo.

## Implementation

| File | Responsibility |
|---|---|
| `src/orchestrate.py` | Manifest-driven execution planning |
| `src/run_pipeline.py` | Full-chain execution and cross-program handoffs |
| `src/step_runner.py` | Program 0 and Program 2 step execution |
| `src/program1_integration.py` | Program 1 generation, execution, and validation |
| `src/dependency_trace.py` | Upstream and downstream dependency tracing |
| `src/validation_report.py` | Validation across all ten output tables |
| `src/hospital_audit.py` | Hospital-level auditing |
| `src/hospital_discrepancy.py` | Hospital-level discrepancy investigation |

## Testing

Run the complete test suite:

```bash
python -m unittest discover tests
```

Relevant orchestration and diagnostic tests:

- `tests/test_orchestrate.py`
- `tests/test_step_orchestration.py`
- `tests/test_run_pipeline.py`
- `tests/test_full_chain_generated_fixture.py`
- `tests/test_exact_csv_pipeline.py`
- `tests/test_pipeline_retry.py`
- `tests/test_dependency_trace.py`
- `tests/test_hospital_audit.py`
- `tests/test_hospital_discrepancy.py`

To reproduce the full-chain fixture tests specifically:

```bash
python -m unittest discover \
    -s tests \
    -p "test_full_chain_generated_fixture.py" \
    -v
```

## Current limitations

- Full-chain execution uses previously generated and reviewed code.
- The full-chain runner does not automatically generate or repair
  translations.
- Program 1 has a separate optional validation feedback loop.
- Repeatability across newly generated translations remains
  an area for further testing.
- Dependency traces suggest possible causes rather than proving them.
- Generated Python execution is not inherently sandboxed.

See [Program 1 integration](program1_integration.md) and
[step runner documentation](step_runner.md) for individual
program workflows.
