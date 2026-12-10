# AI Migration Studio

AI Migration Studio is a Streamlit app built for our AI-powered SAS-to-Python migration project at Break Through Tech AI Studio.

Our project uses Gemini to help translate existing SAS programs that calculate hospital quality scores and star ratings. We then compare the Python results with the original SAS outputs to check whether the calculations were reproduced correctly.

The app brings the code, validation results, and hospital-level data together in one place so users can explore how the migration works.

## What you can explore

The app has five main pages. For a guided tour with screenshots, see the [demo walkthrough](walkthrough.md).

### 1. Home

An overview of the migration and how the three programs connect:

- **Program 0:** Prepares and standardizes hospital measurements.
- **Program 1:** Uses 46 measures to calculate scores across five quality areas.
- **Program 2:** Combines those scores to produce hospital star ratings.

The overview also shows the validation status of the selected saved run and provides shortcuts to explore the code, results, or individual hospitals.

### 2. See the code

Explore the original SAS code alongside its saved Python implementation.

Select a program and calculation to view:

- The original SAS instructions and their source location.
- The corresponding Python code, generated with AI assistance and reviewed by the team.
- The calculation's declared inputs, outputs, and dependencies.
- Its recorded execution status, when available.

This page shows how individual calculations were translated and how they fit into the larger pipeline.

### 3. Check the results

Review how the Python outputs compare with the original SAS results.

The migration produces ten output tables:

- **Program 0:** Three tables from data preparation and standardization.
- **Program 1:** Five quality-score tables.
- **Program 2:** Two tables containing star ratings and national averages.

The validation report shows which tables passed, failed, or were not checked.

You can also select an individual table to inspect its validation details, including numerical differences and mismatched values when those details are available.

Comparing intermediate results helps us identify differences that might not be visible in the final star ratings.

### 4. View the reviewed runs

Charts from `demo/results.json` for the final live Gemini runs: how many steps worked on the first try, the largest difference from SAS, and how many fixes were needed. Programs 0 and 1 have one run each, and Program 2 has five.

### 5. Explore hospital ratings

Choose an individual hospital using its six-digit ID to explore the results behind its star rating.

This page includes:

- The hospital's star rating and combined quality score.
- A chart showing its five quality scores.
- Measurements used to calculate each quality score.
- A breakdown of how the three programs contribute to the final result.
- Comparisons with the original SAS results, when reference data is available.

The five quality areas are Mortality, Safety, Readmission, Patient Experience, and Process.

## Hospital auditing and discrepancy tracing

We also built tools to investigate results at the individual hospital level.

The hospital audit follows a hospital through seven saved checkpoints: standardized data from Program 0, five quality-score outputs from Program 1, and the final rating from Program 2.

Each checkpoint can be compared with its SAS counterpart.

If a difference appears, the diagnostic tool identifies the earliest observed mismatch and uses the program dependencies to suggest calculations worth investigating.

For example, we tested the system by deliberately changing a saved mortality score for one hospital. The audit detected the difference, and dependency tracing suggested the mortality calculation and its shared scoring function as places to inspect.

These suggestions help narrow an investigation. They do not automatically prove the root cause.

## Running locally

Follow the setup instructions in the main project README first.

### 1. Generate a saved pipeline run

The `output/chain_runs/` directory is not tracked in Git, so a fresh clone will not have any saved pipeline results.

To generate a run without a Gemini API key, use the saved Python examples in `tests/fixtures/`. Inspect the Python files in all three directories before running them. The `--reviewed` flag confirms that the code has been reviewed.

Program 1 writes execution history beside its Python files. To keep the committed fixture unchanged, first copy it into `output/`:

    python -c "import shutil; shutil.copytree('tests/fixtures/program1_generated', 'output/studio_program1_code')"

If that copy already exists from an earlier run, you can reuse it after reviewing its Python files.

Run this command from the project root:

    python -m src.run_pipeline --program0-code tests/fixtures/program0_generated --program1-code output/studio_program1_code --program2-code tests/fixtures/program2_generated --reviewed

The pipeline saves its results and validation reports for the Migration Studio to display.

### 2. Start the app

On macOS or Linux:

    bash demo/run_migration_studio.sh

On Windows, with the project virtual environment activated:

    python -m streamlit run demo/migration_studio.py --server.port 8519

Then open:

http://localhost:8519

The launcher uses the project's `.venv/bin/python` by default. If that executable is unavailable, it falls back to `python3`.

You can specify an environment manually:

    PYTHON_BIN=.venv/bin/python bash demo/run_migration_studio.sh

The environment needs Streamlit, pandas, and Altair. Some features also depend on the packages used by the main repository.

## Project files and data

The app reads existing project files, including:

- `manifests/program0.json`
- `manifests/program1.json`
- `manifests/program2.json`
- `output/chain_runs/` for completed pipeline runs and validation reports

Select a saved run from the sidebar to view its results.

If no saved run is available, parts of the interface display illustrative preview data. Preview values are not actual validation results.

Hospital-level comparisons also require the project's audit modules and original SAS reference outputs.

## Notes

- The app is read-only and uses saved results.
- It does not generate new translations. With a Gemini key set up, the code page asks Gemini to explain the selected SAS.
- It does not rerun the pipeline, trigger the feedback loop, or modify project data.
- The hospital data shown is from the July 2025 reference dataset.
- The app is a project demonstration, not an official CMS hospital-rating service.
- It is separate from the team's existing `demo/old_demo/demo_app.py`.

## Project

Developed as part of Consulting 1D's AI-powered SAS migration project for Break Through Tech AI Studio.
