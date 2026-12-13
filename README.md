# AI-Powered SAS Migration with Abt Global

Uses Gemini to turn SAS programs into Python, then checks that the Python gives the same results as SAS.

- **Partner:** Abt Global
- **Challenge Advisor:** Parker Malek, Oregon Health Authority
- **Program:** Break Through Tech AI Studio, Fall 2026

![Migration Studio home page](demo/screenshots/1-home.png)

## Project overview

**Objective:** move a SAS data pipeline to Python, prove that the results match, and explain how the pipeline works.

**Scope:** the CMS Overall Hospital Quality Star Rating package for July 2025. It has three SAS programs and a macro file that turn hospital quality measures into a 1 to 5 star rating.

**Goals:**
- Translate the SAS into Python with a large language model.
- Check every output against the SAS result.
- Find where results differ.
- Document each program's workflow.

**Why it matters:** many organizations still run their analysis in SAS, which is costly. Moving it to Python by hand takes a lot of translating, testing and documenting, and a small difference in how the two languages calculate can change a published rating. A tool that translates and checks the work could lower that effort for teams like our partner's, while keeping a person in charge of what runs.

## Project highlights

- **All 10 output tables match SAS** when the three programs run together on saved, reviewed translations.
- **Code that looks the same can give different answers.** SAS's clustering (PROC FASTCLUS) has no exact Python equivalent. Our hand-written version (`src/sas_procs.py`) matches all 2,891 SAS star ratings. scikit-learn's `KMeans` does not.
- **Small defaults matter.** SAS and numpy calculate percentiles differently, and SAS ignores upper and lower case in column names.
- **Gemini's code changes between runs,** so every run is checked against SAS and not assumed to be right.

## Data Exploration

**Source:** the public CMS [Overall Hospital Quality Star Rating SAS package](https://qualitynet.cms.gov/inpatient/public-reporting/overall-ratings/software), stored in `data/Project_1/`.

| File | Size | What is in it |
|---|---|---|
| Input (`alldata_2025jul`) | 4,566 rows, 93 columns | One row per hospital: an ID, 46 quality measure scores, and 46 sample size and survey columns |
| SAS results | 10 tables | The answer key, one or more tables from each program |
| SAS programs | 3 programs and 1 macro file | The code we translated |

The 46 measures fall into five groups. The weights are used for the final summary score.

| Group | Measures | Weight |
|---|---|---|
| Mortality | 7 | 22% |
| Safety of care | 8 | 22% |
| Readmission | 11 | 22% |
| Patient experience | 8 | 22% |
| Timely and effective care | 12 | 12% |

### Preparation and assumptions

The SAS programs prepare the data, and the Python follows the same rules:

- Measures reported by 100 hospitals or fewer are dropped. None were in this release.
- Missing scores stay missing. They are not filled in.
- Each measure is standardized to a mean of 0 and a standard deviation of 1.
- Measures where lower is better are flipped, so higher always means better.
- `PROVIDER_ID` is kept as text, so leading zeros are not lost.

For checking results:

- The `.sas7bdat` files are the ground truth. The output CSVs we were first given were rounded, so we replaced them with exact copies.
- Two numbers match when they differ by no more than `1e-12` plus `1e-9` times the SAS number.

### What the data showed

![Histogram of how many of the 46 measures each hospital reports](docs/images/measures-per-hospital.png)

**Hospitals report very different amounts of data.** The median hospital reports 29 of 46 measures, and about 43% of all scores are missing. This is why missing values have to be handled exactly as SAS handles them.

![Bar chart of hospitals by star rating](docs/images/star-ratings.png)

**More than a third of hospitals get no rating.** 1,675 of 4,566 do not have enough measure groups. Among rated hospitals, 3 stars is the most common.

Redraw the charts with `python notebooks/readme_charts.py` (needs `pip install matplotlib`).

## Model Development

1. **Read the SAS:** split each program into small steps and record each step's inputs and outputs in a manifest (`manifests/`).
2. **Translate:** Gemini turns the steps into Python. A person reads the code before it runs.
3. **Run:** the steps run in dependency order, and results pass from one program to the next.
4. **Check:** compare every output table with the SAS result, row by row and column by column.
5. **Fix:** when a step fails, Gemini can be asked for a new version, with limits on the number of tries.
6. **Explain:** workflow docs are generated from the manifests, and a demo app shows the SAS, the Python and the results.

We did not train a model. We used a pre-trained one (`gemini-3.5-flash-lite`) and put the effort into the prompts, the checks and the retries.

### Why these methods and tools

| Choice | Reason |
|---|---|
| Rule-based SAS parser | Splits the programs the same way every time, with no model guessing |
| Small steps | Each one is easier to review, check and retry |
| Gemini | Writes code from SAS text, and has a free tier we could run on |
| pandas and numpy | The common Python tools for table work |
| Our own clustering and percentile functions | The library versions do not match SAS |
| Comparing every value with SAS | Row counts and averages alone can hide a wrong hospital |
| Human review before running | Generated code can access your computer |
| Streamlit | A quick way to build a demo in Python |

### Folders

| Folder | What is in it |
|---|---|
| `src/` | The Python code: reader, translator, runner, validator |
| `data/` | The CMS input data, SAS programs and SAS results |
| `manifests/` | The SAS programs split into steps (JSON) |
| `config/` | Which measures belong to each group |
| `demo/` | The Migration Studio app, its screenshots and walkthrough |
| `docs/` | Guides for each part, and the README charts |
| `tests/` | Tests, and the saved Gemini translations they use |
| `notebooks/` | Scripts that draw the README charts and the `KMeans` comparison |
| `docker/` | The sandbox for running generated code during measurements |
| `output/` | Where runs write their files. Not saved in Git |

### Code highlights

| File | What it does |
|---|---|
| `src/sas_reader/` | Splits the SAS programs into steps and writes the manifests |
| `src/translator.py` | Sends each step to Gemini and gets Python back |
| `src/step_runner.py` | Runs translated steps and keeps tables and macro variables between them |
| `src/orchestrate.py` | Orders the steps and runs them by their dependencies |
| `src/run_pipeline.py` | `run_pipeline()` runs all three programs and hands results forward |
| `src/validate.py` | `compare_detailed()` compares one table with SAS, column by column |
| `src/validation_report.py` | Checks all 10 outputs and writes one report |
| `src/sas_procs.py` | `fastclus()` and `percentile()` behave like the SAS procedures |
| `src/step_repair.py` | Asks Gemini again for a step that failed |
| `src/baseline/` | Hand-written Python for all three programs, used as a comparison |
| `demo/migration_studio.py` | The demo app |

## Results and Key Findings

A full run on the saved, reviewed translations:

| Program | Output table | Rows | Result | Largest difference |
|---|---|---|---|---|
| 0 | `LESS100_MEASURE` | 0 | Match | none (columns only) |
| 0 | `MEASURE_AVERAGE_STDDEV_2025JUL` | 5 | Match | `1.1e-13` |
| 0 | `STD_DATA_2025JUL_ANALYSIS` | 4,566 | Match | `1.6e-13` |
| 1 | `OUTCOME_MORTALITY` | 4,566 | Match | `3.2e-14` |
| 1 | `OUTCOME_SAFETY` | 4,566 | Match | `4.0e-14` |
| 1 | `OUTCOME_READMISSION` | 4,566 | Match | `1.8e-13` |
| 1 | `PTEXP` | 4,566 | Match | `2.7e-15` |
| 1 | `PROCESS` | 4,566 | Match | `2.8e-14` |
| 2 | `STAR_2025JUL` | 4,566 | Match | `1.8e-13` |
| 2 | `NATIONAL_AVERAGE_2025JUL` | 1 | Match | `1.7e-14` |

### Compared with a standard library

Star ratings that differ from SAS, out of 2,891 rated hospitals:

| Clustering method | Hospitals that differ |
|---|---|
| Our `fastclus` | 0 |
| scikit-learn `KMeans`, given SAS's starting points | 2 |
| scikit-learn `KMeans`, random starting points (30 seeds) | 18 to 437 |

The scikit-learn rows come from `python notebooks/kmeans_comparison.py` (needs `pip install scikit-learn`).

### Live Gemini runs

- **Program 1:** 5 real runs matched SAS on all 5 tables. The largest difference was `1.24e-14`.
- **Program 0:** one real run matched. All 33 steps ran and all 3 outputs matched SAS. It is saved as a test (`tests/fixtures/program0_generated/`).
- **Program 2:** one real run matched. All 31 steps ran and both outputs matched SAS. It started from the SAS outputs of Programs 0 and 1, not from AI outputs. It is saved as a test (`tests/fixtures/program2_generated/`). In five later measured runs, 3 passed.

Gemini's output changes between runs, so Programs 0 and 2 are not stable yet. See `docs/step_runner.md`.

## The demo: Migration Studio

A Streamlit web app that walks through the whole migration in the browser. It reads saved results, so nothing is re-run while you click around. Start it with the command under [Run](#run), and see the [demo walkthrough](demo/walkthrough.md) for screenshots of every page.

| Page | What you can do |
|---|---|
| Home | See the three programs and whether their outputs match SAS |
| See the code | Read each SAS step next to its Python, with an AI explanation and the number of fixes it needed |
| Check the results | See how each output table compares with SAS |
| View the reviewed runs | See how reliable Gemini was across the reviewed runs |
| Explore hospital ratings | Pick a hospital and see the scores behind its rating |

![The reviewed runs page, showing first-try success by program](demo/screenshots/4-reviewed-runs.png)

**What the reviewed runs show:** Programs 0 and 1 needed no fixes in their reviewed runs. Program 2 was harder. Across five runs, 77% to 88% of steps worked on the first try, each run needed 3 to 7 fixes, and 3 of the 5 runs passed. A single "all outputs match" result does not show this.

## What worked and what didn't

**What worked**

- **Small steps.** When something failed, we knew which step to look at and could retry only that one.
- **An exact answer key.** Comparing every value with SAS caught errors that looked right.
- **Hand-written baselines.** They showed whether a mismatch came from the translation or from the data.
- **Helper functions for SAS procedures.** Gemini calls them instead of guessing at the behavior.

**What didn't**

- **Rounded reference files.** Correct code failed until we switched to exact values.
- **Standard library clustering.** `KMeans` is a different algorithm from PROC FASTCLUS, so some stars changed.
- **Column name case.** SAS ignores it and pandas does not. We made the step runner ignore case too.
- **Getting it right the first time.** The first run of the saved Program 2 code ran only 6 of 31 steps. It took 11 rounds of retries with feedback, and about half of them came from case.

## Setup and Installation

You need Python 3.11 or newer.

```
git clone https://github.com/Break-Through-Tech/Consulting-1D-ai-powered-sas-migration.git
cd Consulting-1D-ai-powered-sas-migration
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

- Open `.env` and add your Gemini API key.
- Never commit `.env`.
- The data is already in this repo.

## Run

Run these from the main project folder.

- **Run the tests** (no key needed):
  ```
  python -m unittest discover tests
  ```
- **Check all 10 outputs against SAS** (no key needed):
  ```
  python -m src.validation_report --baseline
  ```
  This checks the hand-written Python. To check a pipeline run, give it the folder of CSVs instead, for example `python -m src.validation_report output/data`. Standalone Program 1 execution produces five tables. The full-chain runner produces all ten tables in its run-specific data directory. More details: `docs/validation_report.md`
- **Get code from Gemini** (uses your key):
  ```
  python -m src.program1_integration
  ```
- **Read that code** in `output/program1_reviewed_code/`. The next step runs it, and it can access your computer.
- **Program 0 with Gemini** (uses your key; about 3 minutes on the free tier):
  ```
  python -m src.generate_steps 0 --min-interval 5
  ```
  Read every file in `output/program0_generated_code/`, then run and check them:
  ```
  python -m src.run_program 0 --code-dir output/program0_generated_code --reviewed
  ```
  To try it without a key, run the saved examples: `python -m src.run_program 0 --code-dir tests/fixtures/program0_generated --reviewed` and `python -m src.run_program 2 --code-dir tests/fixtures/program2_generated --reviewed`. More details: `docs/step_runner.md`
- **Run all three programs together:**
  - Without a key, use the saved translations: follow [Option 1 in the orchestration guide](docs/orchestration.md#option-1-run-saved-translations-without-a-gemini-api-key).
  - With your own Gemini code for all three programs, once you have read it (it looks in `output/`):
    ```
    python -m src.run_pipeline --reviewed
    ```

- **Run the demo:**
  ```
  python -m streamlit run demo/migration_studio.py
  ```
  See the [demo walkthrough](demo/walkthrough.md) for screenshots of each page.

## Good to know

- `data/Project_1/SAS Output CSV/` holds exact copies of the SAS results.
- The original rounded CSVs are in `data/Project_1/archive/`.
- If a check fails, look at the failing rows. Don't raise the tolerance.
- More details: `docs/program1_integration.md`

## Next steps

- Try the pipeline on more SAS programs.
- Make translation more reliable, with better retries and more edge-case tests.
- Make the demo easier to explore and review.

## Docs

- `docs/orchestration.md`: full-chain execution, data handoffs, safeguards, reproducibility, and dependency tracing.
- `docs/DOCUMENTATION_sas_reader.md`: how the SAS is split into steps (the manifests).
- `docs/program1_integration.md`: Program 1 generate, review, run, and the feedback loop.
- `docs/step_runner.md`: Programs 0 and 2, the translator, and how to run them.
- `docs/validation_report.md`: checking the 10 outputs against SAS.
- `docs/migration_results.md`: how to regenerate the demo's benchmark JSON.
- `docs/translation_history.md`: the saved record of translation attempts (Program 1).
- `docs/workflow/program0.md`, `program1.md`, `program2.md`: what each SAS program does, step by step. Generated from the manifests: `python -m src.generate_docs`.

## Team

| Name | GitHub | Worked on |
|---|---|---|
| Miguel Garcia | @miguelagarcia-dev | SAS parser, step translator and runner |
| George Pulickan | @George-Pulickan | Algorithms and baselines |
| Lizzette Rivera | @lizzette20 | Pipeline orchestration |
| Shane Salvador | @devxshane | Feedback loop and evaluation |
| Pawanjit Birdi | @pb125-sy | Demo and documentation |
| Hao Li | @becomingWise | Validator |
| Amanda Tsai | @amytxc | Translator |

### What everyone worked on

#### Miguel Garcia

- **SAS parser:** wrote code that reads the SAS files as text, splits them into single steps (data steps, procedures and macros), and records which tables each step reads and writes. It follows fixed rules, with no AI.
- **Translating and running Programs 0 and 2:** sends one step at a time to Gemini, turns SAS macros into reusable Python functions, and passes tables and variables to the next step. Nothing runs until a person approves it.
- **Matching SAS habits:** made column names ignore upper and lower case, as SAS does.
- **Documentation and coordination:** wrote a generator that builds each program's workflow guide from the parsed steps, and managed issues and reviews.

#### George Pulickan

- **Answer key:** rewrote all three SAS programs in Python by hand, to compare the AI translations against.
- **SAS clustering:** rebuilt PROC FASTCLUS, which groups hospital scores into the five star levels. It matches all 2,891 SAS ratings.
- **SAS percentiles:** rebuilt the SAS percentile rule, which gives different cut points from the numpy default.

#### Lizzette Rivera

- **Orchestrator:** built the controller that decides which step runs next, checks that its inputs exist, and holds back steps that depend on a failed one.
- **Full pipeline:** chained the three programs so each one uses the Python results of the one before, not the SAS results. All 10 outputs match.
- **Reliability:** added retries with growing wait times for temporary API errors, and made the validator and translator handle bad input such as duplicate hospital IDs.
- **Finding errors:** built tools that compare one hospital with SAS at seven checkpoints and point to the steps that could be wrong.
- **Demo and reviews:** built most of Migration Studio, wrote the orchestration guide, and reviewed teammates' pull requests.

#### Shane Salvador

- **Feedback loop:** when results do not match SAS, the old code and the differences go back to Gemini for a fix, with a limit of three attempts.
- **Repairs and history:** added repairs for steps that crash in Programs 0 and 2, and a log of every version of the code that Gemini wrote.
- **Sandbox:** set up a Docker container with no network and a read-only file system for running generated code during measurements.
- **Measurements:** recorded how often translations worked and how many fixes they needed. The demo charts these.

#### Pawanjit Birdi

- **First demo:** built the team's first Streamlit app, for Program 1, showing the SAS next to the Python, the validation results and an AI analysis. Then reworked the layout and colors so the code was easier to read.
- **Final demo:** owned the demo and built the latest version of Migration Studio.
- **Reviewed runs page:** built a page that shows first-try success, pass rate, fix attempts and the largest difference for each program, with three bar charts. A menu switches between the five Program 2 runs and their average.
- **Real measurements:** connected the app to the saved run results, so the charts and numbers come from the team's reviewed runs.
- **Code page:** added an AI explanation of each SAS step, with a clear message when there is no API key, and the number of fixes each step needed.
- **Cleanup:** made one final app and moved the first one to `demo/old_demo/`.

#### Hao Li

- **Validator:** built the checker that matches rows by hospital ID, compares every value with SAS, and handles SAS habits such as blank meaning missing.
- **Report:** built one pass or fail report for all 10 outputs, with the size of the differences in each column.
- **Accurate answer key:** replaced the rounded result files with exact copies and set how close two numbers must be to match.
- **Setup and safety:** fixed the project setup and kept API key files out of Git.
- **Program 2 and reviews:** got Gemini's Program 2 code to match SAS, and tested and reviewed teammates' pull requests.

#### Amanda Tsai

- **First translator:** built the connection to Gemini that turns Program 1 into Python, which later translation work builds on.
- **Prompts:** wrote instructions that spell out how SAS behaves, such as skipping missing values in sums and keeping leading zeros in hospital IDs.
- **Structured replies:** made Gemini answer in a fixed format that the code checks before using it.

AI Studio Coach: Ananya Devarakonda.

## License

[MIT](LICENSE). This covers our code and docs. The CMS data and SAS programs in `data/` come from CMS and keep their own terms.
