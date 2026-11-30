# Demo measurements

Read [demo/results.json](../demo/results.json) for the Issue #44 charts. The file uses schema version 1. Each entry in `runs` is one observation. Use its `source` and `time_scope` to choose comparable runs.

The demo file contains saved live observations and offline benchmarks. Reading it requires neither Docker nor a Gemini API key. Live measurements were tested using Windows PowerShell, Ubuntu WSL, and Docker.

## Verification

| Check | Result |
| --- | --- |
| Latest local full suite | 729 discovered, 727 passed, 2 skipped, zero failures or errors |
| Docker-dependent tests | All seven passed within the full-suite run |
| Reviewed SAS comparisons | Program 0: 3/3 PASS. Program 2: 2/2 PASS. Full chain: 10/10 PASS. |
| Program 1 | Existing behavior preserved |

Both skips require the unavailable historical pipeline run at `output/chain_runs/20261120T224507Z_6ed62743`.

## Final controlled Program 2 evaluation

The final controlled evaluation accepted **3/5 Program 2 runs (60%)**. Each accepted run completed all 31 steps and independently passed both `STAR_2025JUL` and `NATIONAL_AVERAGE_2025JUL`.

| Slots | Outcome |
| --- | --- |
| 1, 2 and 5 | PASS |
| 3 | REVIEW_REQUIRED |
| 4 | FAIL |

All five attempts count in the denominator. They used one frozen configuration. The manifest, Docker proof and per-slot evidence are retained locally.

## Chart fields

| Run fields | How to use them |
| --- | --- |
| `id`, `source`, `programs`, `implementation` | Identify the observation and its scope. |
| `configuration` | Recorded model name, prompt version, column context, repair loop and FASTCLUS helper settings. Some fixture chains also have `model_name_by_program`. |
| `status`, `elapsed_seconds`, `time_scope`, `cost_usd` | Show the terminal result, time in seconds and attributable cost. Live billed cost is unknown. |
| `first_try_passed`, `first_try_measured`, `first_try_success_rate` | The denominator counts steps with known first-attempt outcomes. The rate ranges from 0 to 1 and is null for an empty denominator. |
| `steps[]` | Each row gives `id`, `status`, `first_try_success` and `fix_attempts`, plus `program` for multi-program runs. The handwritten baseline has no translation steps. |
| `outputs` | Keyed by SAS table name. Each entry gives `program`, `status` and `largest_difference`. `NOT_CHECKED` means no valid SAS comparison was available. |

Display JSON `null` as unknown, while `0` indicates a recorded measurement of zero. For Program 1, a first-try success requires a passing validation for the original group candidate or successful execution of the original macro. Programs 0 and 2 report step execution and SAS table correctness separately.

The exporter counts one fix per targeted step for each logical repair request. A dispatched repair still counts if it fails or its replacement is declined. A recorded rejection before the first POST adds zero fixes. If the cap stops a retry after dispatch, the original repair still counts once. Older histories retain their recorded counts unless they explicitly show the repair was stopped before dispatch.

Keep `historical_observations` separate from individual runs. The README documents five historical Program 1 runs that passed all five outputs. Their total attempt count is unknown (`gemini_runs: null`), and their first-attempt outcomes are unavailable. Exclude that summary from the new live run's first-try rate.

## Reproducing measurements

### 1. Prerequisites

The Windows measurement commands use Python 3.11, the project dependencies and Ubuntu WSL. The Ubuntu distribution needs access to the Windows temporary directory and the Docker socket at `/var/run/docker.sock`.

Use the installed validator image. If it is missing, build it from the repository root in Ubuntu WSL.

```bash
docker --host unix:///var/run/docker.sock build -t issue43-program1:local - < docker/validation.Dockerfile
```

Run the full suite from the worktree in PowerShell. Require a successful exit and review any skips before starting a measurement.

```powershell
$env:ISSUE43_TEST_DOCKER = '1'
python -B -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Full test suite failed' }
```

### 2. Running Program 1

For a new paid or quota-consuming run, supply `GEMINI_API_KEY` privately in a dedicated PowerShell session. Use a temporary process environment variable and keep the key out of repository files and command history.

```powershell
$env:PYTHON_DOTENV_DISABLED = '1'
$env:GOOGLE_GENAI_HTTP_CLIENT = 'httpx'
$run = "output/program1_feedback/measured-$([guid]::NewGuid())"
try {
    python -B -m src.measure_program1 --run-dir "$run"
} finally {
    Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue
}
```

Open every listed Python file, including repairs, before typing `RUN`. Any other answer ends the run with `REVIEW_REQUIRED`. The measured client allows at most 24 outbound generation POSTs across six initial translations, up to two batched repair rounds and application retries. SDK continuation and redirects are disabled. An incomplete response stops the run.

### 3. Inspecting and exporting results

From PowerShell, use the completed run directory as `$run`. Export to a **new file** in that directory to preserve the checked-in observation. This command joins the saved history and replays the two offline chains:

```powershell
$candidate = Join-Path $run 'consolidated-results.json'
if (Test-Path -LiteralPath $candidate) { throw 'Candidate export already exists' }
python -B -m src.migration_results --program1-run "$run" --replay-reviewed-fixtures --output "$candidate"
if ($LASTEXITCODE -ne 0) { throw 'Results export failed' }
```

Omit `--replay-reviewed-fixtures` for a live-only export. The exporter also accepts `--history PROGRAM STORE RUN_ID` for an existing history store. Always specify `--output` when experimenting.

For a Program 1 feedback directory with linked #66 histories, `--program1-run`
also works without `measurement.json`. It counts repair targets across attempts
and uses the original candidates for first-try outcomes. Unmeasured timing and
cost remain null. Passing a linked attempt to `--history 1 STORE RUN_ID` reads
the same whole loop using history alone. Keep the attempt directories together.
An incomplete execution cannot inherit an earlier pass.

**Optional diagnostics:** See `measurement.json` in the run directory for detailed timing, API usage, and repair records. Keep it alongside the saved attempts. Generated code and raw history remain local.

### 4. Evidence interpretation and limitations

- The measured path runs approved Python in an isolated Docker container as a non-root user, with no external network, a read-only root filesystem and input mount, and bounded temporary storage. After successful container creation, the launcher calls `docker rm -f` in a `finally` block, including on validation errors. Docker failures stop the run. Candidate code shares a process with the worker and can read staged SAS references in Program 1. Review for hard-coded answers and verify saved CSVs independently when accepting a result.
- The parent checkpoints each request before dispatch. A reserved slot has unknown dispatch outcome. A completed slot means the SDK returned a response. Missing usage is null. A hard interruption can leave an INCOMPLETE checkpoint and partial history. Finalized exports keep the last completed validation alongside the terminal run status and attempted repairs.
- The translator source hash identifies the prompt version. Use the configuration and time scope to compare observations. Token usage does not establish billed cost.

### 5. Collecting Programs 0 and 2

Use the measured entry point for isolated execution. The ordinary step runner executes reviewed code on the host.

After reviewing the test results and approving the request budget, run the following from a dedicated PowerShell session. Program 0 uses the original input. Program 2 starts from the six SAS-produced upstream tables so it can be evaluated independently. Its two target SAS references stay on the host, as do Program 0's three references.

```powershell
$env:PYTHON_DOTENV_DISABLED = '1'
$env:GOOGLE_GENAI_HTTP_CLIENT = 'httpx'
$p0 = "output/step_measurements/p0-$([guid]::NewGuid())"
$p2 = "output/step_measurements/p2-$([guid]::NewGuid())"

function Invoke-StepMeasurement($program, $directory) {
    $secret = Read-Host 'Gemini API key' -AsSecureString
    try {
        $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
        python -B -m src.measure_steps $program --run-dir "$directory" --request-limit 50
        if ($LASTEXITCODE -ne 0) { throw "Run stopped. Inspect $directory before continuing." }
    } finally {
        Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue
        $secret.Dispose()
    }
}
Invoke-StepMeasurement 0 $p0
```

Each run requires a fresh directory. Gemini receives the SAS step and its translation context, including relevant dataset names, macro arguments and available column metadata. Target reference rows stay on the host. Runtime feedback can include generated source and error text containing input values. Review it before approving transmission, then review candidates separately before approving execution.

The measurement runner rejects provably invalid generated operations before execution review, including supported checks for FASTCLUS center keys, projection-helper inputs and NumPy operations. Runtime contract checks use the SAS schema to identify problems such as missing SORT or MERGE keys, missing KEEP columns and invalid subsetting outputs. The runner selects a repair target when evidence identifies the responsible step or linked macro. Ambiguous cases require the reviewer to select a target or stop the run. After approval, the plan replays from its original inputs with unchanged candidates for unaffected steps.

For measured Program 2 runs, a completed execution also has to pass both SAS comparisons. A failed comparison can trigger a reviewed repair when the responsible producer is demonstrated or identified by the reviewer from the affected dependency chain. Feedback uses structural diagnostics and omits reference cell values and provider IDs. The host compares both outputs again after replay. See [retry rules](validation_report.md#when-a-failure-triggers-a-retry).

The limit is 50 generation POSTs per invocation, including transport retries. Each step has three candidate slots shared by initial generation and repairs. The minimum pacing is five seconds between POST starts. Rejected candidates remain in history and use their allotted slots. SDK retries, redirects and automatic continuation are disabled. An incomplete response stops the run.

### 6. Inspect each run offline

In the same PowerShell session, check Program 0's request ledger, history and saved CSVs against SAS. A failed validation is a measured result. A run stopped before terminal validation retains its partial evidence for inspection. The verifier checks that execution-triggered repairs trace to the original snapshot. A retry can name a rejected intermediate candidate when its recorded rejection and preceding repair link establish the ancestry.

```powershell
python -B -m src.verify_step_measurement 0 "$p0"
if ($LASTEXITCODE -ne 0) { throw 'Review Program 0 evidence before continuing' }
```

After reviewing Program 0, collect and check Program 2:

```powershell
Invoke-StepMeasurement 2 $p2
python -B -m src.verify_step_measurement 2 "$p2"
if ($LASTEXITCODE -ne 0) { throw 'Review Program 2 evidence before exporting' }
```

Export both verified observations to a new file. The original Program 1 row, historical observations and replay timings carry forward unchanged.

```powershell
$candidate = "output/step_measurements/consolidated-$([guid]::NewGuid()).json"
python -B -m src.migration_results --append-to demo/results.json --step-run "$p0" --step-run "$p2" --output "$candidate"
if ($LASTEXITCODE -ne 0) { throw 'Candidate export failed' }
```

`measurement.json` records the configured interval and separates review time from active time, which includes pacing and retry waits. Per-request elapsed time in `requests.json` includes any pacing wait. The ledger preserves returned token usage. A reserved slot has unknown dispatch status. Missing usage and unverified billing remain unknown. Keep run directories local and review the candidate before replacing the demo file.
