# Demo walkthrough

A short path through the Migration Studio for the final presentation, about 2 minutes.

## Before you start

1. Make a saved run (no key needed). See [Running locally](README_migration_studio.md#running-locally).
2. Start the app from the project folder:

       python -m streamlit run demo/migration_studio.py --server.port 8519

3. Optional: add `GEMINI_API_KEY` to `.env` for the AI overview on "See the code". Without it, that box asks for a key.

## 1. Home: what we migrated

Three SAS programs run in order, and all 10 output tables match SAS.

![Home page](screenshots/1-home.png)

## 2. See the code: SAS next to Python

Click **Open Program 1**, then pick the `grp_score` macro. This is the shared scoring calculation, with the SAS on the left and the Python on the right.

![SAS and Python side by side](screenshots/2-code.png)

## 3. Check the results: how we know it is right

Each Python table is compared with the SAS table. The largest differences are around `1e-13`, which is rounding noise.

![Validation results for the 10 tables](screenshots/3-results.png)

## 4. View the reviewed runs: how reliable Gemini was

Programs 0 and 1 had one final run each. Program 2 had five: 3 passed and 2 did not. Use the Program 2 menu to show a single run.

![First try success rate by program](screenshots/4-reviewed-runs.png)

## 5. Explore hospital ratings: what it means for one hospital

Hospital `010001` gets 4 of 5 stars. The chart shows the five quality scores behind it.

![Rating and quality scores for hospital 010001](screenshots/5-hospital.png)
