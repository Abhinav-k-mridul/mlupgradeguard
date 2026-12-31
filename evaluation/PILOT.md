# Step 7: pilot protocol

Fixed before any notebook is opened. Later changes go in the "Changes" table at the end, with a date and reason.

## Questions
1. Can the tool analyse real notebooks?
2. How many usable notebooks change silently after the upgrade?
3. How many have more than one materially changed stage?
4. How many causes are confirmed with the rules file as it is now?

Ten notebooks cannot give reliable percentages. This is a feasibility check and an early signal.

## Choosing notebooks
Sources, in this order. All are public Kaggle pages for tabular data:

| # | Dataset | Task |
|---|---|---|
| 1 | Titanic | classification |
| 2 | House Prices: Advanced Regression Techniques | regression |
| 3 | Telco Customer Churn | classification |
| 4 | Heart Failure Prediction (fedesoriano) | classification |
| 5 | Bike Sharing Demand | regression, has dates |

The first 20 Python notebooks of each source, sorted by most votes, are saved in `evaluation/pilot_links.csv`. Do not add, remove or reorder links.

- **Round 1:** go down each source's list in order until 2 notebooks are usable or 8 have been tried, then move to the next source.
- **Later rounds, only if fewer than 10 are usable:** return to source 1, continue where its list stopped, and take one more usable notebook from each source per round. The limit of 8 applies to round 1 only.
- **Stop** at 10 usable, 40 tried, or when all lists are finished.

**Skip without counting as tried.** Decide this by reading the code, before running it, and record the reason. Skip a notebook only if:
- it does not train a model
- it uses neither pandas nor scikit-learn
- it needs a GPU or deep learning
- its final predictions need any library other than NumPy, SciPy, pandas and scikit-learn (for example XGBoost, LightGBM, CatBoost or imbalanced-learn)
- the chosen model is not trained on this source's dataset (some notebooks list several datasets)
- it has no final predictions, as defined below
- it is a copy or near-copy of one already used

**Everything else counts as tried**, including notebooks that fail.

## Preparing a notebook
1. Read all of its code first. Do not run code that uses the internet, deletes files, or touches anything outside its folder.
2. Allowed edits, each one listed:
   - file paths
   - saving the final predictions to a file
   - removing or replacing code that does not affect the final predictions: plots, printing, installs, unused models, extra libraries
   - setting `random_state` where it is missing
   - using at most the first 20,000 rows
3. If it needs any other edit to run in old, record "fails in old". Do not repair it.
4. If the unmarked notebook takes over 10 minutes in old, record "too slow".
5. If it trains several models, use the one that makes the submission. With no submission, use the last model evaluated. Choose the model first, then apply the skip rules to it.
6. Run it twice in old. If the final predictions still differ with the seeds set, record TOOL with the reason "not repeatable".
7. If the published notebook stops with an error in new only in code that does not affect the final predictions, remove that code in the marked version. Take the outcome code from the tool and record the failing line in "problems". If the failing code affects the final predictions, record BREAK. Report separately how many published notebooks stopped this way. Code that does not affect the final predictions, such as an unused model or a plot, may be removed under rule 2 even if it already fails in old; this is not F-old. If it also stops in new, record it in "problems" as not caused by the upgrade, and count it separately.

## Marking stages
- One stage per operation that creates or changes data: load, parse dates, fill missing values, encode, scale, select features.
- A repeated operation on several columns is one stage.
- Split a scikit-learn Pipeline or ColumnTransformer into its steps where possible.
- Training and prediction are one stage. A grid search is one stage, including its final fit.
- **Check:** in old, the marked version must give the same final predictions as the unmarked one. If not, fix the marking.
- **Commit the marked notebook before running the tool on it.** Do not change stages after seeing results.

## Outcome for each notebook looked at
| Code | Meaning |
|---|---|
| SKIP | skipped by the rules above, not counted as tried |
| F-old | fails in old |
| SLOW | over 10 minutes |
| BREAK | runs in old, stops with an error in new (not silent) |
| TOOL | the tool could not analyse it |
| SAME | no difference |
| MINOR | differences, but no material change to final predictions |
| MATERIAL | material change to final predictions, with no error |

A notebook is **usable** if it runs in both versions: TOOL, SAME, MINOR or MATERIAL.

## Definitions
- **Final predictions:** those in the submission file. With no submission, the predictions on the notebook's own test or validation split. If it has neither (for example only cross-validation scores), it has no final predictions. Compare them in the form the notebook outputs, such as prices and not log prices. If it outputs probabilities, compare the class at 0.5 and also report the largest probability difference.
- **Changed prediction:** a different class, or for regression a difference of more than 1% of the target's standard deviation.
- **Different rows:** old and new may predict different rows, for example when dates that could not be read are dropped. Match rows by the notebook's ID or table label, which the last stage saves as `row_ids`. A row predicted in only one version counts as changed, and the total is all rows predicted in either version. Always report two numbers separately: rows predicted in only one version, and shared rows whose prediction changed. A new random split alone can make the first number large. If rows cannot be matched, record TOOL.
- **Material:** at least 1% of final predictions changed.
- **Materially changed stage:** switching that stage alone to new, or switching only it back to old, changes at least 1% of final predictions or causes an error in the stage. If the tool itself cannot load or save the data, that is not an error in the stage: record "cannot be measured".
- **Fully silent:** no error, and no warning about the change in either version. **Warned:** no error, but a library warning in old or new points to the change.

Always report minor and material changes separately.

## Record for each notebook
Link, author, votes, date collected, Kaggle version number, date downloaded, licence, order tried, outcome code, skip reason, edits made, number of stages, changed stages (representation / value / prediction / error), materially changed stages, answer of the first-divergence rule, cause status for each changed stage, completeness result, predictions changed, rows predicted in only one version, metric in old and new, fully silent or warned, warnings, run time, operating system, problems.

Kaggle competition test files have no correct answers. For those, use the notebook's own validation score as the metric, or write "not available". Never fill it in by guessing.

Store this in `evaluation/pilot_results.csv`, one row per notebook looked at, including skipped ones. Do not commit Kaggle data. Commit a notebook's code only if its licence allows it, with credit to the author.

## Frozen during the pilot
- `guard/rules.json`, the tolerance, and the logic that detects, replays, confirms or measures changes. Tag the commit `pilot-start-2`. The first tag, `pilot-start`, was replaced before any notebook was run.
- Only crash fixes and support for more data types are allowed. Log each one, and rerun all earlier notebooks after it.
- If the detection logic turns out to be wrong, stop and record it. Do not fix it quietly.
- New rules may be written only after all notebooks are finished. Report results with the frozen rules first.

## What the result means
Decided in advance:

| Result | Next step |
|---|---|
| 10 usable found within 40 tried, and at most 2 are TOOL | feasible: go to Step 8 |
| More than 2 are TOOL | fix data support before Step 8 |
| Fewer than 10 usable after 40 tried, or the lists are finished | choose older or newer versions, or other sources |
| No MATERIAL notebook | do not claim it is rare (the true rate could still be about 26%); review the version gap with my guide |
| At least 1 notebook with 2 or more materially changed stages | localisation stays a main contribution candidate, to be tested on 30+ notebooks |
| None with 2 or more | plan for cause and impact as the main contribution, to be tested on 30+ notebooks |

## Limits to state in the report
- The most-voted notebooks are often tutorials, so they are not typical of all ML code.
- Notebooks whose final predictions need other libraries, such as XGBoost, are left out. Report how many.
- One pair of version sets is tested.
- The pilot runs on Windows, where NumPy 1 uses 32-bit whole numbers by default and NumPy 2 uses 64-bit. Some "representation only" changes would therefore not appear on Linux, which Kaggle uses. Report them separately.
- Stages are marked by hand, and the count of changed stages depends on how they are split.
- Notebooks that fail in old are left out of the percentages, but always reported.

## Changes
| Date | Change | Reason |
|---|---|---|
| 2026-12-30 | Source 4 changed from Pima Indians Diabetes to Heart Failure Prediction, before any notebook was opened or run | The Pima dataset page (uciml/pima-indians-diabetes-database) showed "We can't find that page" when opened without signing in on 2026-12-30; both are small medical classification tables |
| 2026-12-30 | The first 20 links per source are stored in `evaluation/pilot_links.csv` | Fixes the order before any results are seen |
| 2026-12-30 | Clarified before any notebook was opened, with only the titles seen: later rounds, skip rules (other libraries, wrong dataset, no final predictions, near-copies), final predictions, repeatability, silent or warned, missing metrics, and where skipped notebooks are recorded | A recheck found that the earlier text did not cover these cases |
| 2026-12-30 | Before any notebook was run: added the rule for different rows, the difference between a stage's error and the tool's own error, the Windows limit, two record fields, and the tag `pilot-start-2` | Trial pipelines showed that the tool at `pilot-start` marked two harmless stages as material because old pandas could not load the data, and could not decide a case where dropped dates changed the predicted rows |
| 2026-12-30 | Added rule 7 to "Preparing a notebook": what to do when the published notebook stops in new only in code that does not affect the final predictions | Found by reading House Prices order 14, before running it. The earlier text did not cover this. Notebooks already tried are not affected, because their unmarked versions ran in new without an error |
| 2026-12-31 | Added to rule 7 in "Preparing a notebook": an unused model that already fails in old may be removed, and is counted separately | Found by reading Telco Customer Churn order 1, before running it. The earlier text did not cover this. Notebooks already tried are not affected, because their unmarked versions ran in old without an error |
| 2026-12-31 | Reworded the end of rule 7 in "Preparing a notebook": it now covers all code that does not affect the final predictions, such as a plot, and not only an unused model | Found by reading Heart Failure Prediction order 2, before running it: it imports a plotting function that neither version of scikit-learn has. Notebooks already tried are not affected |
