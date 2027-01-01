# Pilot notes

Findings made by hand during the pilot. They are not results of the tool and do not count as confirmed causes. The tool's own results are in `pilot_results.csv`.

## 2026-12-30: the text "None" is read as missing (House Prices order 9)
- **Tool's result:** stage `read_files` changed (value change), "library identified: pandas". No setting was confirmed, and 0 of 1,459 predictions changed.
- **Finding:** 1,742 cells become missing in new: 864 in `train.csv` and 878 in `test.csv`. All are in the column `MasVnrType`, where the file contains the text `None`.
- **Reason:** `pd.read_csv` has a default list of texts that mean "missing". In pandas 2.3.3 it contains `None`, in pandas 1.5.3 it does not. This is the only difference between the two lists.
- **How it was checked:** the lists of both versions were compared (`pandas._libs.parsers.STR_NA_VALUES`). Then new pandas read both files with the old list (`keep_default_na=False, na_values=<old list>`), which gave exactly the old tables.
- **Status:** found by hand after the tool's result, so it does not count as confirmed. The tool tests changed default arguments and `guard/rules.json`; this change is in a list inside pandas.
- **Effect here:** none, because the notebook does not use `MasVnrType`.
- **Seen again (House Prices order 14, added 2026-12-31):** the same change appeared in stage `read_file`: 864 cells of `train.csv`, all in `MasVnrType`. The notebook uses this column, but its stage `fill_missing` fills missing values there with `"None"`, which put the text back. So the effect ended there, and 0 of 437 predictions changed.

## 2026-12-31: two models changed inside one stage (Telco Customer Churn order 1)
- **Tool's result:** stage `train_and_predict` changed (prediction change), "library identified: scikit-learn". No setting was confirmed, and 12 of 2,110 predictions changed.
- **Finding:** the stage trains a voting classifier of three models, and two of them changed. Each model's probabilities were taken from old or from new, and the vote was repeated:

  | Taken from new, the others from old | Predictions changed |
  |---|---|
  | AdaBoost only | 15 |
  | Logistic regression only | 1 |
  | Gradient boosting only | 0 |
  | AdaBoost and logistic regression | 12, the same as the full upgrade |

- **The effects do not add up:** 15 and 1 would give 16, but together they change 12.
- **Reason:** with `algorithm="SAMME"` in old, AdaBoost gives exactly the probabilities of new. The logistic regression also moves, by up to 0.0037, so 3 predictions still differ.
- **Status:** found by hand after the tool's result, so it is not a result of the tool and does not count as confirmed.
- **Limit of the tool:** it tests one setting at a time, so it cannot confirm two causes in one stage.
- **Idea for after the pilot:** test settings together, and report when a setting explains only part of a change.
- **Not evidence that replay finds more:** the first-divergence rule named `encode_text` and missed the real change only because `encode_text` changed first. That change is Windows-only (whole numbers are 32-bit in old, 64-bit in new). On Linux the rule does name `train_and_predict` (added 2027-01-01, from `linux_results.csv`).

## 2026-12-31: a limit of rule 5, the last model is not always the notebook's own choice (Telco Customer Churn order 5)
- **The notebook:** it trains nine models in a loop, including XGBoost, and prints the most accurate one as "Best Model". It makes no submission.
- **What we did:** rule 5 of PILOT.md takes the last model evaluated, which is Naive Bayes. The rule was followed literally, because it was fixed before any notebook was opened.
- **Limit:** we did not measure whether the upgrade changes which model is picked as best. Such a change could happen silently, and the pilot would miss it.
- **Status:** found by reading, before the notebook was run. It is not a result of the tool.

## 2026-12-31: a score of an unused model changed silently (Heart Failure Prediction order 2)
- **Finding:** the cross-validation score of the logistic regression goes from 91.12% in old to 91.11% in new. The other 14 scores the notebook prints are the same.
- **Status:** found by hand, by comparing what the unmarked version prints in old and in new. This model is not the chosen one, so the tool did not test it, and there is no confirmed cause.

## 2026-12-31, updated 2027-01-01: changes that appear only on Windows (all 10 usable notebooks)
- **Finding:** Titanic order 3 and Heart Failure Prediction orders 2 and 17 are MINOR only because of Windows-only changes (whole numbers are 32-bit in old, 64-bit in new). On Linux all three are SAME.
- **Changed stages for each notebook:**

  | Notebook | All changed stages | Without Windows-only ones |
  |---|---|---|
  | Titanic order 2 | 1 | 1 |
  | Titanic order 3 | 4 | 0 |
  | House Prices order 9 | 1 | 1 |
  | House Prices order 14 | 2 | 2 |
  | Telco Customer Churn order 1 | 2 | 1 |
  | Telco Customer Churn order 5 | 2 | 1 |
  | Heart Failure Prediction order 2 | 1 | 0 |
  | Heart Failure Prediction order 17 | 2 | 0 |
  | Bike Sharing Demand order 3 | 1 | 1 |
  | Bike Sharing Demand order 5 | 0 | 0 |
  | **Notebooks with a change** | **9 of 10** | **6 of 10** |
  | **Notebooks with 2 or more changed stages** | **5 of 10** | **1 of 10** |

- **Report both columns:** most notebooks with several changed stages have them only because of Windows. None of these changes is material.
- **Status:** counted by hand from the rows in `pilot_results.csv` and the saved evidence.
- **Linux result (added 2027-01-01):** the 10 usable notebooks were run on Linux with the same versions: 6 MINOR and 4 SAME, with 7 changed stages. 6 of 10 notebooks have a change and 1 of 10 has 2 or more changed stages, exactly as in the right column. 12 predictions change, as on Windows, all in Telco Customer Churn order 1. The results are in `linux_results.csv`. They are an extra check, not pilot results.

## 2026-12-31: after an error in new, nothing more is measured (Heart Failure Prediction order 7)
- **Finding:** the frozen tool stops recording when a stage fails in new. It names the stage (`one_hot`) and the error, but measures nothing after it: no replay, cause, impact or completeness.
- **Why it matters:** a visible error can hide silent changes in the later stages. For this notebook we cannot say whether there are any.
- **Idea for after the pilot:** check separately, outside the results, whether silent changes are hidden behind a visible error.
- **Counting:** this notebook is not in the Windows table above, because its changed stages were not measured.

## 2027-01-01: pilot finished
- **Counts:** 44 notebooks looked at, 30 skipped and 14 tried. 10 are usable (9 MINOR, 1 SAME). The other 4 are 2 BREAK, 1 F-old and 1 SLOW. There is no MATERIAL and no TOOL.
- **What PILOT.md decided in advance for this result:**

  | Result | Next step |
  |---|---|
  | 10 usable found within 40 tried (here 14), and at most 2 are TOOL (here 0) | feasible: go to Step 8 |
  | No MATERIAL notebook | do not claim it is rare (the true rate could still be about 26%); review the version gap with my guide |
  | No notebook with 2 or more materially changed stages | plan for cause and impact as the main contribution, to be tested on 30+ notebooks |

- **Before Step 8:** the results are reviewed with my guide first.

## 2027-01-01: version gap, confirmed on the real data, and not a pilot result (Bike Sharing Demand order 3)
- **Observation:** the title of the notebook gives a score (RMSLE, lower is better) of 0.3194, but both our versions give 0.5436. The 0.3194 is only in the title. The notebook has no saved output, so it is not known how that score was measured.
- **Confirmed on this notebook's own data:** scikit-learn 1.2.2 gives almost the score in the title. Only scikit-learn differs between these two runs:

  | scikit-learn | Chosen by the grid search | RMSLE |
  |---|---|---|
  | 1.2.2 | `auto` | 0.31963 |
  | 1.3.2 (our `old`) | `sqrt` | 0.54363 |

- **Effect:** 6,247 of 6,493 final predictions (96.2%) change by more than 1.811, which is 1% of the target's standard deviation. By the definitions in PILOT.md this is a material change.
- **Reason:** the grid search tries `max_features="auto"`. scikit-learn 1.2.2 accepts this value, and the search chooses it. 1.3.2 refuses it, so the search has to pick another setting. scikit-learn warns about it, but the published notebook hides all warnings.
- **Where it was run:** first on Linux, then repeated on Windows with the same numbers. On Linux the cause was also confirmed in both directions: 1.3.2 with `1.0` (all features, as `"auto"` meant here) gives exactly the predictions of 1.2.2, and 1.2.2 without `"auto"` gives exactly those of 1.3.2.
- **Why the pilot could not show it:** `old` and `new` both refuse `"auto"`, so this is not a difference between them.
- **Limit:** this case was found by following a hint, the score in the title. It is one notebook and not a rate. Details, and the same step for the other notebooks, are in `version_gap/README.md`.

## Candidate rules, only after all pilot notebooks are finished
| Function | Change | Old behaviour in new | Found in |
|---|---|---|---|
| `pandas.read_csv` | the text `None` counts as missing by default | `keep_default_na=False` together with the old list as `na_values` | House Prices order 9 |
