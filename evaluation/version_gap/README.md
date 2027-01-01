# Version gap check: `max_features="auto"` (outside the pilot)

Extra checks made on 2027-01-01, after the pilot was finished. They do not change any pilot result.

**Question.** Bike Sharing Demand order 3 has the score 0.3194 (RMSLE, lower is better) in its title, but both pilot
versions give 0.5436. Did an upgrade before our `old` version cause this?

**Answer: yes, on the real data.** scikit-learn 1.2.2 accepts `max_features="auto"`, and the grid search chooses it.
scikit-learn 1.3.2 refuses it, so the search chooses `sqrt` instead.

| scikit-learn | Values tried | Chosen | Validation RMSLE |
|---|---|---|---|
| 1.2.2 | auto, sqrt, log2 (as published) | auto | 0.31963 |
| 1.3.2 | auto, sqrt, log2 (as published) | sqrt | 0.54363 |
| 1.3.2 | 1.0, sqrt, log2 | 1.0 | 0.31963 |
| 1.2.2 | sqrt, log2 | sqrt | 0.54363 |

- **Effect:** 6,247 of 6,493 final predictions (96.2%) change by more than 1% of the target's standard deviation.
- **Cause confirmed in both directions:** 1.3.2 with `1.0` gives exactly the predictions of 1.2.2, and 1.2.2 without
  `"auto"` gives exactly those of 1.3.2.
- **Silent for the reader:** scikit-learn 1.3.2 gives a FitFailedWarning, but the published notebook hides all warnings,
  so it prints nothing.
- **The frozen tool finds it:** with 1.2.2 as `old` and 1.3.2 as `new` it reports MATERIAL at `train_and_predict` and
  names scikit-learn. It does not confirm the setting by itself, because it has no rule for a refused value.

**The same step for the other notebooks.** 12 of the 14 tried notebooks were run: 11 show no change and 1 is MATERIAL
(`tool_sklearn_1.2.2_to_1.3.2.csv`). Left out are Heart Failure order 12, which stops in 1.3.2, and order 13, which is
too slow.

**How it was run.** Linux, Python 3.11, NumPy 1.24.4, SciPy 1.10.1, pandas 1.5.3, one thread. Only scikit-learn differs.
For the tool runs, a copy of the project used scikit-learn 1.2.2 for `old`, `only_pandas` and `only_scipy`, and 1.3.2
for the other environments. No file in `guard/` was changed.

**Repeated on Windows (2027-01-01), with the same result.** The two runs "as published" were repeated on Windows 11, one
after the other, with one thread. The environment `envs/extra_sklearn_1_2_2` is a copy of the pilot's `old` with only
scikit-learn replaced. It is not in `guard/environments.py`.

| scikit-learn | Chosen | Validation RMSLE | Run time |
|---|---|---|---|
| 1.2.2 | auto | 0.31963 | 186 s |
| 1.3.2 (`old`) | sqrt | 0.54363 | 143 s |

- 6,247 of 6,493 final predictions (96.2%) are more than 1.811 apart, which is 1% of the target's standard deviation.
- The largest difference (327.95) and the mean difference (39.99) are also the same as on Linux.
- The run in `old` gives exactly the predictions of the pilot.
- The other two settings and the tool runs were not repeated on Windows.

**Limits.** This case was found by following a hint, the score in the title. It is not a rate, and it is not part of
`pilot_results.csv`.

| File | What it holds |
|---|---|
| `check_auto.py` | the script for the four settings above |
| `version_gap_auto.csv` | the six runs (two of them are repeats) |
| `tool_sklearn_1.2.2_to_1.3.2.csv` | the tool's result for the 12 notebooks |
| `bike_sharing_03_tool_output.txt` | the tool's full output for order 3 |
| `../linux_results.csv` | the 10 usable pilot notebooks on Linux, with the pilot's own versions |
