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

## Candidate rules, only after all pilot notebooks are finished
| Function | Change | Old behaviour in new | Found in |
|---|---|---|---|
| `pandas.read_csv` | the text `None` counts as missing by default | `keep_default_na=False` together with the old list as `na_values` | House Prices order 9 |
