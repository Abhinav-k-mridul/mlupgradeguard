# MLUpgradeGuard: project guide

Student research project by Abhinav K (2nd year BTech CSE, AI/ML, SRM). Goal: a working tool and, if results allow, a paper.

## Aim
Locate, confirm and measure **silent** behavioural changes in Python ML pipelines after a library upgrade: the code still runs without errors, but results differ.

## Research gaps
1. **Detection and localisation:** existing methods do not adequately locate silent upgrade changes inside ML pipelines, especially when several stages change together.
2. **Root cause confirmation:** a differing stage does not prove which library or setting caused the change.
3. **Downstream impact:** existing work mainly reports the final performance difference, not what each change contributes, alone or combined.

Do not claim that replay itself is new. Spot (2020), SkewGuard (2026) and NumericalDiff (2026) use forms of it. The contribution is the combination, applied to library upgrades in ML pipelines, and the evidence for it.

## Terms
- **Stage:** one pipeline step, e.g. parse dates, scale, train and predict. Training and prediction count as ONE stage.
- **Changed stage:** gives different output in the two versions for the SAME input, beyond normal variation.
- **Changed only on upgraded data:** same output on the old input, different on the new input. A stage that fails in only one version counts as different.
- **Affected stage:** differs only because its input differs.
- **Not affected:** its input differs, but its output does not, also when replayed.
- **Hidden change:** the stage changed, but its recorded outputs match, so comparing outputs misses it. Replay therefore covers every stage whose input OR output differs.
- **Kind of a changed stage:** its most serious difference in either replay direction: representation only, value change, prediction change, or error in one version.

## Core idea
Everything is built on one action: **run one stage, in one environment, on one saved input.**

| Purpose | What runs |
|---|---|
| Record | all stages in old, then all in new |
| Replay | one stage in new on the old input, AND in old on the new input |
| Cause | one stage in only_pandas, only_sklearn and only_scipy; then sklearn_scipy, then all_but_numpy, each only if nothing before it was enough |
| Impact | changed stages in new, all others in old |

Two versions of a library cannot share a Python process. A controller starts a worker process in each environment, and they exchange data through files.

## Environments (Module 1, done)
Python 3.11, created by `python guard/environments.py` in `envs/` (never commit this folder).

| Name | numpy | scipy | pandas | scikit-learn |
|---|---|---|---|---|
| old | 1.24.4 | 1.10.1 | 1.5.3 | 1.3.2 |
| new | 2.2.6 | 1.15.3 | 2.3.3 | 1.7.2 |
| only_pandas | 1.24.4 | 1.10.1 | 2.3.3 | 1.3.2 |
| only_sklearn | 1.24.4 | 1.10.1 | 1.5.3 | 1.7.2 |
| only_scipy | 1.24.4 | 1.15.3 | 1.5.3 | 1.3.2 |
| sklearn_scipy | 1.24.4 | 1.15.3 | 1.5.3 | 1.7.2 |
| all_but_numpy | 1.24.4 | 1.15.3 | 2.3.3 | 1.7.2 |

NumPy cannot be upgraded alone: pandas 1.5.3 fails to import with NumPy 2.
Use `environments.python_path(name)` to find each interpreter. Development is on Windows, so code must work on Windows and Linux.

## Finding causes (Module 7)
For each changed stage, on an input where it differs:
1. **Single libraries:** run it with only pandas, only scikit-learn and only SciPy upgraded. A library is named only if it gives the new result by itself.
2. **Pair:** only if no single library does, run it with scikit-learn and SciPy both upgraded. If that gives the new result, report "library combination: scikit-learn + SciPy".
3. **NumPy:** only if that does not explain it either, run it in all_but_numpy. If the result still matches old, and not new, the change needs NumPy: report "library identified: NumPy, alone or together with another library". It cannot be said whether NumPy is enough alone.
4. **Settings:** test each candidate (a changed default, or an entry in `guard/rules.json`): the old value in new, and the new value in old. Placeholders such as "warn" are not real values; the rules file holds the real ones.
5. **Status:** *confirmed* (a setting gave the other version's result), *library identified*, *library combination*, or *unresolved*. Never guess.
6. **Fix:** suggest one only if the old value restored the old result in new. Say "restores the old result", not "correct".
7. **Solver checks:** stricter solver settings that shrink the gap are an explanation, not a confirmed fix.

Not tested: NumPy alone (pandas 1.5.3 cannot be imported with NumPy 2), and pairs without NumPy other than scikit-learn + SciPy. Causes that need such a pair stay "unresolved".

## Modules
| # | File | Job |
|---|---|---|
| 1 | guard/environments.py | create and check environments (DONE) |
| 2 | guard/static_scan.py | AST scan for library calls; compare default arguments between versions |
| 3 | guard/recorder.py | record each stage's inputs, outputs, arguments; `@stage` first, automatic hooks later |
| 4 | guard/store.py | save and load stage data (.npz for arrays, JSON for settings), also sparse matrices and categorical columns. Categories and row labels may become 64-bit in old, if all values are exactly equal |
| - | guard/worker.py | run one stage inside one environment |
| - | guard/definitions.py | the definitions of evaluation/PILOT.md: final, changed and material predictions, silent or warned |
| 5 | guard/compare.py | find differing stages; label representation / value / prediction change |
| 6 | guard/replay.py | two-way replay: changed or only affected |
| 7 | guard/causes.py | library, setting, status: confirmed / library identified / library combination / unresolved |
| 8 | guard/impact.py | effect of each change alone, combined and switched back; completeness check. A failure of the tool to load or save data is "cannot be measured", never an error of the stage |
| 9 | guard/report.py | readable report; LLM optional and only explains evidence |
| 10 | evaluation/ | benchmark, baselines, precision and recall |

Test pipelines go in `cases/`, and tests of the tool in `tests/`.

## Build steps (one at a time)
- [x] **1. Environments**
- [x] **2. Five test cases** in `cases/`. Done when all run without errors in old and new.
- [x] **3. Store and worker.** Done when a stage run through the worker matches running it normally.
- [x] **4. Record and compare.** Done when the date case shows differences and the no-change case shows none.
- [x] **5. Two-way replay.** Add a KMeans + AdaBoost case. Done when both changed stages are found. Also check the logistic stage in the one-hot case.
- [x] **6. Cause and impact.** Done when the date case is confirmed as pandas and passes the completeness check. Also test whether stricter solver settings remove the extra logistic change in the KMeans case. Candidate settings come from two sources: defaults that changed between versions, and a small rules file of known changes from release notes. Suggest a fix only after testing that it restores the old result. If none works, report 'library identified' and do not guess.
- [ ] **7. Pilot on 10 real notebooks.** Follow evaluation/PILOT.md exactly. STOP and review before Step 8. The tool was prepared on 2026-12-30, before any notebook was run. The frozen version is tag `pilot-start-2`; `pilot-start` was replaced after trial pipelines gave wrong answers (now `tests/test_trials.py`). Notebooks go in `evaluation/notebooks/<source>_<order>/`, such as `titanic_2` (small letters and `_`, so Python can import them), with the Kaggle files in `data/` inside, which Git ignores. If old and new may predict different rows, the last stage must give `row_ids`; without them, rows are matched by position.
- [ ] **8. Automatic hooks (15-20 functions) and static analysis.**
- [ ] **9. Report and evaluation.** Lock the benchmark before the final run.

## Step 2 cases
| Case | Expected changed stage | Notes |
|---|---|---|
| Mixed-format dates | date parsing | `pd.to_datetime(errors="coerce")`: new pandas infers one format from the first value, others become NaT. Old behaviour: `format="mixed"` |
| KMeans features | KMeans | default `n_init` differs. Old behaviour: `n_init=10` |
| AdaBoost | AdaBoost | default algorithm changed from SAMME.R to SAMME. SAMME.R cannot be restored in new; confirm by setting `algorithm="SAMME"` in old |
| One-hot encoding | one-hot stage, harmless | `pd.get_dummies` returns bool instead of uint8 |
| Logistic regression | originally none; corrected 2026-12-28 to `train_and_predict`, value change, found by the tool | on identical input, probabilities differ by up to 0.00047; no prediction changes; library identified: scikit-learn |
| K-nearest neighbours | none | control for false alarms, added 2026-12-28 to replace logistic regression. Chosen AFTER seeing its result: fine for testing the tool, but it must NOT count as evidence in the final evaluation |
| KMeans + AdaBoost | both stages changed | first-divergence finds only KMeans; replay finds both |
| Mixed dates + random forest | dates changed; forest changed only on upgraded data | old forest refuses missing values, new one accepts them |
| uint8 scaling | `scale_pixels`, warned | added 2026-12-30: `x.max() + 60` is 300 in NumPy 1, but wraps around to 44 in NumPy 2, with an overflow warning. Library identified: NumPy. No rule was added for it |

Set `random_state` everywhere. Each case is a list of stages, plus its expected answer.

**Extra change found (KMeans case), no single library.** On identical input, the logistic stage (`train_and_predict`) also differs between old and new: up to 0.007 in probability, 1 of 300 predictions. The original label (`cluster_features`) is kept. The first cause answer ("library identified: scikit-learn") was corrected on 2026-12-28 to "library combination: scikit-learn + SciPy": each alone changes the result, but only both together give the new one. Both answers are in `cases/kmeans.py`.

**Extra change found (one-hot case), library identified: scikit-learn.** The logistic stage (`train_and_predict`) also differs: up to 0.00036 in probability, no prediction changes. Step 5 showed that the stage itself changed: the difference is the same size on the old (`uint8`) and the new (`bool`) input. The original label (`one_hot`) is kept.

**Case corrected 2026-12-28 (dates + forest).** The forest stage first also returned its month and weekday table, whose type changes from `int64` to `int32`, so replay rightly said "changed". The stage now returns only its model results. The expected answer was never edited.

**Not evidence for the method.** Two results only show that the tool works, and must not count in the final evaluation: the KNN control (chosen after seeing its result), and the corrected library-pair answer in the KMeans case (the pair was added after that cause was found by hand in the same case).

**Solver check (Step 6).** Stricter logistic settings shrink the gap between versions in every case, and the `newton-cg` solver brings it within 1e-6 (sometimes with convergence warnings). This explains the gap: the solvers stop at slightly different points. It is not a confirmed fix, because it does not restore the old result.

## Rules
1. Write the expected changed stages BEFORE running a case. Do not edit a label just because the tool disagrees; investigate, and note any correction.
2. No pickle or joblib between environments. Use .npz and JSON, loaded with `allow_pickle=False`.
3. Copy or save a stage's input BEFORE running it, since some operations modify data in place.
4. Run old twice to measure normal variation before calling anything a change.
5. For impact, run a stage under the other VERSION. Do not paste its old output back in: that also erases every earlier change.
6. Completeness check: switching only the identified stages to new must reproduce the full upgrade's predictions. If every stage was switched, report "not informative", not "passed". If the tool cannot load or save the data, report "cannot be measured".
7. A suspected cause is not confirmed until changing the setting reproduces the other version's result.
8. Do not use an "added difference" score (output difference minus input difference); it was tested and rejected.
9. A change is not always bad. An upgrade can also fix an old error.
10. Never invent results. Report numbers only from code that was actually run, including results that go against the idea.
11. Silent means no errors. Record warnings, and report "fully silent" and "warned" changes separately.
12. Workers use one thread. With several, KMeans varies by about 1e-15 between runs, even with `random_state` set.
13. Keep the numeric tolerance at 1e-6. Do not loosen it to hide a small change.

## Known risk
In an early 23-pipeline trial, replay beat the first-divergence rule only in pipelines with several changed stages. With one changed stage, both did equally well. Those pipelines were hand-written, so this proves little. Step 7 checks how common multiple changes are in real code. If they are rare, the main contribution becomes cause confirmation and impact, with replay used to verify that nothing else changed.

## How to work with me
- Do ONE step at a time, then stop. Do not start the next step until I ask.
- Before coding, say in a few simple lines what you will build and why.
- Keep code short, readable and commented. Avoid extra dependencies.
- Add pytest tests, run them, and show me the real output. (`uvx pytest`)
- Afterwards, explain how the module works in simple words, and give 2-3 questions my guide might ask, with answers.
- Tick the step here and in README.md when its "done when" condition is met.
- Commit or push only when I ask.
