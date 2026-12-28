# MLUpgradeGuard

Finds, confirms and measures silent changes in ML pipelines after Python library upgrades.

## Setup
Install [uv](https://docs.astral.sh/uv/) and Git, then:

    python guard/environments.py

This creates four environments in `envs/` (not stored in Git) and checks their versions.

## Test cases

    python -m cases.run

Runs the eight cases in `old` and `new` and prints accuracy, changed predictions and warnings.

## Record, compare and replay

    python -m guard cases.dates cases.kmeans

Runs every stage in `old` twice and `new` twice, and prints one table per pipeline. Every stage whose input or output differs is then replayed on the same input in both versions, to show whether the stage changed or only its input did. A summary counts the changed stages by kind. The evidence is kept in `evidence/` (not stored in Git).

## Tests

    uvx pytest

Faster, with six tests at a time:

    uvx --with pytest-xdist pytest -n 6

## Progress
- [x] Step 1: environments
- [x] Step 2: five test cases
- [x] Step 3: evidence store and worker
- [x] Step 4: record and compare
- [x] Step 5: replay
- [ ] Step 6: cause and impact
- [ ] Step 7: pilot on real notebooks
- [ ] Step 8: automatic hooks and static analysis
- [ ] Step 9: report and evaluation
