# MLUpgradeGuard

Finds, confirms and measures silent changes in ML pipelines after Python library upgrades.

## Setup
Install [uv](https://docs.astral.sh/uv/) and Git, then:

    python guard/environments.py

This creates four environments in `envs/` (not stored in Git) and checks their versions.

## Test cases

    python -m cases.run

Runs the five cases in `old` and `new` and prints accuracy, changed predictions and warnings.

## Tests

    uvx pytest

Faster, with six tests at a time:

    uvx --with pytest-xdist pytest -n 6

## Progress
- [x] Step 1: environments
- [x] Step 2: five test cases
- [x] Step 3: evidence store and worker
- [ ] Step 4: record and compare
- [ ] Step 5: replay
- [ ] Step 6: cause and impact
- [ ] Step 7: pilot on real notebooks
- [ ] Step 8: automatic hooks and static analysis
- [ ] Step 9: report and evaluation
