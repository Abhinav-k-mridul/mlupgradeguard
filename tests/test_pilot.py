"""The pilot's fixed files: they must match evaluation/PILOT.md."""
import csv
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent

# Each item of "Record for each notebook" in PILOT.md, in its order, with its columns.
RECORD = {
    "Link": ["link"], "author": ["author"], "votes": ["votes"], "date collected": ["date_collected"],
    "Kaggle version number": ["kaggle_version"], "date downloaded": ["date_downloaded"], "licence": ["licence"],
    "order tried": ["order_tried"], "outcome code": ["outcome_code"], "skip reason": ["skip_reason"],
    "edits made": ["edits_made"], "number of stages": ["number_of_stages"],
    "changed stages (representation / value / prediction / error)":
        ["changed_representation", "changed_value", "changed_prediction", "changed_error"],
    "materially changed stages": ["materially_changed_stages"],
    "answer of the first-divergence rule": ["first_divergence"],
    "cause status for each changed stage": ["cause_status"], "completeness result": ["completeness"],
    "predictions changed": ["predictions_changed"],
    "rows predicted in only one version": ["rows_only_one_version"], "metric in old and new": ["metric_old", "metric_new"],
    "fully silent or warned": ["silent_or_warned"], "warnings": ["warnings"], "run time": ["run_time"],
    "operating system": ["operating_system"], "problems": ["problems"],
}


def test_results_file_matches_the_protocol():
    protocol = (PROJECT / "evaluation/PILOT.md").read_text(encoding="utf-8")
    text = protocol.split("## Record for each notebook\n")[1].strip().split("\n")[0]
    assert text == ", ".join(RECORD) + "."
    with open(PROJECT / "evaluation/pilot_results.csv", encoding="utf-8", newline="") as file:
        header, *rows = csv.reader(file)
    assert header == sum(RECORD.values(), [])
    with open(PROJECT / "evaluation/pilot_links.csv", encoding="utf-8-sig", newline="") as file:
        links = [row["link"] for row in csv.DictReader(file)]
    codes = protocol.split("## Outcome for each notebook looked at\n")[1].split("\n\n")[0]
    looked_at = [dict(zip(header, row)) for row in rows]
    assert len({row["link"] for row in looked_at}) == len(rows)  # one row per notebook
    for row, values in zip(looked_at, rows):
        assert len(values) == len(header) and row["link"] in links
        assert f"| {row['outcome_code']} |" in codes
        # Skipped notebooks have a reason and are not counted as tried.
        assert (row["outcome_code"] == "SKIP") == bool(row["skip_reason"]) == (not row["order_tried"])


def ignored(path):
    return subprocess.run(["git", "check-ignore", "-q", path], cwd=PROJECT).returncode == 0


def test_kaggle_data_is_not_stored_in_git_but_the_notebooks_can_be():
    assert ignored("evaluation/notebooks/titanic_2/data/train.csv")
    assert ignored("evaluation/notebooks/titanic_2/original.ipynb")  # its saved outputs show some of the data
    assert not ignored("evaluation/notebooks/titanic_2/pipeline.py")
    assert not ignored("evaluation/pilot_results.csv")
