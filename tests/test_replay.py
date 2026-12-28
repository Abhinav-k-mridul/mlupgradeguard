import functools
import json
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from cases.run import CASES
from guard.__main__ import compare, show_replay, summary
from guard.recorder import record
from guard.replay import count_kinds, first_divergence, replay, verdict
from tests.test_compare import compared, expected


# --- The rule itself ---

SAME, DIFFERS, IMPOSSIBLE = [], [{"what": "values"}], None


@pytest.mark.parametrize("on_old_input,on_new_input,answer", [
    (DIFFERS, DIFFERS, "changed"),
    (DIFFERS, SAME, "changed"),
    (DIFFERS, IMPOSSIBLE, "changed"),
    (SAME, DIFFERS, "changed only on upgraded data"),
    (SAME, SAME, "affected only"),
    (SAME, IMPOSSIBLE, "undecided"),
    (IMPOSSIBLE, DIFFERS, "undecided"),
])
def test_verdict(on_old_input, on_new_input, answer):
    assert verdict(on_old_input, on_new_input) == answer


def test_same_output_and_no_change_is_not_affected():
    assert verdict(SAME, SAME, output_differs=False) == "not affected"
    assert verdict(DIFFERS, SAME, output_differs=False) == "changed"


def test_first_divergence_is_the_first_stage_that_differs():
    stages = [{"stage": "a", "label": "same"}, {"stage": "b", "label": "representation only"},
              {"stage": "c", "label": "value change"}]
    assert first_divergence(stages) == "b"
    assert first_divergence(stages[:1]) is None


# --- A pipeline whose behaviour is known ---

@functools.lru_cache(maxsize=None)
def known():
    folder = Path(tempfile.mkdtemp())
    record("tests.replay_pipeline", folder)
    compare(folder)
    return folder, {stage["stage"]: stage for stage in replay(folder)["stages"]}


def test_every_kind_of_stage_is_recognised():
    _, stages = known()
    assert {name: stage["verdict"] for name, stage in stages.items()} == {
        "changes": "changed",
        "only_follows": "affected only",
        "differs_on_large_values": "changed only on upgraded data",
        "old_fails_on_large_values": "changed only on upgraded data",
        "new_makes_a_type_old_cannot_hold": "changed",
        "cannot_be_replayed_in_old": "undecided",
        "ignores_its_input": "not affected",
        "only_checks": "changed only on upgraded data",
        "hides_its_change": "changed",
    }


def test_hidden_changes_are_found():
    # Comparing outputs alone calls both stages "same". Only replay shows the change.
    folder, stages = known()
    compared_stages = {s["stage"]: s for s in json.loads((folder / "comparison.json").read_text(encoding="utf-8"))}
    for name in ("only_checks", "hides_its_change"):
        assert compared_stages[name]["label"] == "same" and compared_stages[name]["input_differs"]
        assert stages[name]["hidden"]
    assert not stages["changes"]["hidden"] and not stages["ignores_its_input"]["hidden"]


def test_changed_stages_are_counted_by_kind():
    _, stages = known()
    assert {name: stage["kind"] for name, stage in stages.items() if stage["kind"]} == {
        "changes": "value change", "differs_on_large_values": "value change",
        "old_fails_on_large_values": "error in one version",
        "new_makes_a_type_old_cannot_hold": "representation only",
        "only_checks": "error in one version", "hides_its_change": "value change"}
    assert count_kinds(list(stages.values())) == {
        "representation only": 1, "value change": 3, "prediction change": 0, "error in one version": 2}


def test_failure_in_one_version_is_a_difference():
    _, stages = known()
    [difference] = stages["old_fails_on_large_values"]["on_new_input"]["differences"]
    assert (difference["what"], difference["label"]) == ("error", "error in one version")
    assert "old fails with ValueError: value too large" in difference["detail"]


def test_a_replay_the_tool_cannot_do_is_explained():
    _, stages = known()
    side = stages["cannot_be_replayed_in_old"]["on_new_input"]
    assert side["differences"] is None
    assert "loading the input" in side["problem"] and "datetime64[s]" in side["problem"]


def test_each_version_runs_twice_on_the_same_input():
    folder, stages = known()
    for side in ("on_old_input", "on_new_input"):
        outputs = stages["only_follows"][side]["outputs"]
        assert list(outputs) == ["old_1", "old_2", "new_1", "new_2"]
        assert len(set(outputs.values())) == 4  # four separate runs
    # Both versions already ran the first stage on the same input, so nothing is run again.
    assert not (folder / "replay" / "1_changes").exists()


# --- The cases ---

@functools.lru_cache(maxsize=None)
def replayed(case):
    folder, _ = compared(case)
    return replay(folder)


@pytest.mark.parametrize("case", CASES)
def test_replay_gives_the_expected_answers(case):
    found = {stage["stage"]: stage["verdict"] for stage in replayed(case)["stages"]}
    assert found == expected(case, "EXPECTED_REPLAY")


def test_replay_finds_both_changed_stages_but_first_divergence_finds_one():
    result = replayed("kmeans_adaboost")
    assert result["first_divergence"] == "cluster_features"
    assert [s["stage"] for s in result["stages"] if s["verdict"] == "changed"] == [
        "cluster_features", "train_and_predict"]


def test_forest_itself_differs_only_on_upgraded_data():
    forest = replayed("dates_forest")["stages"][-1]
    assert forest["on_old_input"]["differences"] == []
    [difference] = forest["on_new_input"]["differences"]
    assert "old fails with ValueError" in difference["detail"] and "NaN" in difference["detail"]


def test_table_shows_both_rules():
    text = show_replay(replayed("kmeans_adaboost"))
    assert "first-divergence rule: cluster_features\n" in text
    assert "two-way replay:        changed: cluster_features, train_and_predict" in text


def test_tables_count_changed_stages_by_kind():
    result = replayed("dates")
    # date_features: data type only. parse_dates and train_and_predict: values.
    assert "changed stages: 3 (1 representation only, 2 value change, 0 prediction change, 0 error in one version)" \
        in show_replay(result)
    [row] = [line for line in summary({"cases.dates": result}).splitlines() if line.startswith("cases.dates")]
    assert row.split() == ["cases.dates", "parse_dates", "3", "1", "2", "0", "0"]


def test_replay_evidence_does_not_contain_the_expected_answers():
    folder, _ = compared("dates")
    replayed("dates")
    for file in folder.rglob("*.json"):
        assert "EXPECTED" not in file.read_text(encoding="utf-8"), file
