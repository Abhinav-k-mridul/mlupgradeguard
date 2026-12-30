"""Three pipelines on which the tool at pilot-start gave a wrong answer or none.
The expected answers were written 2026-12-30, before the pipelines were first run."""
import functools
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from guard.__main__ import compare, report
from guard.causes import find_causes
from guard.definitions import is_stage_error
from guard.impact import measure_impact, show_complete, show_impact
from guard.recorder import record
from guard.replay import replay


@functools.lru_cache(maxsize=None)
def analysed(pipeline, stages="STAGES"):
    """Returns the folder, {stage: replay answer}, impact and {stage: effect in both directions}."""
    folder = Path(tempfile.mkdtemp())
    record(f"tests.{pipeline}", folder, stages)
    compare(folder)
    replayed, impact = replay(folder), measure_impact(folder)
    return folder, replayed, impact, {s["stage"]: s for s in impact["stages"]}


def changed(replayed):
    return {s["stage"]: s["kind"] for s in replayed["stages"] if s["kind"]}


def last_line(replayed, impact):
    return report("trial", replayed, [], impact).splitlines()[-1].strip()


# --- A: categories of a number type that old pandas cannot hold ---

def test_a_hour_categories_are_harmless():
    _, replayed, impact, stages = analysed("hours_pipeline")
    assert changed(replayed) == {"date_parts": "representation only", "one_hot": "representation only"}
    assert impact["upgrade"]["predictions_changed"] == 0
    assert {name: s["material"] for name, s in stages.items()} == {"date_parts": False, "one_hot": False}
    assert [c["predictions_changed"] for c in impact["combinations"]] == [0, 0, 0]
    assert last_line(replayed, impact).startswith("outcome: MINOR, fully silent")


def test_a_stage_that_only_passes_categories_on_is_not_called_changed():
    # Old would hand them on as int64 and new as int32, unless both are given the same input.
    _, replayed, _, _ = analysed("hours_pipeline", "WITH_FILTER")
    assert {s["stage"]: s["verdict"] for s in replayed["stages"]} == {
        "date_parts": "changed", "drop_night": "affected only", "one_hot": "changed", "train_and_predict": "not affected"}


# --- B: old and new predict different rows ---

def test_b_dropped_dates_are_material():
    folder, replayed, impact, stages = analysed("dropped_dates_pipeline")
    assert {s["stage"]: s["verdict"] for s in replayed["stages"]} == {
        "parse_dates": "changed", "drop_missing": "affected only", "split": "affected only",
        "train_and_predict": "affected only"}
    assert last_line(replayed, impact).startswith("outcome: MATERIAL, fully silent")
    assert {name: s["material"] for name, s in stages.items()} == {"parse_dates": True}
    [cause] = find_causes(folder)
    assert (cause["stage"], cause["status"], cause["setting"], cause["fix"]) == (
        "parse_dates", "confirmed", "to_datetime(format)", "to_datetime(format='mixed')")


def test_b_two_row_numbers_are_reported_separately():
    _, replayed, impact, _ = analysed("dropped_dates_pipeline")
    effect = impact["upgrade"]
    assert impact["total"] == 300  # predicted by old
    assert effect["rows_only_one"] > 0 and effect["total"] > 300
    assert effect["predictions_changed"] == effect["rows_only_one"] + effect["shared_changed"]
    shared = effect["total"] - effect["rows_only_one"]
    text = last_line(replayed, impact)
    assert f"{effect['rows_only_one']} rows predicted in only one version" in text
    assert f"{effect['shared_changed']} of {shared} shared rows changed" in text


# --- C: a stage input that old pandas cannot load at all ---

def test_c_a_limit_of_the_tool_is_never_material():
    _, replayed, impact, stages = analysed("unloadable_pipeline")
    assert changed(replayed) == {"to_seconds": "representation only"}
    assert impact["upgrade"]["predictions_changed"] == 0
    assert stages["to_seconds"]["material"] is None
    text = report("trial", replayed, [], impact) + show_impact(impact)
    assert "cannot be measured" in text and "ERROR" not in text
    assert last_line(replayed, impact).startswith("outcome: MINOR, fully silent")


def test_c_completeness_is_not_failed_by_a_limit_of_the_tool():
    _, _, impact, _ = analysed("unloadable_pipeline")
    assert impact["completeness"] == "cannot be measured"
    assert "datetime64[s]" in show_complete(impact) and "changed stage may be missing" not in show_complete(impact)


# --- The rule itself ---

@pytest.mark.parametrize("during,answer", [
    ("running the stage", True), ("running the worker", True),
    ("loading the stage", False), ("loading the input", False), ("saving the output", False)])
def test_only_errors_while_running_count_as_errors_of_the_stage(during, answer):
    assert is_stage_error({"during": during}) is answer
