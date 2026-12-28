"""Record pipelines in old and new, compare them, and print one table for each.

Usage:  python -m guard cases.dates cases.kmeans ...

The evidence is kept in evidence/<pipeline>/ (not stored in Git).
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from guard.environments import python_path
from guard.recorder import record
from guard.worker import PROJECT, one_thread


def compare(folder):
    """Run the comparator in the new environment and return its result."""
    done = subprocess.run([str(python_path("new")), "-m", "guard.compare", str(Path(folder).resolve())],
                          cwd=PROJECT, env=one_thread(), capture_output=True, text=True, errors="replace")
    if done.returncode != 0:
        raise RuntimeError(f"comparison failed:\n{done.stderr}")
    return json.loads((Path(folder) / "comparison.json").read_text(encoding="utf-8"))


def show(name, stages):
    """One table: every stage in order, with one line per difference."""
    lines = [name, f"  {'stage':20s}{'result':21s}{'normal variation':18s}{'warnings old/new':18s}difference old -> new"]
    for number, stage in enumerate(stages, start=1):
        varies = "yes" if stage["normal_variation"] else "none"
        warned = f"{len(stage['warnings']['old'])} / {len(stage['warnings']['new'])}"
        details = [f"{d['item']}, {d['what']}: {d['detail']}" for d in stage["differences"]] or ["-"]
        lines.append(f"{number} {stage['stage']:20s}{stage['label']:21s}{varies:18s}{warned:18s}{details[0]}")
        lines += [" " * 79 + detail for detail in details[1:]]
    for number, stage in enumerate(stages, start=1):
        lines += [f"  varies between runs of {d['version']}, stage {number}: {d['item']}, {d['what']}: {d['detail']}"
                  for d in stage["normal_variation"]]
        lines += [f"  warning, stage {number}, {version}: {w['category']}: {w['message']}"
                  for version, warnings in stage["warnings"].items() for w in warnings]
    return "\n".join(lines)


def record_and_compare(pipeline):
    folder = PROJECT / "evidence" / pipeline
    record(pipeline, folder)
    return compare(folder)


def main(pipelines):
    if not pipelines:
        sys.exit(__doc__)
    with ThreadPoolExecutor(2) as pool:  # two pipelines at a time, four processes each
        for pipeline, stages in zip(pipelines, pool.map(record_and_compare, pipelines)):
            print(show(pipeline, stages), end="\n\n", flush=True)
    print("A stage may differ only because its input differs. This table does not say which stage caused a change.")


if __name__ == "__main__":
    main(sys.argv[1:])
