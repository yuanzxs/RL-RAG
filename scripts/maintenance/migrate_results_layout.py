"""Move legacy flat result files into topic folders without overwriting data.

Run once from the project root with:
    .venv/Scripts/python.exe -B scripts/maintenance/migrate_results_layout.py

The original ten-question answer run becomes val_primary_run01. New calls can
use a different --run-id, so their cache and scores remain independent.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.file_path import ANSWER_RUNS_DIR, RESULTS_DIR, result_path


def checked_move(source: Path, destination: Path, root: Path) -> None:
    """Move one file only after checking both paths and destination uniqueness."""
    resolved_root = root.resolve()
    if not source.resolve().is_relative_to(resolved_root):
        raise ValueError(f"Source leaves the results directory: {source}")
    if not destination.resolve().is_relative_to(resolved_root):
        raise ValueError(f"Destination leaves the results directory: {destination}")
    if destination.exists():
        raise FileExistsError(f"Refusing to replace an existing result: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)


def old_table_destination(filename: str) -> Path:
    """Drop legacy day prefixes before routing answer or other old reports."""
    normalized = re.sub(r"^day\d+_", "", filename)
    run01_names = {
        "preview_val_primary.csv": "preview_val_primary.csv",
        "answer_val_summary.csv": "answer_val_summary.csv",
        "answer_val_questions.csv": "answer_val_questions.csv",
    }
    if normalized in run01_names:
        return ANSWER_RUNS_DIR / "val_primary_run01" / run01_names[normalized]
    return result_path(normalized)


def remove_empty_legacy_dirs(directory: Path, root: Path) -> None:
    """Remove only empty old directories after validating their resolved paths."""
    if not directory.is_dir():
        return
    resolved_root = root.resolve()
    for path in sorted(directory.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.is_dir() and path.resolve().is_relative_to(resolved_root):
            try:
                path.rmdir()
            except OSError:
                pass
    if directory.resolve().is_relative_to(resolved_root):
        try:
            directory.rmdir()
        except OSError:
            pass


def main() -> None:
    """Migrate all legacy tables and the first answer cache idempotently."""
    tables = RESULTS_DIR / "tables"
    answers = RESULTS_DIR / "answers"
    moved = 0
    if tables.is_dir():
        for source in sorted(tables.iterdir()):
            if source.is_file():
                checked_move(source, old_table_destination(source.name), RESULTS_DIR)
                moved += 1
    old_summary = answers / "val_primary_answers.csv"
    if old_summary.is_file():
        checked_move(old_summary, ANSWER_RUNS_DIR / "val_primary_run01" / old_summary.name, RESULTS_DIR)
        moved += 1
    old_cache = answers / "cache"
    if old_cache.is_dir():
        for source in sorted(old_cache.rglob("*.json")):
            target = ANSWER_RUNS_DIR / "val_primary_run01" / "cache" / source.relative_to(old_cache)
            checked_move(source, target, RESULTS_DIR)
            moved += 1
    for directory in (tables, answers, RESULTS_DIR / "figures"):
        remove_empty_legacy_dirs(directory, RESULTS_DIR)
    print(f"Moved {moved} result files; prior answer run is val_primary_run01")


if __name__ == "__main__":
    main()
