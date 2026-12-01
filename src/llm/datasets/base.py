"""What every dataset module provides, and helpers they share.

A dataset module reads the control participants from the original study files, which are not part of this
repository (see data/README.md for the sources). Put each study's files under `data/original/<dataset>/` with the
names they have in the source repository, or set FOUNDATION_ORIGINAL_DATA to the folder that holds them.

The question wording, response scales and control materials of each dataset are in `templates/<dataset>.json`.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from ..prompt import Example, Item, Question, Task, number

REPOSITORY = Path(__file__).resolve().parents[3]
ORIGINAL = Path(os.environ.get("FOUNDATION_ORIGINAL_DATA", REPOSITORY / "data" / "original"))
TEMPLATES = Path(__file__).resolve().parent / "templates"
MISSING = {"", "na", "nan", "none", "null"}


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().casefold() in MISSING
    return isinstance(value, float) and math.isnan(value)


def to_number(value: Any) -> int | float | None:
    """Parse a numeric cell as int (for whole numbers) or float, or None if missing or non-numeric."""
    if is_missing(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return int(result) if result.is_integer() else result


def load_template(name: str) -> dict[str, Any]:
    return json.loads((TEMPLATES / f"{name}.json").read_text(encoding="utf-8"))


def read_r(source: Path | bytes):
    """A table saved by R (.Rds or .Rdata) as a pandas DataFrame. Needs the `pyreadr` package."""
    import pyreadr
    if isinstance(source, bytes):  # a member of an archive: pyreadr reads from a file
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.Rds"
            path.write_bytes(source)
            tables = pyreadr.read_r(str(path))
    else:
        tables = pyreadr.read_r(str(source))
    if len(tables) != 1:
        raise ValueError("Expected a file with one table")
    return next(iter(tables.values()))


def question_from(spec: dict[str, Any]) -> Question:
    items = tuple(
        Item(key=item["key"], text=item["text"], minimum=item.get("minimum"), maximum=item.get("maximum"),
             labels=tuple((value, label) for value, label in item.get("labels", [])),
             integer=item.get("integer", True), null_label=item.get("null_label", ""), label=item.get("label", ""),
             context=item.get("context", ""))
        for item in spec["items"]
    )
    return Question(items=items, intro=spec.get("intro", ""), outro=spec.get("outro", ""))


class Dataset:
    """Interface of a dataset module.

    name          dataset name used in data/responses and data/models
    outcomes      outcome names, as in data/models/errors.csv.gz
    participants  {participant_id: row} for the control participants
    profile       the participant's background in words
    materials     what the participant saw before the questions ("" if nothing)
    question      the items of one outcome, in the wording this participant saw
    observed      the participant's own answers {item key: answer}; items without an answer are left out, and
                  None stands for a "not applicable" answer
    score         outcome value from the answers to the items, by the original study's scoring rule;
                  None if the answers cannot be scored
    task          a task the participant did before the questions and that the model completes in a first turn
                  (None for most datasets)
    """

    name: str
    outcomes: tuple[str, ...]

    def participants(self) -> dict[str, dict[str, Any]]:
        raise NotImplementedError

    def profile(self, row: dict[str, Any]) -> str:
        raise NotImplementedError

    def materials(self, row: dict[str, Any], outcome: str) -> str:
        return ""

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        raise NotImplementedError

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        raise NotImplementedError

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        raise NotImplementedError

    def task(self, row: dict[str, Any]) -> Task | None:
        return None

    def example_note(self, row: dict[str, Any], outcome: str) -> str:
        return ""

    def example(self, row: dict[str, Any], outcome: str) -> Example:
        """This participant as a few-shot example: the profile and the observed answers, each labelled with the
        item wording and given as the number the response format asks for."""
        answers = self.observed(row, outcome)
        return Example(
            profile=self.profile(row),
            answers=tuple((item.label or item.text, "null" if answers[item.key] is None else number(answers[item.key]))
                          for item in self.question(row, outcome).items if item.key in answers),
            note=self.example_note(row, outcome),
        )
