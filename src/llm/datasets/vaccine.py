"""Vaccination intentions (Allen et al., 2024): control participants of Experiment 1 and Experiment 2.

Source files (https://osf.io/68mn9/): data/experiment1_data_cleaned.tsv, data/experiment2_data_cleaned.tsv
"""
from __future__ import annotations

import csv
from statistics import mean
from typing import Any

from ..prompt import Question, number
from .base import ORIGINAL, Dataset, is_missing, load_template, question_from


class Vaccine(Dataset):
    """Shared by the two experiments; they differ in the data file, the control conditions and some wording."""

    outcomes = ("post_vax_index",)
    file: str  # data file of the experiment

    def __init__(self) -> None:
        self.template = load_template(self.name)
        # The six vaccination-intention items in questionnaire order. Each participant was asked a subset.
        self.items = question_from(self.template["outcomes"]["post_vax_index"]).items

    def is_control(self, condition: str) -> bool:
        raise NotImplementedError

    def participants(self) -> dict[str, dict[str, Any]]:
        with (ORIGINAL / self.name / "data" / self.file).open(newline="", encoding="utf-8-sig") as handle:
            table = list(csv.DictReader(handle, delimiter="\t"))
        # The participant ID is the 1-based row number of the data file.
        return {f"{self.name}:{row_number}": row for row_number, row in enumerate(table, start=1)
                if self.is_control(row["vax_treat"])}

    def profile(self, row: dict[str, Any]) -> str:
        words = self.template["profile"]
        gender = words["gender"].get(str(float(row["gender"])), "person")
        opening = f"A {number(row['age'])}-year-old {gender} living in the US"
        politics = words["political_preference"][str(float(row["polpref_num"]))]
        clauses = [f"the person described their political preference as '{politics}'"]
        # Vaccination status of the participant and their children; questions that did not apply are left out.
        for column, question in words["questions"].items():
            if not is_missing(row.get(column)):
                clauses.append(f"the person answered the question '{question}' as '{row[column].strip()}'")
        return opening + " where " + ", ".join(clauses) + "."

    def materials(self, row: dict[str, Any], outcome: str) -> str:
        return self.template["materials"]

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        # Only the items this participant was asked, i.e. the items with an answer in the data.
        return Question(items=tuple(item for item in self.items if not is_missing(row.get(item.key))))

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        return {item.key: int(float(row[item.key])) for item in self.question(row, outcome).items}

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        # The outcome is the mean of the items the participant was asked.
        keys = [item.key for item in self.question(row, outcome).items]
        if not keys or any(answers.get(key) is None for key in keys):
            return None
        return float(mean(answers[key] for key in keys))


class Vaccine1(Vaccine):
    name = "vaccine1"
    file = "experiment1_data_cleaned.tsv"

    def is_control(self, condition: str) -> bool:
        return condition == "0"


class Vaccine2(Vaccine):
    name = "vaccine2"
    file = "experiment2_data_cleaned.tsv"

    def is_control(self, condition: str) -> bool:
        # Ten control conditions, pooled.
        return condition.startswith("control_")
