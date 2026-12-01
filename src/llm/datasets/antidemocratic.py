"""Antidemocratic attitudes (Voelkel et al., 2024): Democrats and Republicans in the null control condition.

Source file (https://osf.io/2sv7p/): Data/SDC - Data - Anonymized.csv
"""
from __future__ import annotations

import csv
from statistics import mean
from typing import Any

from ..prompt import Question
from .base import ORIGINAL, Dataset, is_missing, load_template, question_from, to_number


class Antidemocratic(Dataset):
    name = "antidemocratic"
    outcomes = ("PA_Out", "PA_DG", "ADA", "SPV")

    def __init__(self) -> None:
        self.template = load_template(self.name)
        # The items name the participant's own party and the other party: one wording per party.
        self.specs = self.template["outcomes"]
        self.questions = {party: {name: question_from(spec) for name, spec in specs.items()}
                          for party, specs in self.specs.items()}

    def participants(self) -> dict[str, dict[str, Any]]:
        path = ORIGINAL / self.name / "Data" / "SDC - Data - Anonymized.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            # The participant ID is the 1-based row number of the data file.
            return {f"{self.name}:{row_number}": row
                    for row_number, row in enumerate(csv.DictReader(handle), start=1)
                    if row["Inparty_Person"] in ("Democrat", "Republican") and row["Condition"] == "Null_Control"}

    def profile(self, row: dict[str, Any]) -> str:
        words, questions = self.template["profile"], self.template["profile"]["questions"]
        labels = words["labels"]
        # Words of the opening; the entry "" is the wording for a participant without an answer.
        gender = words["gender"].get(row["Gender"], words["gender"][""])
        education = words["education"].get(row["Education"], words["education"][""])
        age = to_number(row["Age"])
        if age is not None and 1900 <= age <= 2022:
            age = 2022 - age  # a year of birth instead of an age
        if age is not None and 18 <= age <= 100:
            opening = f"A {age:g}-year-old {gender} living in the US with {education}"
        else:
            opening = f"An adult {gender} living in the US with {education}"

        def answered(question: str, answer: Any) -> str:
            return f"the person answered the question '{questions[question]}' as '{answer}'"

        clauses = []
        if not is_missing(row["Gender"]):
            clauses.append(answered("Gender", labels["Gender"].get(row["Gender"], row["Gender"])))
        races = [label for column, label in labels["Race"].items() if row[column] == "1"]
        if races:
            clauses.append(answered("Race", ", ".join(races)))
        if not is_missing(row["Ideology"]):
            clauses.append(answered("Ideology", to_number(row["Ideology"])))
        # Party identification and the follow-up question the participant was asked.
        for question in ("Party_Gen", "Party_Rep", "Party_Dem", "Party_Ind"):
            if row[question] in labels[question]:
                clauses.append(answered(question, labels[question][row[question]]))
        party = row["Inparty_Person"]
        clauses.append(f"the person's in-party was classified as '{party}'")
        if not is_missing(row["PI_Pre_5"]):
            clauses.append(answered("PI_Pre", to_number(row["PI_Pre_5"])).replace("{inparty}", party))
        return opening + " where " + ", ".join(clauses) + "."

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        return self.questions[row["Inparty_Person"]][outcome]

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        items = self.specs[row["Inparty_Person"]][outcome]["items"]
        return {item["key"]: to_number(row[item["column"]]) for item in items if not is_missing(row[item["column"]])}

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        values = [answers.get(item.key) for item in self.question(row, outcome).items]
        if any(value is None for value in values):
            return None
        if outcome == "PA_Out":  # animosity = 100 minus the warmth felt toward the other party
            return float(100 - values[0])
        if outcome == "PA_DG":   # animosity = cents not given to the other participant, out of 50, on a 0-100 scale
            return float((50 - values[0]) * 2)
        return mean(values)
