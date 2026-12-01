"""Climate advocacy (Goldwert et al., 2026): participants of the control condition.

Source file (https://osf.io/wv7c3/): data/advocacy_data.csv
"""
from __future__ import annotations

import csv
from typing import Any

from ..prompt import Question
from .base import ORIGINAL, Dataset, is_missing, load_template, question_from, to_number


def first(row: dict[str, Any], *columns: str) -> str | None:
    """The first of these columns that has a value."""
    return next((str(row[column]).strip() for column in columns if not is_missing(row.get(column))), None)


class Advocacy(Dataset):
    name = "advocacy"
    outcomes = ("newsletter", "video", "petition", "letter", "march", "conversation", "pol_campaign",
                "pol_candidate", "bank", "donation", "flyless", "lessbeef")
    # Data column of each item.
    columns = {"newsletter_350": "newsletter1", "newsletter_ccl": "newsletter2", "share_climate_information": "video"}

    def __init__(self) -> None:
        self.template = load_template(self.name)
        self.questions = {name: question_from(spec) for name, spec in self.template["outcomes"].items()}

    def participants(self) -> dict[str, dict[str, Any]]:
        with (ORIGINAL / self.name / "data" / "advocacy_data.csv").open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        # The participant ID is the 1-based row number of the data file.
        return {f"{self.name}:{number}": row for number, row in enumerate(rows, start=1)
                if row["condName"] == "Control"}

    def category(self, row: dict[str, Any], column: str) -> str | None:
        """Education or income in words: from the survey answer or, without one, from the sample provider's record."""
        words = self.template["profile"][column]
        code = to_number(row.get(column))
        if code is not None and str(int(code)) in words["by_code"]:
            return words["by_code"][str(int(code))]
        return words["by_text"].get(str(row.get(words["text_column"])).strip())

    def profile(self, row: dict[str, Any]) -> str:
        ages = [to_number(row.get(column)) for column in ("Age", "Age_connect", "Age_prime")]
        age = next((value for value in ages if value is not None and 18 <= value <= 100), None)
        gender = first(row, "Gender", "Gender_connect", "Gender_prime", "Sex")
        noun = {"Male": "man", "Female": "woman"}.get(gender, "person")
        opening = f"An adult {noun} living in the US" if age is None else f"A {age:g}-year-old {noun} living in the US"
        region = str(row.get("Region", "")).strip()
        if region in self.template["profile"]["regions"]:
            opening += f" in the {region}"
        education = self.category(row, "Edu")
        if education:
            opening += f" with an education of {education}"

        answers = {"Party": first(row, "Party", "Party_connect"), "Income": self.category(row, "Income")}
        for column in ("Politics_Soc", "Politics_Econ", "MacArthur_SES"):
            value = to_number(row.get(column))
            answers[column] = None if value is None else f"{value:g}"
        clauses = [f"the person answered the question '{question}' as '{answers[column]}'"
                   for column, question in self.template["profile"]["questions"] if answers[column]]
        return opening + (" where " + ", ".join(clauses) if clauses else "") + "."

    def materials(self, row: dict[str, Any], outcome: str) -> str:
        return self.template["materials"]

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        return self.questions[outcome]

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        answers = {}
        for item in self.questions[outcome].items:
            value = to_number(row.get(self.columns.get(item.key, item.key)))
            if value is not None and outcome == "donation":
                value *= 10  # dollars out of $10, on the 0-100 scale of the question
            if value is None and outcome == "newsletter":
                value = 0.0  # the study counts an empty sign-up field as no sign-up
            if value is not None:
                answers[item.key] = int(value) if float(value).is_integer() else value
        return answers

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        keys = [item.key for item in self.questions[outcome].items]
        if any(key not in answers for key in keys):
            return None
        if outcome == "newsletter":  # 1 if the person signed up for either newsletter
            return float(any(answers[key] == 1 for key in keys))
        # One item per outcome; null (not applicable) leaves the outcome without a score.
        value = answers[keys[0]]
        return None if value is None else float(value)
