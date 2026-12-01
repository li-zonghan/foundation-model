"""Climate intervention tournament, US sample (Vlasceanu et al., 2024): US participants in the control condition.

Source file (https://osf.io/ytf89/): ClimateManylabs_Data/cleaned_notimers/data_notimers.csv
"""
from __future__ import annotations

import csv
from statistics import mean
from typing import Any

from ..prompt import Question
from .base import ORIGINAL, Dataset, is_missing, load_template, question_from, to_number

# One column per page of the tree task: 1 if the participant completed that page.
TREE_PAGES = tuple(f"WEPT{page}confirm" for page in range(1, 9))


class ClimateLLM(Dataset):
    name = "climateLLM"
    outcomes = ("belief", "policy", "trees")

    def __init__(self) -> None:
        self.template = load_template(self.name)
        self.questions = {name: question_from(spec) for name, spec in self.template["outcomes"].items()}

    def participants(self) -> dict[str, dict[str, Any]]:
        path = ORIGINAL / self.name / "ClimateManylabs_Data" / "cleaned_notimers" / "data_notimers.csv"
        # The file is not valid UTF-8 (other countries' text answers); the columns used here are plain ASCII.
        with path.open(newline="", encoding="latin-1") as handle:
            # The participant ID is the 1-based row number of the data file.
            return {f"{self.name}:{row_number}": row
                    for row_number, row in enumerate(csv.DictReader(handle), start=1)
                    if row["condName"].strip() == "Control" and row["country"].strip().lower() == "usa"}

    def profile(self, row: dict[str, Any]) -> str:
        labels, questions = self.template["profile"]["labels"], self.template["profile"]["questions"]
        country = row["country"]
        age = to_number(row.get("Age"))
        gender = labels["Gender"].get(str(to_number(row.get("Gender"))), "person")
        opening = f"A {age}-year-old {gender}" if age else f"A {gender}"
        opening += f" living in {country}"
        education = labels["Education.2"].get(str(to_number(row.get("Education.2"))))
        if education:
            opening += f" with an education of {education}"

        clauses = []
        for column in ("MacArthur_SES", "Politics2_1", "Politics2_9", "Indirect_SES", "PerceivedSciConsensu_1"):
            if column == "Indirect_SES":
                # Household possessions: the answer is a comma-separated list of option codes.
                codes = [] if is_missing(row.get(column)) else [code.strip() for code in row[column].split(",")]
                owned = [labels[column][code] for code in codes if code in labels[column]]
                if owned:
                    clauses.append(f"the person indicated they own/have access to: {', '.join(owned)}")
            elif (value := to_number(row.get(column))) is not None:
                question = questions[column].replace("{country}", country)
                clauses.append(f"the person answered the question '{question}' as '{value}'")
        return opening + (" where " + ", ".join(clauses) if clauses else "") + "."

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        return self.questions[outcome]

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        if outcome == "trees":
            # Pages completed: the pages are offered one after another, so count up to the first page not completed.
            pages = 0
            while pages < len(TREE_PAGES) and to_number(row.get(TREE_PAGES[pages])) == 1:
                pages += 1
            return {"trees": pages}
        values = {item.key: to_number(row.get(item.key)) for item in self.questions[outcome].items}
        # A policy without a rating counts as the "does not apply" answer (None).
        return {key: value for key, value in values.items() if value is not None or outcome == "policy"}

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        values = [answers.get(item.key) for item in self.questions[outcome].items]
        if outcome == "policy":
            # Mean of the policies that were rated; policies answered "does not apply" (null) are left out.
            values = [value for value in values if value is not None]
            return mean(values) if values else None
        if any(value is None for value in values):
            return None
        return float(values[0]) if outcome == "trees" else mean(values)
