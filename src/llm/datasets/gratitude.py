"""Gratitude (Coles et al., 2026): US participants of the three control conditions.

Source file (https://osf.io/ae385/): data/final-data/GlobalGratitude_Final_Cleaned.Rds

Participants of the two writing control conditions (events, int.events) listed five events of the past day before
the questionnaire; the model does this task first, in a turn of its own (see `task`). Participants of the third
control condition (measure) went directly to the questionnaire.
"""
from __future__ import annotations

from statistics import mean
from typing import Any

from ..prompt import Question, Task
from .base import ORIGINAL, Dataset, is_missing, load_template, question_from, read_r

CONTROL_CONDITIONS = ("measure", "events", "int.events")


class Gratitude(Dataset):
    name = "gratitude"
    outcomes = ("positive_affect", "negative_affect", "optimism", "envy", "indebtedness", "life_satisfaction")

    def __init__(self) -> None:
        self.template = load_template(self.name)
        self.questions = {name: question_from(spec) for name, spec in self.template["outcomes"].items()}

    def participants(self) -> dict[str, dict[str, Any]]:
        table = read_r(ORIGINAL / self.name / "data" / "final-data" / "GlobalGratitude_Final_Cleaned.Rds")
        usa = table[table["lab"].astype(str).str.startswith("USA_")].reset_index(drop=True)
        rows = {}
        # The participant ID is the 1-based position among the US participants of the data file.
        for position, row in enumerate(usa.to_dict("records"), start=1):
            row["condition"] = str(row["condition"]).strip()
            if row["condition"] not in CONTROL_CONDITIONS:
                continue
            # Ages outside 18-100 and years of education outside 0-30 are treated as missing. The site USA_02b
            # asked about education in categories, not in years, so its answers are not used.
            if not is_missing(row["age"]) and not 18 <= row["age"] <= 100:
                row["age"] = None
            if not is_missing(row["education"]) and (not 0 <= row["education"] <= 30 or row["lab"] == "USA_02b"):
                row["education"] = None
            rows[f"{self.name}:{position}"] = row
        return rows

    def label(self, row: dict[str, Any], question: str) -> str | None:
        """The answer option a participant chose, in words (None if not answered)."""
        value = row.get(question)
        if is_missing(value):
            return None
        return self.template["profile"]["labels"][question].get(f"{float(value):g}")

    def profile(self, row: dict[str, Any]) -> str:
        questions = self.template["profile"]["questions"]
        sex = self.label(row, "sex")
        noun = {"Male": "man", "Female": "woman"}.get(sex, "person")
        if is_missing(row["age"]):
            opening = f"An adult {noun} living in the US"
        else:
            opening = f"A {row['age']:g}-year-old {noun} living in the US"
        if not is_missing(row["education"]):
            opening += f" with an education of {row['education']:g} years of formal education"

        answers = []  # (question, answer in words)
        if sex not in (None, "Male", "Female"):  # man and woman are already said in the opening
            answers.append(("sex", sex))
        answers.append(("social_class", self.label(row, "social_class")))
        answers.append(("marital_status", self.label(row, "marital_status")))
        answers.append(("grow_up", self.label(row, "grow_up")))
        for question in ("elementary", "middle", "high"):  # number of moves at three ages; 5 stands for 5 or more
            moves = row[question]
            answers.append((question, None if is_missing(moves) else "5+" if moves >= 5 else f"{moves:g}"))
        for question in ("belief_in_god", "religion_6", "religion_1"):
            answers.append((question, self.label(row, question)))

        clauses = []
        for question, answer in answers:
            if answer is None:
                continue
            if question == "marital_status":
                clauses.append(f"the person's current marital status is '{answer}'")
            elif question == "grow_up":
                clauses.append(f"the person grew up in '{answer}'")
            else:
                clauses.append(f"the person answered the question '{questions[question]}' as '{answer}'")
        return opening + (" where " + ", ".join(clauses) if clauses else "") + "."

    def materials(self, row: dict[str, Any], outcome: str) -> str:
        """The instructions of the writing task; nothing for participants who went directly to the questionnaire."""
        return self.template["materials"].get(row["condition"], "")

    def task(self, row: dict[str, Any]) -> Task | None:
        """The writing task, which the model completes as this person before it is asked the questions."""
        if row["condition"] not in self.template["materials"]:
            return None
        task = self.template["task"]
        return Task(instruction=task["instruction"],
                    response_format="Respond in the following JSON format only, with no additional text:\n"
                                    + task["entries_format"][row["condition"]])

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        return self.questions[outcome]

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        values = {item.key: row.get(item.key) for item in self.questions[outcome].items}
        return {key: int(value) if float(value).is_integer() else float(value)
                for key, value in values.items() if not is_missing(value)}

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        """The composite is the mean of its items."""
        keys = [item.key for item in self.questions[outcome].items]
        if any(answers.get(key) is None for key in keys):
            return None
        return mean(float(answers[key]) for key in keys)

    def example_note(self, row: dict[str, Any], outcome: str) -> str:
        """The condition of the example participant; what they wrote in the task is not in the data."""
        return self.template["example_note"][row["condition"]]
