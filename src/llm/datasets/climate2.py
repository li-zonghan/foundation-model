"""Climate messages (Voelkel et al., 2026): control participants of the three neutral control conditions.

Source files (https://osf.io/2mcf8/): Data/CCC - Data - Recoded.csv, Data/CCC - Data - Deidentified.csv
"""
from __future__ import annotations

import csv
from statistics import mean
from typing import Any

from ..prompt import Question
from .base import ORIGINAL, Dataset, is_missing, load_template, question_from, to_number


class Climate2(Dataset):
    name = "climate2"
    outcomes = ("belief", "concern", "policies", "intent", "donation")

    def __init__(self) -> None:
        self.template = load_template(self.name)
        self.questions = {name: question_from(spec) for name, spec in self.template["outcomes"].items()}

    def participants(self) -> dict[str, dict[str, Any]]:
        folder = ORIGINAL / self.name / "Data"
        with (folder / "CCC - Data - Recoded.csv").open(newline="", encoding="utf-8-sig") as handle:
            recoded = list(csv.DictReader(handle))
        with (folder / "CCC - Data - Deidentified.csv").open(newline="", encoding="utf-8-sig") as handle:
            raw = list(csv.DictReader(handle))
        if len(recoded) != len(raw):
            raise ValueError("The two data files must have the same rows")
        rows = {}
        # The participant ID is the 1-based row number of the data files.
        for number, (recoded_row, raw_row) in enumerate(zip(recoded, raw), start=1):
            if recoded_row["ConditionR"] != "Control":
                continue
            if any(recoded_row[key] != raw_row[key] for key in ("StartDate", "EndDate", "Condition")):
                raise ValueError(f"The two data files are not aligned at row {number}")
            rows[f"{self.name}:{number}"] = {**recoded_row, "raw": raw_row}
        return rows

    def label(self, row: dict[str, Any], question: str) -> str | None:
        """The answer option a participant chose, in words (None if not answered)."""
        value = row["raw"].get(question)
        if is_missing(value):
            return None
        code = str(value).strip()
        return self.template["profile"]["labels"][question].get(code, code)

    def profile(self, row: dict[str, Any]) -> str:
        gender = {"Male": "man", "Female": "woman"}.get(self.label(row, "Gender"), "person")
        age = to_number(row.get("Age"))
        if age is None:
            opening = f"An adult {gender} living in the US"
        else:
            opening = f"A {age:g}-year-old {gender} living in the US"
        if not is_missing(row.get("Region")):
            opening += f" in the {row['Region']}"
        education = self.label(row, "Education")
        if education:
            opening += f" with an education of {education}"

        clauses = []
        race = self.label(row, "Race")
        if race:
            clauses.append("the person answered the question "
                           f"'{self.template['profile']['race_question']}' as '{race}'")
        # Party identification: the follow-up answer (strength or leaning) replaces the general answer.
        party = self.label(row, "ANES_Gen")
        follow_up = {"Republican": "ANES_Rep", "Democrat": "ANES_Dem", "Independent": "ANES_Ind"}.get(party or "")
        if follow_up and self.label(row, follow_up):
            party = self.label(row, follow_up)
        if party:
            article = "an" if party.lower().startswith("independent") else "a"
            clauses.append(f"the person usually thinks of themselves as {article} {party}")
        for question in ("Position_Abortion", "Position_Immigration", "Position_Guns", "Position_Taxes"):
            answer = self.label(row, question)
            if answer:
                clauses.append(f"the person indicated that '{answer}'")
        return opening + (" where " + ", ".join(clauses) if clauses else "") + "."

    def materials(self, row: dict[str, Any], outcome: str) -> str:
        return self.template["materials"][row["Condition"]]

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        return self.questions[outcome]

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        values = {item.key: row["raw"].get(item.key) for item in self.questions[outcome].items}
        return {key: int(float(value)) for key, value in values.items() if not is_missing(value)}

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        keys = [item.key for item in self.questions[outcome].items]
        if any(answers.get(key) is None for key in keys):
            return None
        if outcome == "belief":  # the third item is reverse-coded
            return mean([answers[keys[0]], answers[keys[1]], 100 - answers[keys[2]]])
        if outcome == "donation":
            # Six amounts in cents: five organizations and the amount kept. They must add up to 100.
            if sum(answers[key] for key in keys) != 100:
                return None
            return float(sum(answers[key] for key in keys[:5]))
        return mean(answers[key] for key in keys)
