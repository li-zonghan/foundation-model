"""Policy persuasion (Broockman et al., 2024): participants assigned once to the control condition.

Source file (https://osf.io/zfh3y/): BKCM_Replication.zip. Two members of the archive are read:
`long_survey_experiment_data.csv` (one row per participant and survey round) and `raw.Rds` (the questionnaire
answers in the participants' own words).
"""
from __future__ import annotations

import csv
import io
import zipfile
from collections import Counter
from typing import Any

from ..prompt import Question, number
from .base import ORIGINAL, Dataset, is_missing, load_template, question_from, read_r, to_number

ROUNDS = "mass data and code/data/intermediate/long_survey_experiment_data.csv"
ANSWERS = "mass data and code/data/raw/raw.Rds"
ANSWER_COLUMNS = ("age", "gender", "region", "hhi", "background_ideol", "rate_finance", "your_religion",
                  "religiosity", "sdo_rwa_1", "sdo_rwa_2", "sdo_rwa_3", "sdo_rwa_4")


class Persuade(Dataset):
    name = "persuade"
    outcomes = ("pooled_support",)

    def __init__(self) -> None:
        self.template = load_template(self.name)

    def participants(self) -> dict[str, dict[str, Any]]:
        with zipfile.ZipFile(ORIGINAL / self.name / "BKCM_Replication.zip") as archive:
            with archive.open(ROUNDS) as handle:
                rounds = list(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")))
            table = read_r(archive.read(ANSWERS))
        # One list per column, with None for a missing value.
        answers = {column: [None if value != value else value for value in table[column].tolist()]
                   for column in (*ANSWER_COLUMNS, "political_party")}
        # The participant id of the study is the row number in raw.Rds after the study's own exclusion of
        # participants without a recorded party (`political_party`).
        kept = [index for index, party in enumerate(answers["political_party"]) if party is not None]
        control = [row for row in rounds if row["treatgroup"].strip().lower() == "control"]
        times = Counter(row["id"] for row in control)
        rows = {}
        # Keep participants with exactly one control round and a Support/Oppose answer in that round.
        for row in control:
            if times[row["id"]] != 1 or is_missing(row["message_position"]):
                continue
            index = kept[int(row["id"]) - 1]
            raw = {column: answers[column][index] for column in ANSWER_COLUMNS}
            if raw["age"] != to_number(row["age"]):
                raise ValueError(f"The two data files are not aligned at participant {row['id']}")
            rows[f"{self.name}:{int(row['id'])}"] = {**row, "raw": raw}
        return rows

    def profile(self, row: dict[str, Any]) -> str:
        raw = {key: value.strip() if isinstance(value, str) else value for key, value in row["raw"].items()}
        questions, codes = self.template["profile"]["questions"], self.template["profile"]["codes"]
        labels = self.template["profile"]["labels"]

        def label(group: str, code: float | None) -> str | None:
            return None if code is None else labels[group].get(number(code))

        gender = {1: "man", 2: "woman"}.get(raw["gender"], "person")
        if raw["age"] is None:
            opening = f"An adult {gender} living in the United States"
        else:
            opening = f"A {number(raw['age'])}-year-old {gender} living in the United States"
        if label("region", raw["region"]):
            opening += f" in the {label('region', raw['region'])}"
        college = to_number(row["college_recoded"])
        if college == 1:
            opening += " who has completed a bachelor's degree or higher"
        elif college == 0:
            opening += " who has not completed a bachelor's degree"

        clauses = []
        # Race or ethnicity: the first group in the template's order that applies.
        race = next((text for column, text in labels["race_ethnicity"] if to_number(row[column]) == 1), None)
        if race:
            clauses.append(f"the person described their race or ethnicity as '{race}'")
        if label("household_income", raw["hhi"]):
            clauses.append(f"the person reported annual household income {label('household_income', raw['hhi'])}")

        def answered(column: str) -> str:
            # Coded answers are shown with their number on the response scale, e.g. 'Good (2)'.
            answer = raw[column]
            if column in codes:
                answer = f"{answer} ({codes[column][answer]})"
            return f"the person answered the question '{questions[column]}' as '{answer}'"

        if raw["background_ideol"]:
            clauses.append(answered("background_ideol"))
        party = label("party", to_number(row["partisanship_recoded"]))
        if party:
            clauses.append(f"the person described their party identification as '{party}'")
        if raw["rate_finance"]:
            clauses.append(answered("rate_finance"))
        if raw["your_religion"]:
            clauses.append(f"the person reported their religion as '{labels['religion'][raw['your_religion']]}'")
        clauses += [answered(column) for column in ("religiosity", "sdo_rwa_1", "sdo_rwa_2", "sdo_rwa_3", "sdo_rwa_4")
                    if raw[column]]
        return opening + (", where " + ", ".join(clauses) if clauses else "") + "."

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        # One item; its wording names the policy this participant was asked about.
        spec = self.template["outcomes"][outcome]
        return question_from({"items": [{**spec["item"], "text": spec["questions"][row["wording"].strip()]}]})

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        return {"support": int(float(row["message_position"]))}

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        return None if answers.get("support") is None else float(answers["support"])
