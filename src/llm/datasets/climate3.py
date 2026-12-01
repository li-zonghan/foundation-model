"""Climate action (Sinclair et al., 2025): participants of the control condition.

Source files (https://osf.io/x9c6j/): data/demographics_data.csv, data/other_dvs_data.csv, data/actions_data.csv,
data/petitions_data.csv. Each file has one row per participant and answer.
"""
from __future__ import annotations

import csv
from statistics import mean
from typing import Any

from ..prompt import Example, Question, number
from .base import ORIGINAL, Dataset, is_missing, load_template, question_from

BACKGROUND = ("age", "gender", "race_ethnicity", "hispanic_latinx", "ses_degree", "ses_income_household",
              "ses_savings", "ses_subjective")
POLITICS = ("affiliation", "ideology", "party")


class Climate3(Dataset):
    name = "climate3"
    outcomes = ("self_efficacy", "action_env_impact_mean", "petition_any_signed", "donated",
                "climate_cause_human_majority")

    def __init__(self) -> None:
        self.template = load_template(self.name)
        self.questions = {name: question_from(spec) for name, spec in self.template["outcomes"].items()}

    def control(self, filename: str) -> list[dict[str, Any]]:
        """Rows of the control condition; a missing value is returned as None."""
        with (ORIGINAL / self.name / "data" / filename).open(newline="", encoding="utf-8-sig") as handle:
            rows = [record for record in csv.DictReader(handle) if record["group"] == "control"]
        for record in rows:
            if is_missing(record["value"].strip()):
                record["value"] = None
        return rows

    def participants(self) -> dict[str, dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for record in self.control("demographics_data.csv"):
            row = rows.setdefault(record["SID"], {"background": {}, "answers": {}, "petitions": []})
            name, value = record["scale_name"], record["value"]
            if value is None:
                continue
            if name == "race_ethnicity":  # one row per group the participant selected
                row["background"][name] = sorted(set(row["background"].get(name, [])) | {value})
            elif name in BACKGROUND:
                row["background"][name] = value
        for record in self.control("other_dvs_data.csv"):
            row, name, item, value = rows[record["SID"]], record["scale_name"], record["item"], record["value"]
            if value is None:
                continue
            if name == "politics" and item in POLITICS:
                row["background"]["politics_" + item] = value
            elif name == "self_efficacy" and item == "mean":
                # The source data hold the scale mean only, not the answers to the four items.
                row["self_efficacy_mean"] = float(value)
            elif name == "climate_change_cause":
                row["answers"]["climate_change_cause"] = int(float(value))
        for record in self.control("actions_data.csv"):
            row, name, item, value = rows[record["SID"]], record["scale_name"], record["item"], record["value"]
            if value is None:
                continue
            if name == "action_env_impact":
                row["answers"][item] = int(float(value))
            elif name == "action_current" and item == "donate":
                row["answers"]["donation_dollars"] = float(value)
        # Each participant saw three of the ten petitions. The data store the answer as a word (yes, no, ...);
        # it is kept as the number of that option in the questionnaire.
        codes = self.template["outcomes"]["petition_any_signed"]["answer_codes"]
        for record in self.control("petitions_data.csv"):
            if record["scale_name"] == "petition_sign":
                row = rows[record["SID"]]
                row["petitions"].append(int(record["item"]))
                if record["value"] is not None:
                    row["answers"][f"petition_{record['item']}"] = codes[record["value"]]
        return dict(sorted(rows.items()))

    def profile(self, row: dict[str, Any]) -> str:
        x, text = row["background"], self.template["profile"]
        gender = {"Man": "man", "Woman": "woman"}.get(x.get("gender"), "person")
        opening = f"A {float(x['age']):g}-year-old {gender}" if "age" in x else f"An adult {gender}"
        opening += " living in the US"
        if "ses_degree" in x:
            opening += f" with an education of {x['ses_degree']}"

        clauses = []
        # Other gender answers are quoted; then the remaining background questions in a fixed order.
        for name, question in text["questions"].items():
            if name not in x or (name == "gender" and gender != "person"):
                continue
            answer = "; ".join(x[name]) if isinstance(x[name], list) else x[name]
            answer = text["labels"].get(name, {}).get(answer, answer)
            clauses.append(f"the person answered the question '{question}' as '{answer}'")
        if "politics_party" in x:
            party = text["labels"]["politics_party"].get(x["politics_party"], x["politics_party"])
            article = "an" if party.lower().startswith("independent") else "a"
            clauses.append(f"the person usually thinks of themselves as {article} {party}")
        return opening + (" where " + ", ".join(clauses) if clauses else "") + "."

    def materials(self, row: dict[str, Any], outcome: str) -> str:
        return self.template["materials"]

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        question = self.questions[outcome]
        if outcome != "petition_any_signed":
            return question
        # Only the participant's own three petitions, in the order of the petition numbers.
        shown = {f"petition_{petition}" for petition in row["petitions"]}
        return Question(items=tuple(item for item in question.items if item.key in shown), intro=question.intro)

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        """The participant's answers to the items. Empty for self-efficacy: the source data hold only its mean."""
        return {item.key: row["answers"][item.key] for item in self.question(row, outcome).items
                if item.key in row["answers"]}

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        values = [answers.get(item.key) for item in self.question(row, outcome).items]
        if outcome == "action_env_impact_mean":  # mean of the rated actions
            values = [value for value in values if value is not None]
            return mean(values) if values else None
        if any(value is None for value in values):
            return None
        if outcome == "self_efficacy":  # the second and fourth statements are reverse-coded (1-5 scale)
            return mean([values[0], 6 - values[1], values[2], 6 - values[3]])
        if outcome == "petition_any_signed":  # signed at least one of the three petitions
            return float(1 in values)
        if outcome == "donated":  # donated any amount
            return float(values[0] > 0)
        return float(values[0] in (4, 5))  # mostly or entirely human processes

    def example(self, row: dict[str, Any], outcome: str) -> Example:
        """Self-efficacy examples show the scale mean in one line, the only self-efficacy value in the source data."""
        if outcome != "self_efficacy":
            return super().example(row, outcome)
        label = self.template["outcomes"][outcome]["mean_label"]
        return Example(profile=self.profile(row), answers=((label, number(row["self_efficacy_mean"])),))
