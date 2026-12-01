"""Depression (Kaveladze et al., 2026): participants of the passive control condition, baseline survey.

Source files (https://osf.io/agvh6/): Data for Analyses/utw_allvars_analytic_sample_(n=7505).csv,
Data for Analyses/demogs_before_impute.Rdata
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..prompt import Question, number
from .base import ORIGINAL, Dataset, is_missing, load_template, question_from, read_r


class Depression(Dataset):
    name = "depression"
    outcomes = ("phq9", "pathways", "fats")

    def __init__(self) -> None:
        self.template = load_template(self.name)
        self.questions = {name: question_from(spec) for name, spec in self.template["outcomes"].items()}

    def participants(self) -> dict[str, dict[str, Any]]:
        folder = ORIGINAL / self.name / "Data for Analyses"
        # The study's analytic sample says who is included: passive control condition, baseline survey.
        sample = pd.read_csv(folder / "utw_allvars_analytic_sample_(n=7505).csv", usecols=["pid", "time", "group"])
        included = set(sample.loc[(sample["time"] == "Baseline") & (sample["group"] == "Passive Control"), "pid"])
        # Their baseline answers come from the file saved before the authors filled in missing values.
        answers = read_r(folder / "demogs_before_impute.Rdata")
        answers = answers[answers["pid"].isin(included)].sort_values("pid")
        if len(answers) != len(included) or not answers["pid"].is_unique:
            raise ValueError("Expected one row of baseline answers per included participant")
        if not ((answers["time"] == "Baseline") & (answers["group"] == "Passive Control")).all():
            raise ValueError("The two data files disagree about the condition of a participant")
        words = self.template["profile"]
        columns = ["pid", "Age", "Gender", "Education", *words["reported"], *words["questions"], "help4mental_2_TEXT",
                   *(item.key for question in self.questions.values() for item in question.items)]
        return {f"{self.name}:{int(row['pid'])}": row for row in answers[columns].astype(object).to_dict("records")}

    def profile(self, row: dict[str, Any]) -> str:
        words = self.template["profile"]
        gender = {"Man": "man", "Woman": "woman"}.get(row["Gender"], "person")
        if is_missing(row["Age"]):
            opening = f"An adult {gender} living in the US"
        else:
            opening = f"A {number(row['Age'])}-year-old {gender} living in the US"
        if not is_missing(row["Education"]):
            opening += f" with an education of {row['Education']}"

        clauses = []
        if gender == "person" and not is_missing(row["Gender"]):
            clauses.append(f"the person describes their gender as '{row['Gender']}'")
        for column, description in words["reported"].items():
            value = row[column]
            if is_missing(value):
                continue
            if column == "Political Party" and value in ("Democrat", "Republican", "Independent"):
                article = "an" if value == "Independent" else "a"
                clauses.append(f"the person usually thinks of themselves as {article} {value}")
            else:
                clauses.append(f"the person reported their {description} as '{value}'")

        def answered(column: str, answer: str) -> None:
            clauses.append(f"the person answered the question '{words['questions'][column]}' as '{answer}'")

        if not is_missing(row["disability"]):
            answered("disability", row["disability"])
        if not is_missing(row["struggle_w_dep"]):  # stored as a code
            answered("struggle_w_dep", words["depression_labels"][number(row["struggle_w_dep"])])
        for column in ("Social ladder", "how_long_depressed"):
            if not is_missing(row[column]):
                answered(column, number(row[column]))
        # Sources of support, several can be chosen: the data file lists the chosen options separated by commas.
        if not is_missing(row["help4mental"]):
            chosen = {option.strip() for option in row["help4mental"].split(",")}
            unknown = chosen - set(words["support_options"])
            if unknown:
                raise ValueError(f"Unknown support options: {unknown}")
            answered("help4mental", "; ".join(wording for option, wording in words["support_options"].items()
                                              if option in chosen))
        if not is_missing(row["help4mental_2_TEXT"]):  # the participant's own description of another source
            clauses.append(f"the person described the other support as '{row['help4mental_2_TEXT']}'")
        return opening + (" where " + ", ".join(clauses) if clauses else "") + "."

    def question(self, row: dict[str, Any], outcome: str) -> Question:
        return self.questions[outcome]

    def observed(self, row: dict[str, Any], outcome: str) -> dict[str, Any]:
        return {item.key: int(row[item.key]) for item in self.questions[outcome].items if not is_missing(row[item.key])}

    def score(self, row: dict[str, Any], outcome: str, answers: dict[str, Any]) -> float | None:
        # The score is the sum of the items the participant answered. The study does not compute it when more than
        # a third of the items are missing. Model answers are summed over the same items.
        keys = [item.key for item in self.questions[outcome].items]
        answered = [key for key in keys if not is_missing(row[key])]
        if (len(keys) - len(answered)) / len(keys) > 0.334:
            return None
        if any(answers.get(key) is None for key in answered):
            return None
        return float(sum(answers[key] for key in answered))
