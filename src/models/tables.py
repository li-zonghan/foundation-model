"""Predictors and outcomes of the ten datasets, built from the original study files.

The files are read from the folder described in `llm/datasets/base.py`. Each function returns a Table with one row
per control participant. The rows keep the order used in the paper, because the random split depends on it.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from llm.datasets import DATASETS
from llm.datasets.base import ORIGINAL, load_template, read_r


@dataclass
class Table:
    ids: list[str]
    predictors: pd.DataFrame
    continuous: list[str]
    categorical: list[str]
    outcomes: dict[str, pd.Series]
    # Encoded columns that repeat another encoded column and are left out, for all outcomes ("") or for one outcome.
    drop: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Categorical predictors used for one outcome only.
    extra: dict[str, pd.DataFrame] = field(default_factory=dict)

    def for_outcome(self, outcome: str) -> tuple[pd.DataFrame, list[str], list[str], tuple[str, ...]]:
        """Predictors, their types and the encoded columns to leave out for one outcome."""
        predictors, categorical = self.predictors, self.categorical
        if outcome in self.extra:
            predictors = pd.concat([predictors, self.extra[outcome]], axis=1)
            categorical = [*categorical, *self.extra[outcome]]
        return predictors, self.continuous, categorical, (*self.drop.get("", ()), *self.drop.get(outcome, ()))


def read_csv(path: Path, encoding: str = "utf-8-sig", **options: Any) -> pd.DataFrame:
    return pd.read_csv(path, encoding=encoding, low_memory=False, **options)


def numeric(values: Any) -> Any:
    return pd.to_numeric(values, errors="coerce")


def finish(name: str, rows: pd.DataFrame, predictors: dict[str, Any], continuous: list[str], categorical: list[str],
           outcomes: dict[str, pd.Series], **options: Any) -> Table:
    """Table for a dataset whose participant ID is the 1-based row number of the data file."""
    return Table(
        ids=[f"{name}:{index + 1}" for index in rows.index],
        predictors=pd.DataFrame(predictors, index=rows.index)[[*continuous, *categorical]].reset_index(drop=True),
        continuous=continuous, categorical=categorical,
        outcomes={key: numeric(value).reset_index(drop=True) for key, value in outcomes.items()}, **options)


def depression() -> Table:
    template = load_template("depression")
    data = DATASETS["depression"]().participants()
    rows = pd.DataFrame(data.values()).infer_objects()
    names = {"Age": "age", "Gender": "gender", "Race": "race", "Ethnicity": "ethnicity", "Education": "education",
             "Household Income": "household_income", "Relationship/Marital Status": "relationship_status",
             "Political Party": "political_party", "Employment Status": "employment_status",
             "disability": "disability", "Social ladder": "social_ladder"}
    x = rows[list(names)].rename(columns=names)
    x["struggles_with_depression"] = rows["struggle_w_dep"].map({1: "No", 2: "Yes"})
    x["depression_years"] = rows["how_long_depressed"]
    # The duration was asked only of participants who said that they struggle with depression.
    not_asked = x["struggles_with_depression"].eq("No")
    x["depression_years_status"] = np.where(
        not_asked, "Not asked: does not identify as struggling with depression",
        np.where(x["depression_years"].isna(), "Asked but missing", "Reported"))
    # Sources of support: one 0/1 predictor per answer option.
    supports = ("support_therapist", "support_doctor", "support_app", "support_online_resource",
                "support_book_video", "support_group", "support_phone_text", "support_other", "support_none")
    chosen = rows["help4mental"].map(
        lambda value: None if pd.isna(value) else {option.strip() for option in value.split(",")})
    for column, option in zip(supports, template["profile"]["support_options"]):
        x[column] = chosen.map(lambda options: np.nan if options is None else float(option in options))
    x["support_other_text"] = rows["help4mental_2_TEXT"]
    outcomes = {}
    for outcome, spec in template["outcomes"].items():
        # Sum of the answered items, missing if more than a third of them are missing.
        items = rows[[item["key"] for item in spec["items"]]].apply(numeric)
        outcomes[outcome] = items.sum(axis=1).mask(items.isna().mean(axis=1).gt(0.334))
    continuous = ["age", "social_ladder", "depression_years"]
    return Table(
        ids=list(data), predictors=x, continuous=continuous,
        categorical=[column for column in x if column not in continuous], outcomes=outcomes,
        drop={"": ("categorical__depression_years_status_Reported",
                   *(f"categorical__{column}___MISSING__" for column in supports[1:]))})


def gratitude() -> Table:
    data = DATASETS["gratitude"]().participants()
    rows = pd.DataFrame(data.values())
    ids = list(data)
    continuous = ["age", "education", "elementary", "middle", "high"]
    categorical = ["sex", "social_class", "marital_status", "grow_up", "belief_in_god", "religion_6", "religion_1"]
    composites = {"positive_affect": "pa_mean", "negative_affect": "na_mean", "optimism": "optimistic_mean",
                  "envy": "envy_mean", "indebtedness": "indebted_mean", "life_satisfaction": "ls_mean"}
    return Table(
        ids=ids, predictors=rows[[*continuous, *categorical]], continuous=continuous, categorical=categorical,
        outcomes={outcome: numeric(rows[column]) for outcome, column in composites.items()},
        drop={"": ("categorical__religion_6___MISSING__", "categorical__religion_1___MISSING__")})


def vaccine(study: int) -> Table:
    name = f"vaccine{study}"
    rows = read_csv(ORIGINAL / name / "data" / f"experiment{study}_data_cleaned.tsv", sep="\t")
    condition = rows["vax_treat"].astype(str)
    rows = rows[condition.eq("0") if study == 1 else condition.str.startswith("control_")]
    categorical = [column for column in ("gender", "polpref_num", "pre_vaccine", "pre_booster", "children_over5_vax",
                                         "children_under5_vax") if column in rows]
    predictors = {"age": numeric(rows["age"]), **{column: rows[column] for column in categorical}}
    return finish(name, rows, predictors, ["age"], categorical, {"post_vax_index": rows["post_vax_index"]},
                  drop={"": ("categorical__pre_booster___MISSING__",)})


def climate_llm() -> Table:
    rows = read_csv(ORIGINAL / "climateLLM" / "ClimateManylabs_Data" / "cleaned_notimers" / "data_notimers.csv",
                    encoding="latin-1")
    rows = rows[rows["condName"].astype(str).str.strip().eq("Control")
                & rows["country"].astype(str).str.strip().str.casefold().eq("usa")]
    scales = ["Age", "MacArthur_SES", "Politics2_1", "Politics2_9", "PerceivedSciConsensu_1"]
    predictors = {column: numeric(rows[column]) for column in scales}
    # Household possessions: the answer is a list of option codes; one 0/1 predictor per possession.
    owned = rows["Indirect_SES"].map(
        lambda value: None if pd.isna(value) else {code.strip().replace(".0", "") for code in str(value).split(",")})
    possessions = [f"Indirect_SES_item_{code}" for code in range(1, 8)]
    for code, column in enumerate(possessions, start=1):
        predictors[column] = owned.map(lambda codes: np.nan if codes is None else float(str(code) in codes))
    categorical = ["Gender", "Education.2"]
    predictors.update({column: rows[column] for column in categorical})
    template = load_template("climateLLM")["outcomes"]
    outcomes = {outcome: rows[[item["key"] for item in template[outcome]["items"]]].apply(numeric).mean(axis=1)
                for outcome in ("belief", "policy")}
    # Tree task: pages completed one after another, up to the first page that was not completed.
    pages = rows[[f"WEPT{page}confirm" for page in range(1, 9)]].apply(numeric).eq(1)
    outcomes["trees"] = pages.cumprod(axis=1).sum(axis=1).astype(float)
    return finish("climateLLM", rows, predictors, [*scales, *possessions], categorical, outcomes,
                  drop={"trees": ("categorical__Education.2___MISSING__",)})


def climate2() -> Table:
    folder = ORIGINAL / "climate2" / "Data"
    recoded, raw = read_csv(folder / "CCC - Data - Recoded.csv"), read_csv(folder / "CCC - Data - Deidentified.csv")
    if not all(recoded[column].equals(raw[column]) for column in ("StartDate", "EndDate", "Condition")):
        raise ValueError("The two data files are not aligned")
    control = recoded["ConditionR"].astype(str).eq("Control")
    recoded, raw = recoded[control], raw[control]

    def party(row: pd.Series) -> Any:
        """Party identification; the follow-up answer replaces the general answer."""
        labels = {1: ("Republican", "ANES_Rep", {1: "Strong Republican", 2: "Not very strong Republican"}),
                  2: ("Independent", "ANES_Ind", {1: "Closer to Republican Party", 2: "Closer to Democratic Party",
                                                  3: "Neither"}),
                  3: ("Democrat", "ANES_Dem", {1: "Strong Democrat", 2: "Not very strong Democrat"})}
        general = numeric(row["ANES_Gen"])
        if general == 4:
            return "Other (please specify)"
        if general not in labels:
            return np.nan
        label, question, follow_up = labels[general]
        return follow_up.get(numeric(row[question]), label)

    categorical = ["Gender", "Region", "Race", "Education", "party_label", "Position_Abortion",
                   "Position_Immigration", "Position_Guns", "Position_Taxes"]
    predictors = {column: raw[column] for column in categorical if column not in ("Region", "party_label")}
    predictors.update(Age=numeric(recoded["Age"]), Region=recoded["Region"], party_label=raw.apply(party, axis=1))
    outcomes = {"belief": recoded["Belief_Post"], "concern": recoded["Concern_Post"],
                "policies": recoded["Policies_Post"], "intent": recoded["Intent_Post"], "donation": recoded["Donation"]}
    return finish("climate2", recoded, predictors, ["Age"], categorical, outcomes,
                  drop={"": ("categorical__Position_Guns___MISSING__",)})


def advocacy() -> Table:
    rows = read_csv(ORIGINAL / "advocacy" / "data" / "advocacy_data.csv")
    rows = rows[rows["condName"].astype(str).eq("Control")]

    def present(value: Any) -> bool:
        return not pd.isna(value) and str(value).strip().casefold() not in {"", "na", "nan", "none", "null"}

    def first(*columns: str) -> pd.Series:
        """The first of these columns that has a value."""
        return rows.apply(lambda row: next((row[c] for c in columns if present(row[c])), np.nan), axis=1)

    def first_age(row: pd.Series) -> float:
        for column in ("Age", "Age_connect", "Age_prime"):
            value = numeric(row[column])
            if pd.notna(value) and 18 <= value <= 100:
                return float(value)
        return np.nan

    def survey_or_provider(code_column: str, codes: range, text_column: str) -> pd.Series:
        """The survey answer (a code) or, without one, the category on record at the sample provider."""
        def value(row: pd.Series) -> Any:
            code = numeric(row[code_column])
            if code in codes:
                return f"{code_column}:{int(code)}"
            text = row[text_column]
            refused = code_column == "Income" and str(text).lower().startswith("prefer not")
            return text if present(text) and not refused else np.nan
        return rows.apply(value, axis=1)

    continuous = ["Age", "Politics_Soc", "Politics_Econ", "MacArthur_SES"]
    predictors = {column: numeric(rows[column]) for column in continuous[1:]}
    predictors.update(
        Age=rows.apply(first_age, axis=1),
        Gender=first("Gender", "Gender_connect", "Gender_prime", "Sex"),
        Education=survey_or_provider("Edu", range(1, 5), "Education"),
        Party=first("Party", "Party_connect"),
        Income=survey_or_provider("Income", range(1, 9), "Household Income"),
        Region=rows["Region"].where(rows["Region"].isin(["Northeast", "Midwest", "South", "West"])))
    outcomes = {column: numeric(rows[column]) for column in DATASETS["advocacy"].outcomes if column != "newsletter"}
    outcomes["donation"] *= 10  # dollars out of $10, on a 0-100 scale
    outcomes["newsletter"] = rows[["newsletter1", "newsletter2"]].apply(numeric).eq(1).any(axis=1).astype(float)
    return finish("advocacy", rows, predictors, continuous, ["Gender", "Education", "Party", "Income", "Region"],
                  outcomes, drop={"video": ("categorical__Income_Less than $10,000",),
                                  "march": ("categorical__Education___MISSING__",)})


def climate3() -> Table:
    data = DATASETS["climate3"]().participants()
    rows = list(data.values())
    columns = ["age", "gender", "hispanic_latinx", "ses_degree", "ses_income_household", "ses_savings",
               "ses_subjective", "politics_affiliation", "politics_ideology", "politics_party"]
    x = pd.DataFrame([{column: row["background"].get(column) for column in columns} for row in rows])
    continuous = ["age", "ses_subjective"]
    x[continuous] = x[continuous].apply(numeric)
    # Race and ethnicity: several groups can be chosen; one 0/1 predictor per group.
    groups = [row["background"].get("race_ethnicity") for row in rows]
    for group in sorted({group for chosen in groups if chosen for group in chosen}):
        x[f"race_ethnicity__{group}"] = [np.nan if chosen is None else int(group in chosen) for chosen in groups]
    # The petitions a participant saw are predictors of the petition outcome.
    petitions = pd.DataFrame({f"petition_shown_{number}": [int(number in row["petitions"]) for row in rows]
                              for number in sorted({number for row in rows for number in row["petitions"]})})

    actions = [item["key"] for item in load_template("climate3")["outcomes"]["action_env_impact_mean"]["items"]]

    def mean_rating(answers: dict[str, Any]) -> float:
        return float(np.mean([answers[action] for action in actions if action in answers]))

    outcomes = {
        "self_efficacy": [row["self_efficacy_mean"] for row in rows],
        "action_env_impact_mean": [mean_rating(row["answers"]) for row in rows],
        "petition_any_signed": [float(any(row["answers"].get(f"petition_{number}") == 1 for number in row["petitions"]))
                                for row in rows],
        "donated": [float(row["answers"]["donation_dollars"] > 0) for row in rows],
        "climate_cause_human_majority": [float(row["answers"]["climate_change_cause"] in (4, 5)) for row in rows],
    }
    return Table(
        ids=list(data), predictors=x, continuous=continuous,
        categorical=[column for column in x if column not in continuous],
        outcomes={outcome: pd.Series(values) for outcome, values in outcomes.items()},
        drop={"": ("categorical__hispanic_latinx_Prefer not to say",),
              "petition_any_signed": (f"categorical__{petitions.columns[-1]}_1",)},
        extra={"petition_any_signed": petitions})


def persuade() -> Table:
    folder = "mass data and code/data/"
    with zipfile.ZipFile(ORIGINAL / "persuade" / "BKCM_Replication.zip") as archive:
        with archive.open(folder + "intermediate/long_survey_experiment_data.csv") as handle:
            rounds = pd.read_csv(handle, low_memory=False)
        raw = read_r(archive.read(folder + "raw/raw.Rds"))
        with archive.open(folder + "messages/API Fields for Messaging Project - Look Up.csv") as handle:
            policies = pd.read_csv(handle)
    # Keep participants with exactly one control round and a Support/Oppose answer in that round.
    control = rounds[rounds["treatgroup"].astype(str).str.strip().str.lower().eq("control")]
    counts = control["id"].value_counts()
    control = control[control["id"].map(counts).eq(1) & control["message_position"].notna()].copy()
    control["id"] = control["id"].astype(int)
    control = control.sort_values("id").reset_index(drop=True)
    # The participant number is the row number after leaving out participants without a recorded party.
    raw = raw[raw["political_party"].notna()].reset_index(drop=True)
    raw = raw.iloc[control["id"] - 1].reset_index(drop=True)
    if not numeric(raw["age"]).astype(float).equals(numeric(control["age"]).astype(float)):
        raise ValueError("The two data files are not aligned")
    number = {column: numeric(raw[column]) for column in ("gender", "region", "education", "hhi", "ethnicity", "hispanic")}

    x = pd.DataFrame({"age": numeric(raw["age"])})
    x["gender"] = number["gender"].map({1: "Man", 2: "Woman"})
    x["region"] = number["region"].map({1: "Northeast", 2: "Midwest", 3: "South", 4: "West"})
    x["college_degree"] = number["education"].map(
        lambda code: np.nan if pd.isna(code)
        else "Bachelor's degree or higher" if code in (6, 7, 8) else "No bachelor's degree")
    x["race_ethnicity"] = np.select(
        [number["hispanic"].between(2, 14), number["ethnicity"].eq(1), number["ethnicity"].eq(2),
         number["ethnicity"].eq(5), number["ethnicity"].eq(4) | number["ethnicity"].between(6, 10)],
        ["Hispanic", "White", "Black", "Chinese American", "Other Asian"], default=None)
    x["household_income"] = np.select(
        [number["hhi"].between(1, 8), number["hhi"].between(9, 20), number["hhi"].between(21, 24)],
        ["below $50,000", "$50,000 to $150,000", "above $150,000"], default=None)
    x["political_ideology"] = raw["background_ideol"]
    x["party_identification"] = np.select(
        [raw["Party"].eq("Democrat") & raw["Democrat"].eq("Strong"), raw["Party"].eq("Democrat"),
         raw["Party_Closseness"].eq("Closer to the Democratic Party"), raw["Party_Closseness"].eq("Neither"),
         raw["Party_Closseness"].eq("Closer to the Republican Party"),
         raw["Party"].eq("Republican") & raw["Republican"].eq("Not very strong"), raw["Party"].eq("Republican")],
        ["Strong Democrat", "Not very strong Democrat", "Closer to the Democratic Party", "Neither party",
         "Closer to the Republican Party", "Not very strong Republican", "Strong Republican"], default=None)
    x["financial_situation"] = raw["rate_finance"]
    religions = {"Nothing in particular": "No particular religion", "Prefer not to say": "No particular religion reported"}
    kept = {"Protestant", "Roman Catholic", "Jewish", "Atheist", "Agnostic"}
    x["religion"] = raw["your_religion"].map(
        lambda answer: np.nan if pd.isna(answer) or not answer.strip()
        else answer.strip() if answer.strip() in kept else religions.get(answer.strip(), "Other religion"))
    for column in ("religiosity", "sdo_rwa_1", "sdo_rwa_2", "sdo_rwa_3", "sdo_rwa_4"):
        x[column] = raw[column]
    # The policy the participant was asked about, numbered in the order of the study's list.
    policy_ids = {wording.strip(): f"P{position:02d}"
                  for position, wording in enumerate(policies["dv_wording short"], start=1)}
    x["policy_id"] = [policy_ids[wording.strip()] for wording in control["wording"]]
    return Table(
        ids=[f"persuade:{pid}" for pid in control["id"]], predictors=x, continuous=["age"],
        categorical=[column for column in x if column != "age"],
        outcomes={"pooled_support": numeric(control["message_position"]).reset_index(drop=True)})


def antidemocratic() -> Table:
    rows = read_csv(ORIGINAL / "antidemocratic" / "Data" / "SDC - Data - Anonymized.csv")
    party = rows["Inparty_Person"].astype(str)
    rows = rows[party.isin(["Democrat", "Republican"]) & rows["Condition"].astype(str).eq("Null_Control")]

    def party_profile(row: pd.Series) -> str:
        """Party identification, its follow-up question and the in-party, joined into one category."""
        def part(column: str) -> str:
            value = row[column]
            if pd.isna(value):
                return "__MISSING__"
            code = numeric(value)
            return str(int(code)) if pd.notna(code) else str(value).strip()
        return "|".join(f"{column}={part(column)}"
                        for column in ("Party_Gen", "Party_Rep", "Party_Dem", "Party_Ind", "Inparty_Person"))

    races = [f"Race_{code}" for code in range(1, 6)]
    age = numeric(rows["Age"])
    age = age.where(~age.between(1900, 2022), 2022 - age)  # a year of birth instead of an age
    predictors = {"Age": age.where(age.between(18, 100)), "Ideology": numeric(rows["Ideology"]),
                  "PI_Pre_5": numeric(rows["PI_Pre_5"]), "Gender": rows["Gender"], "Education": rows["Education"],
                  "party_profile": rows.apply(party_profile, axis=1)}
    predictors.update({race: numeric(rows[race]).eq(1).astype(float) for race in races})

    def mean_of(columns: list[str]) -> pd.Series:
        return rows[columns].apply(numeric).mean(axis=1, skipna=False)  # all items are required

    # Feelings toward the other party: the thermometer of the party the participant does not belong to.
    other_party = numeric(rows["PA_Fth_Rep_1"]).where(rows["Inparty_Person"].eq("Democrat"), numeric(rows["PA_Fth_Dem_1"]))
    outcomes = {"PA_Out": 100 - other_party, "PA_DG": (50 - numeric(rows["PA_DG_1"])) * 2,
                "ADA": mean_of([f"ADA_{item}_1" for item in range(1, 5)]),
                "SPV": mean_of(["SPV_1_2", "SPV_2_2", "SPV_3_1", "SPV_4_2"])}
    return finish("antidemocratic", rows, predictors, ["Age", "Ideology", "PI_Pre_5", *races],
                  ["Gender", "Education", "party_profile"], outcomes)


TABLES: dict[str, Callable[[], Table]] = {
    "depression": depression, "gratitude": gratitude, "vaccine1": lambda: vaccine(1), "vaccine2": lambda: vaccine(2),
    "climateLLM": climate_llm, "climate2": climate2, "advocacy": advocacy, "climate3": climate3,
    "persuade": persuade, "antidemocratic": antidemocratic,
}
