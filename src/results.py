"""Print the numbers reported in the text, in the order of the paper.

    python src/results.py

Uses only the files in `data/`; nothing is fitted and no human data are needed. Also writes the numbers to
`outputs/results.csv`. Two numbers of the paper need the human data and are printed by
`python -m models.score` instead: the number of participants and the error of the mean as a naive reference.

Errors are averaged over replicates (or repeats) within each outcome, then over the outcomes of a dataset, and then
over datasets.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[1]
SIZES = ["25", "50", "100", "150", "200", "250", "300", "400", "500", "full"]
STATISTICAL, ML = "Statistical models", "Conventional ML"
FAMILIES = {"OLS / Logistic": STATISTICAL, "LASSO / L1": STATISTICAL, "RF": ML, "XGBoost": ML, "LightGBM": ML}
TABULAR = ["TabPFN", "TabDPT", "TabFM"]
LLMS = ["GPT", "Gemini", "DeepSeek"]
KINDS = ["continuous", "binary"]
OUTCOME = ["outcome_kind", "dataset", "outcome"]

rows: list[tuple[str, str, str]] = []


def report(section: str, quantity: str, *values: object, digits: int = 2) -> None:
    """Keep one line of results; numbers are rounded to `digits` decimals."""
    text = ", ".join(f"{value:.{digits}f}" if isinstance(value, float) else str(value) for value in values)
    rows.append((section, quantity, text))


def span(values: list[float]) -> tuple[float, float]:
    return float(min(values)), float(max(values))


def over_datasets(table: pd.DataFrame, by: list[str], value: str = "error") -> pd.Series:
    """Mean over the outcomes of each dataset, then over datasets."""
    by = ["outcome_kind", *by]
    return table.groupby([*by, "dataset"])[value].mean().groupby(by).mean()


def add_families(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Add the family averages: the mean over the models of a family that could be fitted."""
    members = table[table["model"].isin(FAMILIES)].replace({"model": FAMILIES})
    averages = members.groupby([*OUTCOME, "model", *by])["error"].mean().reset_index()
    return pd.concat([table, averages], ignore_index=True)


def main() -> None:
    fits = pd.read_csv(REPOSITORY / "data/models/errors.csv.gz", dtype={"training_size": str}).dropna(subset=["error"])
    llm = pd.read_csv(REPOSITORY / "data/llm_errors.csv").query("in_paper == 1")
    splits = pd.read_csv(REPOSITORY / "data/models/splits.csv.gz")
    outcomes = pd.read_csv(REPOSITORY / "data/outcomes.csv")

    # Mean error per outcome, model and sample size. Gratitude has 423 participants in its whole training set, which
    # stand in for a sample of 500.
    models = fits.groupby([*OUTCOME, "model", "training_size"])["error"].mean().reset_index()
    stand_in = models.query("dataset == 'gratitude' and training_size == 'full'").assign(training_size="500")
    models = add_families(pd.concat([models, stand_in], ignore_index=True), ["training_size"])
    mean = over_datasets(models, ["model", "training_size"])

    # The 25 participants of the first replicate, who are also the pool of examples for few-shot learning.
    same_25 = fits.query("training_size == '25' and replicate == 1")[[*OUTCOME, "model", "error"]]
    mean_same_25 = over_datasets(add_families(same_25, []), ["model"])

    measures = ["error", "level_gap", "correlation", "majority", "correct_majority", "correct_minority"]
    llm = llm.groupby([*OUTCOME, "model", "n_examples"])[measures].mean().reset_index()
    llm_mean = over_datasets(llm, ["model", "n_examples"])
    zero_shot = llm.query("n_examples == 0")

    # ---- Data ----
    section = "Data and procedure"
    whole = splits.query("split == 'training_pool'").groupby(["dataset", "outcome"]).size()
    report(section, "Datasets", outcomes["dataset"].nunique())
    report(section, "Continuous and binary outcomes",
           *(int((outcomes["outcome_kind"] == kind).sum()) for kind in KINDS))
    report(section, "Whole training set: smallest, largest, median", int(whole.min()), int(whole.max()),
           int(whole.median()))

    # ---- Figures 3 and 4 ----
    section = "Prediction with human data on the outcome"
    for kind in KINDS:
        full = mean[kind].xs("full", level="training_size")
        best = full[list(FAMILIES)].idxmin()
        naive = "MedianBaseline" if kind == "continuous" else "MajorityBaseline"
        report(section, f"Whole training set, {kind}: {', '.join(TABULAR)}", *full[TABULAR])
        report(section, f"Whole training set, {kind}: {ML}, {STATISTICAL}", full[ML], full[STATISTICAL])
        report(section, f"Whole training set, {kind}: {naive}", full[naive])
        report(section, f"Whole training set, {kind}: most accurate conventional model", best, full[best])
        report(section, f"Whole training set, {kind}: that model minus TabPFN", full[best] - full["TabPFN"])
    full = mean["binary"].xs("full", level="training_size")
    report(section, "Whole training set, binary: family averages minus tabular models, range",
           *span([full[family] - full[model] for family in (ML, STATISTICAL) for model in TABULAR]), digits=1)

    curve = mean["continuous"].unstack("training_size")[SIZES]
    gaps = pd.DataFrame({model: curve.loc[ML] - curve.loc[model] for model in TABULAR})
    report(section, f"Continuous, all sizes: {ML} minus TabPFN and TabDPT, range",
           *span(gaps[["TabPFN", "TabDPT"]].to_numpy().ravel().tolist()))
    report(section, f"Continuous, sizes 25 to full: {ML} minus TabFM", *gaps["TabFM"])
    report(section, f"25 participants, continuous: {STATISTICAL}, LASSO", curve.at[STATISTICAL, "25"],
           curve.at["LASSO / L1", "25"])
    for family in (STATISTICAL, ML):
        report(section, f"25 participants, binary: {family} minus tabular models, range",
               *span([mean["binary", family, "25"] - mean["binary", model, "25"] for model in TABULAR]))

    # ---- LLMs without examples ----
    section = "Prediction without human data on the outcome"
    for kind in KINDS:
        errors = [llm_mean[kind, model, 0] for model in LLMS]
        report(section, f"Zero-shot, {kind}: {', '.join(LLMS)}", *errors)
        report(section, f"Zero-shot, {kind}: LLMs minus family averages with the whole training set, range",
               *span([value - mean[kind, family, "full"] for value in errors for family in (ML, STATISTICAL)]),
               digits=1)
        report(section, f"25 participants, {kind}: {ML}, {STATISTICAL}", mean[kind, ML, "25"],
               mean[kind, STATISTICAL, "25"])
        for family in (ML, STATISTICAL):
            first = next((size for size in SIZES if mean[kind, family, size] <= min(errors)), "never")
            report(section, f"{kind.capitalize()}: first size at which {family} match the best LLM", first)
    gpt = zero_shot.query("model == 'GPT' and outcome_kind == 'continuous'").set_index(["dataset", "outcome"])["error"]
    full = models.query("training_size == 'full'").set_index(["model", "dataset", "outcome"])["error"]
    for model in FAMILIES:
        wins = int((gpt < full[model].reindex(gpt.index)).sum())
        report(section, f"Continuous outcomes (of {len(gpt)}) on which GPT beats {model} with the whole training set",
               wins)

    # ---- Figure 5 ----
    # Smallest sample size at which the family average is no greater than the error of the LLM. Outcomes that are
    # never matched count as more than the whole training set (infinity) in the median.
    compared = models[models["model"].isin([ML, STATISTICAL])].merge(
        zero_shot[["dataset", "outcome", "model", "error"]], on=["dataset", "outcome"], suffixes=("", "_llm"))
    compared["participants"] = [
        float(whole[dataset, outcome] if size == "full" else size)
        for dataset, outcome, size in zip(compared["dataset"], compared["outcome"], compared["training_size"])]
    compared["needed"] = compared["participants"].where(compared["error"] <= compared["error_llm"], np.inf)
    needed = compared.groupby(["outcome_kind", "model", "model_llm", "dataset", "outcome"])["needed"].min()
    for kind, reference in (("continuous", "GPT"), ("binary", "DeepSeek")):
        for family in (ML, STATISTICAL):
            values = needed[kind, family, reference]
            report(section, f"{kind.capitalize()}: median sample size at which {family} match {reference}",
                   float(values.median()), digits=0)
            report(section, f"{kind.capitalize()}: outcomes on which {family} never match {reference} (%)",
                   float(100 * np.isinf(values).mean()), digits=1)

    # ---- Figure 6 ----
    section = "Prediction with a few examples in the prompt"
    for kind in KINDS:
        for model in LLMS:
            report(section, f"{model}, {kind}: 0, 5, 10, 25 examples",
                   *(llm_mean[kind, model, examples] for examples in (0, 5, 10, 25)))
        for model in (STATISTICAL, ML, *TABULAR):
            report(section, f"{model}, {kind}: the same 25 participants", mean_same_25[kind, model])
    for measure, kind, label in (
            ("level_gap", "continuous", "Gap between the mean prediction and the mean response (% of the scale range)"),
            ("correlation", "continuous", "Correlation between predictions and responses"),
            ("majority", "binary", "Participants assigned to the majority category (%)"),
            ("correct_majority", "binary", "Classified correctly, majority category (%)"),
            ("correct_minority", "binary", "Classified correctly, less common category (%)")):
        values = over_datasets(llm, ["model", "n_examples"], measure)
        for examples in (0, 25):
            report(section, f"{label}, {examples} examples, range over LLMs",
                   *span([values[kind, model, examples] for model in LLMS]))

    # ---- Practical guidance ----
    section = "Practical guidance"
    below = {model: sum(mean[kind, model, size] < min(mean[kind, ML, size], mean[kind, STATISTICAL, size])
                        for kind in KINDS for size in SIZES) for model in TABULAR}
    report(section, "Combinations (of 60) in which a tabular model is below both family averages", sum(below.values()))
    report(section, f"The same by model (of 20): {', '.join(TABULAR)}", *below.values())

    result = pd.DataFrame(rows, columns=["section", "quantity", "value"])
    for title, lines in result.groupby("section", sort=False):
        print(f"\n{title}")
        for line in lines.itertuples():
            print(f"  {line.quantity}: {line.value}")
    path = REPOSITORY / "outputs/results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
