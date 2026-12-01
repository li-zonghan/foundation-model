"""Compute the errors of the models from their saved predictions.

    python -m models.score

Run from `src/`. Needs the original study files (see data/README.md). Scores the predictions in
`data/models/predictions_by_size/` and `data/models/predictions_full/` and compares the errors with
`data/models/errors.csv.gz`, which stays unchanged. It also computes the errors of the naive references, which predict
the median, the mean (continuous outcomes) or the majority category (binary outcomes) of each training sample. Writes
`outputs/models/errors_from_predictions.csv.gz` and prints the two numbers of the paper that need the human data: the
number of participants and the error of the mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .run import REPOSITORY, SIZES, error, sampling_order, split
from .tables import TABLES, Table

DATA = REPOSITORY / "data/models"
FIT = ["dataset", "outcome", "model", "training_size", "replicate"]
TEXT = {"participant_id": str, "training_size": str}
MODEL_NAMES = {"OLS_Logistic": "OLS / Logistic", "LASSO_L1": "LASSO / L1"}  # names that differ in the file names


def read_predictions(dataset: str) -> pd.DataFrame:
    """All saved predictions of a dataset."""
    parts = [pd.read_csv(DATA / f"predictions_full/{dataset}.csv.gz", dtype=TEXT).assign(training_size="full")]
    for path in sorted((DATA / "predictions_by_size").glob(f"{dataset}_*.csv.gz")):
        name = path.name.removesuffix(".csv.gz").removeprefix(f"{dataset}_")
        parts.append(pd.read_csv(path, dtype=TEXT).assign(model=MODEL_NAMES.get(name, name)))
    predictions = pd.concat(parts, ignore_index=True)
    if "probability" not in predictions:  # saved only in datasets with binary outcomes
        predictions["probability"] = np.nan
    return predictions


def score_dataset(dataset: str, table: Table, info: pd.DataFrame, splits: pd.DataFrame) -> list[dict[str, object]]:
    """Errors of all fits and naive references of a dataset."""
    ids = np.array(table.ids)
    predictions = dict(list(read_predictions(dataset).groupby("outcome")))
    rows: list[dict[str, object]] = []
    for outcome, values in table.outcomes.items():
        binary = info.loc[outcome, "outcome_kind"] == "binary"
        scale_range = info.loc[outcome, "scale_high"] - info.loc[outcome, "scale_low"]
        known = values.notna().to_numpy()
        y = values[known].to_numpy(dtype=float)
        y = y.astype(int) if binary else y
        people = ids[known]
        pool, test = split(dataset, outcome, y, binary)
        scored = set(splits.query("outcome == @outcome and common_test == 1")["participant_id"])
        observed = {person: value for person, value in zip(people[test], y[test]) if person in scored}
        y_test = np.array(list(observed.values()))

        # Naive references, and the base rate of every training sample (the threshold for binary outcomes).
        base_rates: dict[tuple[str, int], float] = {}
        for replicate in range(1, 31):
            order = sampling_order(dataset, outcome, replicate, pool, y, binary)
            for size in SIZES:
                if size != "full" and int(size) > len(order):
                    continue
                y_train = y[pool if size == "full" else order[:int(size)]]
                base_rates[(size, replicate)] = y_train.mean()
                if binary:
                    naive = {"MajorityBaseline": float(y_train.mean() >= 0.5)}
                else:
                    naive = {"MedianBaseline": np.median(y_train), "MeanBaseline": y_train.mean()}
                for name, value in naive.items():
                    rows.append({"dataset": dataset, "outcome": outcome, "model": name, "training_size": size,
                                 "replicate": replicate,
                                 "error": error(y_test, np.full(len(y_test), value), binary, scale_range, 0.5)})

        saved = predictions[outcome]
        saved = saved[saved["participant_id"].isin(scored)]
        for (model, size, replicate), fit in saved.groupby(["model", "training_size", "replicate"]):
            if len(fit) != len(scored) or fit["participant_id"].nunique() != len(scored):
                raise ValueError("Not one prediction per participant: "
                                 f"{dataset}, {outcome}, {model}, {size}, {replicate}")
            predicted, threshold = fit["prediction"].to_numpy(), 0.5
            if binary and fit["probability"].notna().all():
                predicted, threshold = fit["probability"].to_numpy(), base_rates[(size, replicate)]
            rows.append({"dataset": dataset, "outcome": outcome, "model": model, "training_size": size,
                         "replicate": replicate,
                         "error": error(fit["participant_id"].map(observed).to_numpy(), predicted, binary,
                                        scale_range, threshold)})
    return rows


def main() -> None:
    info = pd.read_csv(REPOSITORY / "data/outcomes.csv")
    splits = pd.read_csv(DATA / "splits.csv.gz", dtype={"participant_id": str})
    rows: list[dict[str, object]] = []
    participants = 0
    for dataset, build in TABLES.items():
        table = build()
        participants += int(pd.DataFrame(table.outcomes).notna().any(axis=1).sum())
        rows += score_dataset(dataset, table, info.query("dataset == @dataset").set_index("outcome"),
                              splits.query("dataset == @dataset"))
        print(f"{dataset}: done", flush=True)
    result = pd.DataFrame(rows)
    path = REPOSITORY / "outputs/models/errors_from_predictions.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)

    stored = pd.read_csv(DATA / "errors.csv.gz", dtype={"training_size": str}).dropna(subset=["error"])
    both = stored.merge(result, on=FIT, how="left", suffixes=("_stored", ""), validate="one_to_one")
    missing = both[both["error"].isna()]
    print(f"\n{len(both) - len(missing)} errors compared with data/models/errors.csv.gz, "
          f"largest difference {(both['error'] - both['error_stored']).abs().max():.1e}")
    print(f"{len(missing)} stored errors without saved predictions:")
    print(missing[[*FIT, "error_stored"]].to_string(index=False))

    print(f"\nParticipants with data on at least one outcome: {participants}")
    mean = result.query("model == 'MeanBaseline' and training_size == 'full'")
    mean = mean.groupby(["dataset", "outcome"])["error"].mean().groupby("dataset").mean().mean()
    print(f"Error of the mean of the whole training set, continuous outcomes: {mean:.2f}")
    print(f"written to {path}")


if __name__ == "__main__":
    main()
