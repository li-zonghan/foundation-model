"""Fit the models to the training samples and compute their errors.

    python -m models.run --dataset climate2 --models "LASSO / L1" --sizes 25 full --replicates 1 2

Run from `src/`. Needs the original study files (see data/README.md). Each model has its own files in
`outputs/models/<dataset>/`: `<model>_errors.csv` and `<model>_predictions.csv` (every test participant; for binary
outcomes, the predicted probability of category 1). Results are saved after every fit. A run that stopped continues
where it was when the same command is started again. Different models or datasets can run at the same time, but do not
run the same model on the same dataset twice at once.

A run of all models, sample sizes and replicates takes days; the results of the paper are in `data/models/`.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .fit import MODELS, FitError, clean, predict
from .tables import TABLES

REPOSITORY = Path(__file__).resolve().parents[2]
SIZES = ("25", "50", "100", "150", "200", "250", "300", "400", "500", "full")


def seed_for(*parts: object) -> int:
    text = "␟".join(str(part) for part in (42, *parts))
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % (2 ** 31 - 1)


def split(dataset: str, outcome: str, y: np.ndarray, binary: bool) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the training pool (80%) and the fixed test set (20%), stratified for binary outcomes."""
    pool, test = train_test_split(np.arange(len(y)), test_size=0.2, shuffle=True, stratify=y if binary else None,
                                  random_state=seed_for(dataset, outcome, "fixed-test"))
    return np.sort(pool), np.sort(test)


def sampling_order(dataset: str, outcome: str, replicate: int, pool: np.ndarray, y: np.ndarray,
                   binary: bool) -> np.ndarray:
    """Random order of the training pool. The first n participants are the sample of size n, so samples are nested.

    For binary outcomes the two categories are shuffled separately and then mixed, so that every sample has about
    the same share of each category as the training pool.
    """
    rng = np.random.default_rng(seed_for(dataset, outcome, "sample", replicate))
    if not binary:
        return rng.permutation(pool)
    placed = []
    for category in (0, 1):
        members = rng.permutation(pool[y[pool] == category])
        placed += [((rank + 0.5) / len(members), int(member)) for rank, member in enumerate(members)]
    return np.array([member for _, member in sorted(placed)])


def error(y: np.ndarray, predicted: np.ndarray, binary: bool, scale_range: float, threshold: float) -> float:
    """MAE as a percentage of the scale range, or the balanced error rate in percent.

    For binary outcomes, a participant is assigned to category 1 if the predicted probability is at least the
    share of category 1 in the training sample (`threshold`).
    """
    if not binary:
        return float(np.mean(np.abs(y - predicted)) / scale_range * 100)
    category = predicted >= threshold
    return float(100 * (1 - (np.mean(~category[y == 0]) + np.mean(category[y == 1])) / 2))


class Results:
    """The result files of one model on one dataset."""

    cell = ["outcome", "training_size", "replicate"]  # identifies one fit

    def __init__(self, dataset: str, model: str) -> None:
        folder = REPOSITORY / "outputs/models" / dataset
        folder.mkdir(parents=True, exist_ok=True)
        name = model.replace(" / ", "_")
        self.errors, self.predictions = folder / f"{name}_errors.csv", folder / f"{name}_predictions.csv"
        self.done: set[tuple[str, str, int]] = set()
        for path in (self.errors, self.predictions):
            if path.exists():  # drop a last line that was not written completely
                content = path.read_bytes()
                complete = content[:content.rfind(b"\n") + 1]
                if complete != content:
                    path.write_bytes(complete)
        if self.errors.exists() and self.errors.stat().st_size:
            saved = pd.read_csv(self.errors, dtype={"training_size": str})
            self.done = set(saved[self.cell].itertuples(index=False, name=None))
        if self.predictions.exists() and self.predictions.stat().st_size:
            # The predictions of a fit are written before its error. Without the error, the fit is run again.
            saved = pd.read_csv(self.predictions, dtype={"training_size": str, "participant_id": str})
            complete = [fit in self.done for fit in saved[self.cell].itertuples(index=False, name=None)]
            if not all(complete):
                saved[complete].to_csv(self.predictions, index=False)

    @staticmethod
    def append(path: Path, table: pd.DataFrame) -> None:
        new = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="") as handle:
            handle.write(table.to_csv(index=False, header=new))

    def save(self, row: dict[str, object], people: np.ndarray, predicted: np.ndarray | None) -> None:
        if predicted is not None:
            self.append(self.predictions, pd.DataFrame(
                {**{key: row[key] for key in self.cell}, "participant_id": people, "prediction": predicted}))
        self.append(self.errors, pd.DataFrame([row]))
        self.done.add(tuple(row[key] for key in self.cell))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list(TABLES))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--outcomes", nargs="+")
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--replicates", nargs="+", type=int, default=list(range(1, 31)))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    table = TABLES[args.dataset]()
    ids = np.array(table.ids)
    info = pd.read_csv(REPOSITORY / "data/outcomes.csv").query("dataset == @args.dataset").set_index("outcome")
    splits = pd.read_csv(REPOSITORY / "data/models/splits.csv.gz").query("dataset == @args.dataset")

    results = {model: Results(args.dataset, model) for model in args.models}
    for outcome in args.outcomes or list(table.outcomes):
        binary = info.loc[outcome, "outcome_kind"] == "binary"
        scale_range = info.loc[outcome, "scale_high"] - info.loc[outcome, "scale_low"]
        x, continuous, categorical, drop = table.for_outcome(outcome)
        known = table.outcomes[outcome].notna().to_numpy()
        x = clean(x[known].reset_index(drop=True), continuous, categorical)
        y = table.outcomes[outcome][known].to_numpy(dtype=float)
        y = y.astype(int) if binary else y
        people = ids[known]
        pool, test = split(args.dataset, outcome, y, binary)
        scored = np.isin(people[test], splits.query("outcome == @outcome and common_test == 1")["participant_id"])
        for replicate in args.replicates:
            order = sampling_order(args.dataset, outcome, replicate, pool, y, binary)
            for size in args.sizes:
                # The whole training set is the same in every replicate, so it is fitted once (replicate 1, with the
                # participants in their original order). data/models/ repeats the result for all 30 replicates.
                if size == "full" and replicate > 1 or size != "full" and int(size) > len(order):
                    continue
                sample = pool if size == "full" else order[:int(size)]
                for model in args.models:
                    if (outcome, size, replicate) in results[model].done:
                        continue
                    row = {"dataset": args.dataset, "outcome": outcome, "model": model, "training_size": size,
                           "replicate": replicate, "n_train": len(sample)}
                    try:
                        predicted = predict(model, x.iloc[sample], y[sample], x.iloc[test], continuous, categorical,
                                            drop, binary, args.jobs)
                    except FitError as reason:
                        results[model].save({**row, "error": np.nan, "note": str(reason)}, people[test], None)
                        continue
                    value = error(y[test][scored], predicted[scored], binary, scale_range, np.mean(y[sample]))
                    results[model].save({**row, "error": value, "note": ""}, people[test], predicted)
        print(f"{args.dataset}, {outcome}: done", flush=True)


if __name__ == "__main__":
    main()
