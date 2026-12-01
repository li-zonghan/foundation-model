"""Score the stored LLM responses against the participants' own responses.

    python -m llm.score

Run from `src/`. Needs the original study files (see data/README.md). Writes `data/llm_errors.csv`, with one row per
dataset, outcome, model, prompt and repeat:

    n            participants with a usable prediction
    error        MAE as a percentage of the scale range, or the balanced error rate (%)
    level_gap    continuous: absolute difference between the mean prediction and the mean response (% of scale range)
    correlation  continuous: correlation between predictions and responses
    majority     binary: % of participants predicted to be in the majority category
    correct_majority, correct_minority   binary: % classified correctly among participants of each category
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.tables import TABLES

REPOSITORY = Path(__file__).resolve().parents[2]
EXAMPLES = {"Zero-shot": 0, "Zero-shot_single-outcome": 0, "Few-shot-5": 5, "Few-shot-10": 10, "Few-shot-25": 25}


def measures(y: np.ndarray, predicted: np.ndarray, binary: bool, scale_range: float) -> dict[str, float]:
    if not binary:
        y, predicted = y / scale_range * 100, predicted / scale_range * 100
        varies = y.std() > 0 and predicted.std() > 0
        return {"error": np.mean(np.abs(predicted - y)), "level_gap": abs(predicted.mean() - y.mean()),
                "correlation": np.corrcoef(predicted, y)[0, 1] if varies else np.nan}
    majority = int(y.mean() >= 0.5)
    correct = predicted == y
    in_majority = 100 * correct[y == majority].mean()
    in_minority = 100 * correct[y != majority].mean()
    return {"error": 100 - (in_majority + in_minority) / 2, "majority": 100 * np.mean(predicted == majority),
            "correct_majority": in_majority, "correct_minority": in_minority}


def main() -> None:
    info = pd.read_csv(REPOSITORY / "data/outcomes.csv").set_index(["dataset", "outcome"])
    rows = []
    for dataset, build in TABLES.items():
        table = build()
        human = {outcome: dict(zip(table.ids, values)) for outcome, values in table.outcomes.items()}
        for path in sorted((REPOSITORY / "data/responses" / dataset).glob("*.json")):
            model, prompt = path.stem.split("_", 1)
            answers: dict[tuple[str, int], list[tuple[float, float]]] = {}
            for record in json.loads(path.read_text())["results"]:
                for outcome, prediction in record["predictions"].items():
                    if prediction is not None:
                        pair = (human[outcome][record["participant_id"]], prediction)
                        answers.setdefault((outcome, record["repeat"]), []).append(pair)
            for (outcome, repeat), pairs in sorted(answers.items()):
                kind, low, high = info.loc[(dataset, outcome), ["outcome_kind", "scale_low", "scale_high"]]
                y, predicted = np.array(pairs, dtype=float).T
                rows.append({"dataset": dataset, "outcome": outcome, "outcome_kind": kind, "model": model,
                             "prompt": prompt, "n_examples": EXAMPLES[prompt], "repeat": repeat, "n": len(pairs),
                             **measures(y, predicted, kind == "binary", high - low)})
    result = pd.DataFrame(rows)
    # Zero-shot errors reported in the paper: for outcomes that were also asked in separate calls, those calls.
    separate = result[result["prompt"].eq("Zero-shot_single-outcome")][["dataset", "outcome"]].drop_duplicates()
    asked_separately = pd.MultiIndex.from_frame(result[["dataset", "outcome"]]).isin(pd.MultiIndex.from_frame(separate))
    result.insert(6, "in_paper", (~(asked_separately & result["prompt"].eq("Zero-shot"))).astype(int))
    result.to_csv(REPOSITORY / "data/llm_errors.csv", index=False, float_format="%.10g")
    print(f"{len(result)} rows written to data/llm_errors.csv")


if __name__ == "__main__":
    main()
