"""Ask a model to predict the test participants' answers (zero-shot or few-shot).

    python -m llm.run --dataset climate2 --model gpt --examples 0          # builds every prompt, sends nothing
    python -m llm.run --dataset climate2 --model gpt --examples 0 --send   # sends the requests

Run from `src/`. One call asks one outcome of one participant; each call is repeated `--repeats` times. Replies are
written to `outputs/llm/<dataset>/<model>_<examples>.jsonl`, one line per call. On restart, finished calls are
skipped and failed calls are sent again.

Where participants did a task before the questions (the gratitude writing conditions), the model first completes
that task. Each model does this once per participant. The reply is kept in `<model>_task.jsonl` and is the first turn
of every call for that participant, in all repeats and with any number of examples. Do not start two runs of the same
model on gratitude at the same time, because each would produce its own replies.

The test participants are those marked `common_test` in `data/models/splits.csv.gz`. With `--examples 5`, `10` or
`25` the examples shown are the ones used in the paper, read from the stored response files in `data/responses/`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from . import prompt
from .datasets import DATASETS
from .providers import CALL, MODELS

REPOSITORY = Path(__file__).resolve().parents[2]
ATTEMPTS = 5
FILE_NAME = {"gpt": "GPT", "gemini": "Gemini", "deepseek": "DeepSeek"}


def test_participants(dataset: str) -> dict[str, list[str]]:
    """{outcome: participant IDs} of the test participants on which all models are scored."""
    ids: dict[str, list[str]] = {}
    with gzip.open(REPOSITORY / "data/models/splits.csv.gz", "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["dataset"] == dataset and row["common_test"] == "1":
                ids.setdefault(row["outcome"], []).append(row["participant_id"])
    return ids


def stored_examples(dataset: str, n_examples: int) -> dict[tuple[str, str], list[str]]:
    """{(outcome, participant): example participant IDs} used in the paper, in the order shown."""
    path = REPOSITORY / f"data/responses/{dataset}/GPT_Few-shot-{n_examples}.json"
    stored = json.loads(path.read_text())
    shared = stored["metadata"].get("example_ids", {})  # with 25 examples every participant sees the same 25
    examples = {}
    for record in stored["results"]:
        for outcome in record["predictions"]:
            examples[(outcome, record["participant_id"])] = record.get("example_ids") or shared[outcome]
    return examples


def read_records(path: Path) -> list[dict]:
    """The records saved so far; a last line that was not written completely is dropped from the file."""
    if not path.exists():
        return []
    content = path.read_bytes()
    complete = content[:content.rfind(b"\n") + 1]
    if complete != content:
        path.write_bytes(complete)
    return [json.loads(line) for line in complete.decode("utf-8").splitlines()]


def request_seed(dataset: str, outcome: str, participant: str, n_examples: int, repeat: int) -> int:
    text = f"{dataset}|{outcome}|{participant}|{n_examples}|{repeat}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % 2_000_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--examples", type=int, default=0, choices=[0, 5, 10, 25])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--outcomes", nargs="*")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--send", action="store_true", help="send the requests (default: only build the prompts)")
    args = parser.parse_args()

    dataset = DATASETS[args.dataset]()
    rows = dataset.participants()
    targets = test_participants(args.dataset)
    examples = stored_examples(args.dataset, args.examples) if args.examples else {}
    example_cache: dict[tuple[str, str], prompt.Example] = {}

    jobs = []
    for outcome in args.outcomes or dataset.outcomes:
        for participant in targets[outcome]:
            shown = examples.get((outcome, participant), [])
            for other in shown:
                if (outcome, other) not in example_cache:
                    example_cache[(outcome, other)] = dataset.example(rows[other], outcome)
            for repeat in range(1, args.repeats + 1):
                jobs.append((outcome, participant, repeat, shown))

    folder = REPOSITORY / f"outputs/llm/{args.dataset}"
    out = folder / f"{FILE_NAME[args.model]}_{args.examples}.jsonl"
    task_file = folder / f"{FILE_NAME[args.model]}_task.jsonl"
    done = {(record["outcome"], record["participant_id"], record["repeat"])
            for record in read_records(out) if "error" not in record}
    pending = [job for job in jobs if job[:3] not in done]
    # The reply to each participant's task, used in all calls for that participant.
    task_replies: dict[str, str] = {record["participant_id"]: record["reply"] for record in read_records(task_file)}
    task_jobs = sorted({participant for _, participant, _, _ in pending
                        if dataset.task(rows[participant]) is not None} - set(task_replies))
    print(f"{args.dataset}, {MODELS[args.model]}, {args.examples} examples: {len(jobs)} calls, {len(pending)} to do"
          + (f", after {len(task_jobs)} task calls" if task_jobs else ""))

    def messages_for(outcome: str, participant: str, shown: list[str]):
        row = rows[participant]
        question = dataset.question(row, outcome)
        task = dataset.task(row)
        messages = prompt.build_messages(
            dataset.profile(row), dataset.materials(row, outcome), question,
            [example_cache[(outcome, other)] for other in shown],
            task=task, task_reply=task_replies.get(participant, "") if task else "")
        return question, messages

    if not args.send:
        if jobs:
            print("\n--- first prompt (nothing was sent) ---")
            outcome, participant, _, shown = jobs[0]
            for message in messages_for(outcome, participant, shown)[1]:
                print(f"[{message['role']}]\n{message['content'] or '(the reply to the task)'}\n")
        return

    folder.mkdir(parents=True, exist_ok=True)
    lock = Lock()

    def do_task(participant: str) -> None:
        row = rows[participant]
        messages = [{"role": "system", "content": prompt.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt.task_message(dataset.profile(row), dataset.materials(row, ""),
                                                                    dataset.task(row))}]
        seed = request_seed(args.dataset, "task", participant, 0, 1)
        error = ""
        for attempt in range(ATTEMPTS):
            try:
                reply = CALL[args.model](messages, seed)
                if prompt.extract_json(reply) is None:
                    raise ValueError("the reply is not a JSON object")
                with lock, task_file.open("a") as handle:
                    handle.write(json.dumps({"participant_id": participant, "reply": reply}, ensure_ascii=False) + "\n")
                task_replies[participant] = reply
                return
            except Exception as exc:  # a failed or invalid reply is asked again
                error = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < ATTEMPTS:
                    time.sleep(2.0 * 2 ** attempt)
        print(f"task failed for {participant}: {error}")

    def work(job) -> None:
        outcome, participant, repeat, shown = job
        record = {"participant_id": participant, "outcome": outcome, "repeat": repeat, "example_ids": shown}
        if dataset.task(rows[participant]) is not None and participant not in task_replies:
            record["error"] = "no reply to the task"
            with lock, out.open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            return
        question, messages = messages_for(outcome, participant, shown)
        seed = request_seed(args.dataset, outcome, participant, args.examples, repeat)
        error = ""
        for attempt in range(ATTEMPTS):
            try:
                reply = CALL[args.model](messages, seed)
                answers = prompt.parse_response(reply, question)
                if answers is None:
                    raise ValueError(f"reply does not match the response format: {reply[:200]!r}")
                record.update(reply=reply, responses=answers,
                              prediction=dataset.score(rows[participant], outcome, answers))
                break
            except Exception as exc:  # a failed or invalid reply is asked again
                error = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < ATTEMPTS:
                    time.sleep(2.0 * 2 ** attempt)
        else:
            record["error"] = error
        with lock, out.open("a") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(do_task, task_jobs))
        list(pool.map(work, pending))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
