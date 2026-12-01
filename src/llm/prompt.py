"""Prompt format shared by every dataset.

One system prompt and one user-message layout are used for all datasets:

    # YOUR PROFILE          the participant's background, in words
    # SURVEY MATERIALS      what the participant saw before the questions
    # SURVEY QUESTION       the items of one outcome, numbered Q1..Qn
    # RESPONSE FORMAT       a JSON object with one value per item

Few-shot prompts append a block of example participants to the system prompt.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert at predicting how specific individuals answer surveys. You will be given a profile that contains factual background and prior questionnaire responses, as well as materials that are part of the survey context. Your goal is to predict how this specific person would likely think, feel, and respond in this situation, given their background and the materials they are presented with. The survey materials are reproduced verbatim; any second-person wording in them refers to the person whose response you are predicting, not to you. Prioritize consistency with the person's background and prior responses rather than general norms or idealized answers. Follow the response format EXACTLY as requested (e.g., JSON only). No extra keys, no comments, no markdown, no trailing text. Treat each question as part of the same survey session; keep predictions internally consistent with the profile and your previous predictions."
)

SEPARATOR = "\n\n---\n\n"
NO_MATERIALS = "No materials were shown before the survey questions."


@dataclass(frozen=True)
class Item:
    """One survey item: its wording and the numeric answers it accepts."""

    key: str                      # name of the item in the original data
    text: str                     # wording shown to the participant
    minimum: float | None = None  # smallest valid answer
    maximum: float | None = None  # largest valid answer (None = no upper limit)
    labels: tuple[tuple[int, str], ...] = ()  # (answer, label) pairs of the response scale
    integer: bool = True          # answers must be whole numbers
    null_label: str = ""          # if set, the item may be answered with null (e.g. "not applicable")
    label: str = ""               # short wording used when the item is listed in few-shot examples (default: text)
    context: str = ""             # text shown directly before the item, e.g. the page the question is about


@dataclass(frozen=True)
class Question:
    """The items of one outcome as they are asked in one call."""

    items: tuple[Item, ...]
    intro: str = ""   # text shown before the items
    outro: str = ""   # text shown after the items


@dataclass(frozen=True)
class Task:
    """Something the participant did before the questions and that the model does first, in a turn of its own."""

    instruction: str      # what the model is asked to do
    response_format: str  # the JSON format of its reply


@dataclass(frozen=True)
class Example:
    """A few-shot example: another participant's profile and observed answers."""

    profile: str
    answers: tuple[tuple[str, str], ...]  # (item wording that participant saw, answer)
    note: str = ""


def number(value: float) -> str:
    """A number as text: whole numbers without decimals, other numbers with at most two decimals."""
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:.2f}".rstrip("0").rstrip(".")


def scale_text(item: Item) -> str:
    """Describe the valid answers of an item, e.g. 'integer from 0 to 100; 0 = Not at all; 100 = Extremely'."""
    kind = "integer" if item.integer else "number"
    if item.minimum is not None and item.maximum is not None:
        parts = [f"{kind} from {number(item.minimum)} to {number(item.maximum)}"]
    elif item.minimum is not None:
        parts = [f"{kind} of at least {number(item.minimum)}"]
    else:
        parts = [kind]
    parts += [f"{number(value)} = {label}" for value, label in item.labels]
    if item.null_label:
        parts.append(f"null = {item.null_label}")
    return "; ".join(parts)


def question_text(question: Question) -> str:
    """Render the items as Q1..Qn. A scale shared by all items is stated once after the items."""
    scales = [scale_text(item) for item in question.items]
    shared = len(scales) > 1 and len(set(scales)) == 1
    blocks = [question.intro] if question.intro else []
    for index, (item, scale) in enumerate(zip(question.items, scales), start=1):
        block = f"{item.context}\n\n" if item.context else ""
        block += f"Q{index}: {item.text}"
        if not shared:
            block += f"\nResponse scale: {scale}."
        blocks.append(block)
    if shared:
        blocks.append(f"Response scale for every question: {scales[0]}.")
    if question.outro:
        blocks.append(question.outro)
    return "\n\n".join(blocks)


def response_format(question: Question) -> str:
    fields = ", ".join(
        f'"Q{index}": {"<number or null>" if item.null_label else "<number>"}'
        for index, item in enumerate(question.items, start=1)
    )
    return (
        "Respond in the following JSON format only, with no additional text:\n"
        "{" + fields + "}"
    )


def user_message(profile: str, materials: str, question: Question) -> str:
    return SEPARATOR.join([
        f"# YOUR PROFILE\n\n{profile}",
        "# SURVEY MATERIALS",
        materials or NO_MATERIALS,
        f"# SURVEY QUESTION\n\n{question_text(question)}",
        f"# RESPONSE FORMAT\n\n{response_format(question)}",
    ])


def example_block(examples: list[Example]) -> str:
    """Profiles and observed answers of other participants, appended to the system prompt."""
    lines = [
        "# EXAMPLES FROM OTHER PARTICIPANTS",
        f"Below are the profiles of {len(examples)} other participants in the same survey and their actual "
        "answers to the survey question you will be asked about. Each answer is labelled with "
        "the question wording that participant saw.",
    ]
    for index, example in enumerate(examples, start=1):
        body = [f"## Participant {index}", example.profile]
        if example.note:
            body.append(example.note)
        body.append("Actual answers:")
        body.extend(f"- {label}: {answer}" for label, answer in example.answers)
        lines.append("\n".join(body))
    return "\n\n".join(lines)


def task_message(profile: str, materials: str, task: Task) -> str:
    """First turn of a two-turn conversation: the participant's task, which the model completes."""
    return SEPARATOR.join([
        f"# YOUR PROFILE\n\n{profile}",
        "# SURVEY MATERIALS",
        materials or NO_MATERIALS,
        f"# TASK\n\n{task.instruction}",
        f"# RESPONSE FORMAT\n\n{task.response_format}",
    ])


def build_messages(profile: str, materials: str, question: Question,
                   examples: list[Example] | None = None,
                   task: Task | None = None, task_reply: str = "") -> list[dict[str, str]]:
    """The messages of one call.

    Zero-shot when `examples` is empty; otherwise the example block follows the system prompt. With a `task`, the
    conversation has two turns: the task message and the model's earlier reply to it (`task_reply`), then the
    question. The profile and the materials are then in the first turn only.
    """
    system = SYSTEM_PROMPT
    if examples:
        system += SEPARATOR + example_block(examples)
    if task is None:
        turns = [{"role": "user", "content": user_message(profile, materials, question)}]
    else:
        turns = [
            {"role": "user", "content": task_message(profile, materials, task)},
            {"role": "assistant", "content": task_reply},
            {"role": "user", "content": SEPARATOR.join([f"# SURVEY QUESTION\n\n{question_text(question)}",
                                                        f"# RESPONSE FORMAT\n\n{response_format(question)}"])},
        ]
    return [{"role": "system", "content": system}, *turns]


def extract_json(text: str) -> dict[str, Any] | None:
    """The JSON object in a reply. A code fence around it, or text around the braces, is tolerated."""
    stripped = (text or "").strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", stripped).strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            return None
        try:
            value = json.loads(match.group())
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def parse_response(text: str, question: Question) -> dict[str, Any] | None:
    """Return {item key: answer} if the reply is a JSON object with a valid answer for every item, else None."""
    reply = extract_json(text)
    keys = [f"Q{index}" for index in range(1, len(question.items) + 1)]
    if reply is None or set(reply) != set(keys):
        return None
    answers: dict[str, Any] = {}
    for key, item in zip(keys, question.items):
        value = reply[key]
        if value is None:
            if not item.null_label:
                return None
            answers[item.key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None
        if item.integer and float(value) != int(value):
            return None
        if item.minimum is not None and value < item.minimum:
            return None
        if item.maximum is not None and value > item.maximum:
            return None
        answers[item.key] = int(value) if item.integer else float(value)
    return answers
