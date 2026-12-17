"""GSM8K: grade-school maths problems with numeric answers."""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{}.jsonl"
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
NUMBER = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def load(split: str, folder="data") -> list[dict]:
    """Returns question and answer pairs for "train" or "test"."""
    path = Path(folder) / f"gsm8k_{split}.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(split), path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    return [dict(question=r["question"], answer=to_number(r["answer"].split("####")[-1])) for r in rows]


def to_number(text: str):
    """Reads "$1,234.50" as 1234.5. Returns None if there is no single number."""
    found = NUMBER.findall(text)
    if len(found) != 1:
        return None
    return float(found[0].replace("$", "").replace(",", ""))


def boxed_answer(text: str):
    """The number inside the last \\boxed{...}, or None."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, begin = 0, start + len("\\boxed")
    for i in range(begin, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return to_number(text[begin + 1:i])
    return None


def last_number(text: str):
    found = NUMBER.findall(text)
    return float(found[-1].replace("$", "").replace(",", "")) if found else None


def matches(value, answer) -> bool:
    return value is not None and abs(value - answer) < 1e-4


def reward(text: str, answer: float) -> float:
    """1 for a correct boxed answer, otherwise 0."""
    return float(matches(boxed_answer(text), answer))


def lenient_correct(text: str, answer: float) -> bool:
    """Also accepts an unboxed answer. Comparing both shows how much of a gain is only formatting."""
    boxed = boxed_answer(text)
    return matches(boxed if boxed is not None else last_number(text), answer)


def build_prompt(tokenizer, question: str) -> list[int]:
    text = tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
                                         tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]
