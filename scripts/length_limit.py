"""Greedy test accuracy of a model under several answer-length limits, from one set of answers.

python scripts/length_limit.py --model Qwen/Qwen2.5-0.5B-Instruct --out results/length_limit.json
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo import task
from grpo.sampling import generate

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--out", required=True)
p.add_argument("--limits", type=int, nargs="+", default=[320, 512, 1024, 1536])
p.add_argument("--questions", type=int, default=None)
p.add_argument("--batch", type=int, default=48)
a = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if device == "cuda" else torch.float32)
model = model.to(device).eval()
stop = model.generation_config.eos_token_id
eos = {tok.eos_token_id} | set(stop if isinstance(stop, list) else [stop])
rows = sorted(task.load("test")[:a.questions], key=lambda r: len(r["question"]))
answers, start = [], time.time()


def save():
    """Cutting a greedy answer at a limit gives the same text as generating with that limit."""
    table = []
    for limit in a.limits:
        texts = tok.batch_decode([o[:limit] for _, o in answers], skip_special_tokens=True)
        pairs = [(t, r["answer"]) for t, (r, _) in zip(texts, answers)]
        table.append(dict(limit=limit, accuracy=sum(task.reward(*x) for x in pairs) / len(pairs),
                          lenient_accuracy=sum(task.lenient_correct(*x) for x in pairs) / len(pairs),
                          cut_off=sum(len(o) > limit or o[-1] not in eos for _, o in answers) / len(pairs)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(model=a.model, questions=len(answers), limits=table), indent=1))
    return table


for i in range(0, len(rows), a.batch):
    part = rows[i:i + a.batch]
    prompts = [task.build_prompt(tok, r["question"]) for r in part]
    answers += zip(part, generate(model, prompts, max(a.limits), eos, tok.pad_token_id, temperature=0))
    print(f"{len(answers)} questions, {time.time() - start:.0f} s",
          " ".join(f"{t['limit']}: {t['accuracy']:.1%} ({t['cut_off']:.1%} cut)" for t in save()), flush=True)
