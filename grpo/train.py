"""GRPO training on GSM8K. Runs on one GPU, or on several with torchrun.

torchrun --nproc_per_node 2 -m grpo.train --out runs/main
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist

from . import task
from .algorithm import group_advantages, grpo_loss, pad_batch, token_logprobs
from .sampling import generate


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--hours", type=float, default=None, help="stop early after this much time")
    p.add_argument("--questions", type=int, default=32, help="questions per step on each GPU")
    p.add_argument("--samples", type=int, default=8, help="answers per question")
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--kl-weight", type=float, default=0.04, help="0.04 in the paper; 0 only measures the KL")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--micro-tokens", type=int, default=6000, help="padded tokens per backward pass")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-questions", type=int, default=512, help="training questions held out to pick the best model")
    p.add_argument("--test-questions", type=int, default=None, help="use fewer test questions, for quick checks")
    p.add_argument("--max-drop", type=float, default=0.10, help="stop if validation stays this far below the start")
    p.add_argument("--seed", type=int, default=0)
    return p


def micro_batches(lengths, max_tokens):
    """Groups similar lengths together so that little of each batch is padding."""
    batch, longest = [], 0
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        if batch and max(longest, lengths[i]) * (len(batch) + 1) > max_tokens:
            yield batch
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, lengths[i])
    if batch:
        yield batch


class Trainer:
    def __init__(self, args, model, tokenizer, device, rank=0, world=1):
        self.args, self.tok, self.device, self.rank, self.world = args, tokenizer, device, rank, world
        self.cuda = str(device).startswith("cuda")
        # Full-precision weights for the optimizer, a half-precision copy that writes the answers, and
        # a frozen copy of the start model for the KL term.
        self.model = model.float().to(device).train()  # checkpointing is only active in training mode
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.actor = copy.deepcopy(model).to(device=device, dtype=torch.float16 if self.cuda else torch.float32).eval()
        self.actor.gradient_checkpointing_disable()
        self.reference = copy.deepcopy(self.actor)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0,
                                     fused=self.cuda)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cuda, init_scale=1024.0)
        self.gen = torch.Generator(device).manual_seed(args.seed * 1000 + rank)
        eos = {tokenizer.eos_token_id} | set(getattr(tokenizer, "extra_stop_ids", []))
        self.eos, self.pad = eos, tokenizer.pad_token_id

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.cuda)

    @torch.no_grad()
    def sync_actor(self):
        for a, b in zip(self.actor.parameters(), self.model.parameters()):
            a.copy_(b)

    def total(self, *values):
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        if self.world > 1:
            dist.all_reduce(t)
        return t.tolist()

    def step(self, questions, step):
        a, start = self.args, time.time()
        prompts = [task.build_prompt(self.tok, q["question"]) for q in questions for _ in range(a.samples)]
        answers = [q["answer"] for q in questions for _ in range(a.samples)]
        outputs = generate(self.actor, prompts, a.max_new_tokens, self.eos, self.pad, a.temperature, self.gen)
        texts = self.tok.batch_decode(outputs, skip_special_tokens=True)
        rewards = torch.tensor([task.reward(t, y) for t, y in zip(texts, answers)])
        advantages = group_advantages(rewards, a.samples)
        sampled = time.time()

        # Questions answered all right or all wrong carry no signal, so they are left out.
        useful = [i for i in range(len(prompts)) if advantages[i] != 0]
        tokens = sum(len(outputs[i]) for i in useful)
        all_tokens, all_useful = self.total(tokens, len(useful))
        kl_sum = 0.0
        self.opt.zero_grad(set_to_none=True)
        lengths = [len(prompts[i]) + len(outputs[i]) for i in useful]
        for rows in micro_batches(lengths, a.micro_tokens):
            rows = [useful[r] for r in rows]
            ids, att, mask = pad_batch([prompts[i] for i in rows], [outputs[i] for i in rows], self.pad, self.device)
            adv = advantages[rows].to(self.device)[:, None].expand(mask.shape)[mask]
            with self.autocast():
                logp = token_logprobs(self.model, ids, att, mask, a.temperature)
                with torch.no_grad():
                    ref = token_logprobs(self.reference, ids, att, mask, a.temperature)
            # One update per batch, so the policy that wrote the answers is the current one.
            loss, kl = grpo_loss(logp, logp.detach(), adv, ref, a.clip, a.kl_weight)
            self.scaler.scale(loss.sum() / max(1, all_tokens)).backward()
            kl_sum += float(kl.detach().sum())
        if all_useful:
            if self.world > 1:
                for p in self.model.parameters():
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad)
            self.scaler.unscale_(self.opt)
            norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), a.max_grad_norm))
            for g in self.opt.param_groups:
                g["lr"] = a.lr * min(1.0, (step + 1) / a.warmup)
            self.scaler.step(self.opt)
            self.scaler.update()
            self.sync_actor()
        else:
            norm = 0.0
        n, r, length, cut, kl_sum = self.total(len(rewards), float(rewards.sum()), sum(map(len, outputs)),
                                               sum(o[-1] not in self.eos for o in outputs), kl_sum)
        return dict(step=step, reward=r / n, length=length / n, cut_off=cut / n, useful=all_useful / n,
                    kl=kl_sum / max(1, all_tokens), grad_norm=norm, sample_seconds=sampled - start,
                    seconds=time.time() - start)

    def evaluate(self, rows, batch=192):
        """Greedy accuracy. Each GPU answers its share of the questions."""
        mine = sorted(rows[self.rank::self.world], key=lambda r: len(r["question"]))
        strict = lenient = length = 0
        for i in range(0, len(mine), batch):
            part = mine[i:i + batch]
            prompts = [task.build_prompt(self.tok, r["question"]) for r in part]
            outputs = generate(self.actor, prompts, 512, self.eos, self.pad, temperature=0)
            for text, out, r in zip(self.tok.batch_decode(outputs, skip_special_tokens=True), outputs, part):
                strict += task.reward(text, r["answer"])
                lenient += task.lenient_correct(text, r["answer"])
                length += len(out)
        n, strict, lenient, length = self.total(len(mine), strict, lenient, length)
        return dict(accuracy=strict / n, lenient_accuracy=lenient / n, length=length / n, questions=int(n))


def main():
    args = parser().parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    device = f"cuda:{local}" if torch.cuda.is_available() else "cpu"
    if world > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="sdpa")
    stop = model.generation_config.eos_token_id
    tok.extra_stop_ids = stop if isinstance(stop, list) else [stop] if stop is not None else []
    trainer = Trainer(args, model, tok, device, rank, world)
    if rank == 0:
        task.load("train"), task.load("test")
    if world > 1:
        dist.barrier()
    train, test = task.load("train"), task.load("test")[:args.test_questions]
    # The test set is only touched before and after training. The best model is picked on held-out
    # training questions, because picking it on the test set would inflate the reported accuracy.
    random.Random(1234).shuffle(train)
    val, train = train[:args.val_questions], train[args.val_questions:]

    out, log, start = Path(args.out), dict(args=vars(args), gpus=world, train=[], eval=[], test={}), time.time()
    out.mkdir(parents=True, exist_ok=True)

    def save():
        if rank == 0:
            (out / "log.json").write_text(json.dumps(log))

    def record_eval(step):
        row = dict(step=step, hours=(time.time() - start) / 3600, **trainer.evaluate(val))
        log["eval"].append(row)
        if rank == 0:
            print(f"== step {step}: validation {row['accuracy']:.1%}, lenient {row['lenient_accuracy']:.1%}, "
                  f"{row['length']:.0f} tokens, {row['hours']:.2f} h", flush=True)
            if step and row["accuracy"] >= max(e["accuracy"] for e in log["eval"][1:]):
                trainer.actor.save_pretrained(out / "best")
                tok.save_pretrained(out / "best")
                log["best_step"] = step
        save()

    def record_test(name):
        log["test"][name] = trainer.evaluate(test)
        if rank == 0:
            r = log["test"][name]
            print(f"## test, {name}: {r['accuracy']:.1%}, lenient {r['lenient_accuracy']:.1%}, {r['length']:.0f} tokens, "
                  f"{r['questions']} questions", flush=True)
        save()

    def collapsed():
        limit = log["eval"][0]["accuracy"] - args.max_drop
        return len(log["eval"]) > 2 and all(e["accuracy"] < limit for e in log["eval"][-2:])

    record_test("start")
    record_eval(0)
    order, rng, position = list(range(len(train))), random.Random(args.seed), len(train)
    for step in range(args.steps):
        if position + args.questions * world > len(order):
            rng.shuffle(order)
            position = 0
        rows = order[position + rank * args.questions:position + (rank + 1) * args.questions]
        position += args.questions * world
        row = trainer.step([train[i] for i in rows], step)
        log["train"].append(row)
        if rank == 0 and step % 10 == 0:
            print(f"step {step:4d}  reward {row['reward']:.3f}  length {row['length']:.0f}  cut {row['cut_off']:.2f}  "
                  f"useful {row['useful']:.2f}  kl {row['kl']:.4f}  norm {row['grad_norm']:.2f}  "
                  f"{row['sample_seconds']:.1f}+{row['seconds'] - row['sample_seconds']:.1f} s", flush=True)
        over = torch.tensor([float(args.hours is not None and time.time() - start > args.hours * 3600)], device=device)
        if world > 1:
            dist.broadcast(over, 0)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps or over.item():
            record_eval(step + 1)
        if over.item() or collapsed():
            break
    record_test("last")
    if world > 1:
        dist.barrier()
    if (out / "best").exists():
        best = AutoModelForCausalLM.from_pretrained(out / "best", dtype=trainer.actor.dtype)
        trainer.actor.load_state_dict(best.state_dict())
        record_test("best on validation")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
