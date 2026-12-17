import math
import random
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpo import task
from grpo.algorithm import group_advantages, grpo_loss, pad_batch, token_logprobs
from grpo.sampling import generate
from grpo.train import Trainer, micro_batches, parser


def tiny_model(vocab=32, seed=0):
    torch.manual_seed(seed)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=vocab, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                                        tie_word_embeddings=True)).eval()


@pytest.mark.parametrize("text,value", [
    ("so \\boxed{42}", 42), ("\\boxed{1,234.50}", 1234.5), ("\\boxed{\\$18}", 18), ("\\boxed{-3}", -3),
    ("first \\boxed{1} then \\boxed{2}", 2), ("\\boxed{\\text{5 apples}}", 5),
    ("no box 7", None), ("\\boxed{", None), ("\\boxed{x}", None), ("\\boxed{3 or 4}", None)])
def test_boxed_answers(text, value):
    assert task.boxed_answer(text) == value


def test_lenient_scoring_accepts_unboxed_answers():
    assert task.reward("The answer is 18.", 18) == 0 and task.lenient_correct("The answer is 18.", 18)
    assert not task.lenient_correct("\\boxed{17}, not 18", 18)


def test_advantages_compare_within_a_question():
    adv = group_advantages(torch.tensor([1., 0., 0., 0., 1., 1., 1., 1.]), 4)
    assert adv[0] == pytest.approx(math.sqrt(3), rel=1e-3) and adv[1] == pytest.approx(-1 / math.sqrt(3), rel=1e-3)
    assert torch.all(adv[4:] == 0)


def test_loss_gradient_is_reinforce_when_policies_match():
    logp = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss, _ = grpo_loss(logp, logp.detach(), torch.tensor([2.0, -1.0]))
    loss.sum().backward()
    assert logp.grad.tolist() == [-2.0, 1.0]


def test_clipping_stops_the_gradient():
    logp = torch.tensor([0.5], requires_grad=True)
    grpo_loss(logp, torch.tensor([0.0]), torch.tensor([1.0]))[0].sum().backward()
    assert logp.grad.item() == 0


def test_kl_penalty_is_zero_only_at_the_reference():
    logp = torch.tensor([-1.0, -1.0])
    _, kl = grpo_loss(logp, logp, torch.zeros(2), ref_logp=torch.tensor([-1.0, -2.0]), kl_weight=1.0)
    assert kl[0] == 0 and kl[1] > 0


def test_logprobs_match_the_plain_computation():
    model = tiny_model()
    prompts, outs = [[1, 2, 3], [4, 5]], [[6, 7], [8, 9, 10]]
    ids, att, mask = pad_batch(prompts, outs, 0, "cpu")
    with torch.no_grad():
        got = token_logprobs(model, ids, att, mask, chunk=2)
        want = []
        for p, c in zip(prompts, outs):
            lp = model(torch.tensor([p + c])).logits[0].log_softmax(-1)
            want += [lp[len(p) - 1 + i, t] for i, t in enumerate(c)]
    torch.testing.assert_close(got, torch.stack(want), atol=1e-5, rtol=1e-5)


def test_batched_greedy_sampling_matches_one_at_a_time():
    """Padding, caching and dropping finished rows must not change any answer."""
    model, rng = tiny_model(seed=3), random.Random(0)
    prompts = [[rng.randrange(2, 32) for _ in range(rng.randrange(1, 12))] for _ in range(12)]
    got = generate(model, prompts, 40, {5, 9, 17}, 0, temperature=0, compact_every=4)
    for p, g in zip(prompts, got):
        ids = list(p)
        while len(ids) - len(p) < 40:
            with torch.no_grad():
                ids.append(int(model(torch.tensor([ids])).logits[0, -1].argmax()))
            if ids[-1] in {5, 9, 17}:
                break
        assert g == ids[len(p):]


def test_micro_batches_cover_everything_within_budget():
    lengths = [random.Random(i).randrange(10, 400) for i in range(50)]
    batches = list(micro_batches(lengths, 1000))
    assert sorted(i for b in batches for i in b) == list(range(50))
    assert all(len(b) == 1 or max(lengths[i] for i in b) * len(b) <= 1000 for b in batches)


def test_training_learns_a_toy_task(monkeypatch):
    """Reward answers that contain token 7. The full training step must make them common."""
    monkeypatch.setattr(task, "build_prompt", lambda tok, q: q)
    monkeypatch.setattr(task, "reward", lambda text, answer: float(7 in text))
    tok = SimpleNamespace(eos_token_id=1, pad_token_id=0, batch_decode=lambda x, skip_special_tokens: x)
    args = parser().parse_args(["--out", "x", "--lr", "3e-3", "--max-new-tokens", "4", "--samples", "8"])
    trainer = Trainer(args, tiny_model(), tok, "cpu")
    questions = [dict(question=[2 + i, 3], answer=0) for i in range(8)]
    rewards = [trainer.step(questions, s)["reward"] for s in range(40)]
    assert sum(rewards[:3]) / 3 < 0.5 and sum(rewards[-5:]) / 5 > 0.9


def test_whole_run_keeps_test_questions_out_of_training(monkeypatch, tmp_path):
    """Runs main() end to end and checks which questions each part of it used."""
    import json
    import sys
    import transformers
    from grpo import train as T

    data = dict(train=[dict(question=f"train {i}", answer=1.0) for i in range(40)],
                test=[dict(question=f"test {i}", answer=1.0) for i in range(6)])
    tok = SimpleNamespace(eos_token_id=1, pad_token_id=0, batch_decode=lambda x, skip_special_tokens: [str(i) for i in x],
                          save_pretrained=lambda path: None)
    trained, evaluated = [], []
    monkeypatch.setattr(task, "load", lambda split: list(data[split]))
    monkeypatch.setattr(task, "build_prompt", lambda t, q: [2 + int(q.split()[1]) % 20, 3])
    monkeypatch.setattr(task, "reward", lambda text, answer: float("7" in text))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name: tok)
    real = transformers.AutoModelForCausalLM.from_pretrained
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda name, **k: tiny_model() if name == "tiny" else real(name, **k))
    step, evaluate = T.Trainer.step, T.Trainer.evaluate
    monkeypatch.setattr(T.Trainer, "step", lambda s, q, i: (trained.extend(x["question"] for x in q), step(s, q, i))[1])
    monkeypatch.setattr(T.Trainer, "evaluate", lambda s, r: (evaluated.append({x["question"] for x in r}), evaluate(s, r))[1])
    monkeypatch.setattr(sys, "argv", ["train", "--model", "tiny", "--out", str(tmp_path), "--steps", "6", "--eval-every", "3",
                                      "--val-questions", "8", "--questions", "4", "--max-new-tokens", "4", "--max-drop", "9",
                                      "--lr", "3e-3", "--warmup", "1"])
    T.main()
    log = json.loads((tmp_path / "log.json").read_text())
    val, tests = evaluated[1], {f"test {i}" for i in range(6)}
    assert list(log["test"]) == ["start", "last", "best on validation"] and len(log["eval"]) == 3
    assert evaluated[0] == tests and evaluated[-1] == tests and len(val) == 8 and not val & tests
    assert not set(trained) & (val | tests)
    assert log["train"][0]["kl"] < 1e-4 < log["train"][-1]["kl"]
