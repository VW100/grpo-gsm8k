# grpo-gsm8k

[![CI](https://github.com/VW100/grpo-gsm8k/actions/workflows/ci.yml/badge.svg)](https://github.com/VW100/grpo-gsm8k/actions/workflows/ci.yml)

Reinforcement learning for a language model, written from scratch. It implements GRPO, the algorithm introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300) and later used for DeepSeek-R1, in about 400 lines of PyTorch. It teaches Qwen2.5-0.5B-Instruct to solve school maths problems (GSM8K) on two free Kaggle T4 GPUs, without an RL library.

| Test accuracy | Run 1 (seed 0) | Run 2 (seed 1) |
|---|---|---|
| Before training | 48.1% | 48.1% |
| After training, checkpoint picked on held-out questions | **55.8%** (step 300) | **56.5%** (step 400) |
| After training, last checkpoint | 57.2% (step 419) | 55.3% (step 429) |

All 1,319 test questions, with the model always taking its most likely next token. The two runs differ only in the random seed, which changes the order of the training questions and the answers sampled. The picked checkpoint is the main result because it was chosen without looking at the test set. It gained 7.7 points in run 1 and 8.4 in run 2 (95% intervals 3.9 to 11.5 and 4.6 to 12.2). The last checkpoints scored within 1.5 points of the picked ones, one higher and one lower, which is within the noise. Qwen [reports](https://qwenlm.github.io/blog/qwen2.5-llm/) 49.6% for the model before training, with its own prompt.

The model from run 2 can be [downloaded](#download-the-model).

![Accuracy during training](results/accuracy.png)

Run 1 made nearly all of its gain in the first 100 steps. Run 2 climbed more slowly, with a dip at step 200, but both were at about 71% by step 300. These questions come from the GSM8K training set, which the model has probably seen before. That would explain why it does better on them than on the test set, even before training.

**Is it only learning to write shorter answers?** Answers became about a fifth shorter (310 tokens before training, 240 and 258 at the two picked checkpoints), and 5% of the original model's answers hit the 512-token limit used for testing. So I let the original model write up to 1,536 tokens. Its accuracy went from 48.3% to 48.4%, which means the limit does not explain the gain. (This was a separate run, so it differs slightly from the table.)

In training the limit is 320 tokens, and there it does matter: the original model scores only 36.9% with it. Part of the quick rise in reward at the start probably comes from answers that now finish in time.

Reward, answer length and the distance from the start model follow almost the same path in both runs:

![Reward, answer length and KL](results/training.png)

## How it works

Each step does four things:

1. **Sample.** The model writes 8 answers to each of 64 questions.
2. **Reward.** An answer gets 1 if the number inside `\boxed{}` is right, otherwise 0. Nothing else is rewarded.
3. **Compare.** Each answer is scored against the other 7 for the same question. This replaces PPO's second "value" network. If all 8 are right, or all wrong, the question teaches nothing and is skipped.
4. **Update.** Answers that beat their group become more likely and the rest less likely. A KL penalty holds the model near where it started.

| File | Contents |
|---|---|
| [`algorithm.py`](grpo/algorithm.py) | Advantages, log-probabilities and the GRPO loss |
| [`sampling.py`](grpo/sampling.py) | Batched generation that drops finished answers |
| [`task.py`](grpo/task.py) | GSM8K, answer checking and the reward |
| [`train.py`](grpo/train.py) | The training loop, for one or more GPUs |

**Fitting on a T4.** The optimizer needs full-precision weights, while sampling is faster in half precision, so the trainer keeps a copy of each. Only the positions that predict an answer token go through the output layer, because logits for the full 151,000-word vocabulary would not fit. Answers of similar length are trained together to limit padding.

## How the accuracy is measured

- **In these runs the test set is used only before and after training**, on all 1,319 questions. (Earlier trials for the learning rate did use part of it, see [below](#differences-from-the-paper).) The best checkpoint is picked with 512 training questions that were held back.
- **Two scores.** The strict score needs a correct boxed number. The lenient score also accepts a correct last number without a box. If only the strict score rose, the model would just have learned the format. Before training the lenient score is 0.9 points higher (49.0%). After training the two are equal in both runs.

## Run it

```
pip install -e ".[dev]"
python -m pytest
torchrun --nproc_per_node 2 -m grpo.train --out runs/kl --hours 7.5              # run 1
torchrun --nproc_per_node 2 -m grpo.train --out runs/seed1 --hours 7.5 --seed 1   # run 2
python -m grpo.train --out runs/quick --steps 50 --test-questions 200             # one GPU

python scripts/length_limit.py --out results/length_limit.json
python scripts/plots.py results/kl.json results/seed1.json    # copies of runs/kl/log.json and runs/seed1/log.json
```

Training saves the checkpoint that does best on the held-out questions in `runs/<name>/best`.

## Download the model

The checkpoint picked in run 2 (56.5% on the test set) is attached to the [v1.0 release](https://github.com/VW100/grpo-gsm8k/releases/tag/v1.0) in half precision, about 1 GB. The weights of run 1 were not kept.

```
gh release download v1.0 -R VW100/grpo-gsm8k -D model
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("model")
model = AutoModelForCausalLM.from_pretrained("model", dtype=torch.float32)  # float16 is fine on a GPU
question = ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
            "friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck "
            "egg. How much in dollars does she make every day at the farmers' market?")
messages = [{"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": question}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(text, return_tensors="pt", add_special_tokens=False)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

This is the first test question. The model works through it step by step and ends with `\boxed{18}`, which is right, in about half a minute on a CPU. The weights are a fine-tune of Qwen2.5-0.5B-Instruct and keep its Apache 2.0 licence.

## Differences from the paper

- **A much smaller model.** 0.5 billion parameters instead of 7 billion. The paper went from 82.9% to 88.2% on GSM8K, so the two results cannot be compared directly.
- **A simpler reward.** The final answer is either right or wrong. The paper trains a second model to score answers.
- **Less data.** 6,961 GSM8K questions. The paper uses about 144,000, from GSM8K and MATH.
- **Smaller groups.** 8 answers per question instead of 64, and at most 320 tokens each in training instead of 1,024.
- **A higher learning rate.** 3e-6 instead of 1e-6. I picked it in two short trial runs without the KL penalty, scored on 384 of the test questions, so the test set was not completely untouched. At 1e-5 accuracy fell from 49% to 31%.
- **Long answers count for more.** The loss is averaged over all tokens. The paper averages within each answer first.

The KL weight (0.04) and the single update per batch match the paper. Two runs are too few to measure how much the result varies between seeds, but both gained 7 to 9 points, so the gain does not depend on a lucky seed.

MIT licence.
