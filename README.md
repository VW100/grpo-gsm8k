# grpo-gsm8k

[![CI](https://github.com/VW100/grpo-gsm8k/actions/workflows/ci.yml/badge.svg)](https://github.com/VW100/grpo-gsm8k/actions/workflows/ci.yml)

Reinforcement learning for a language model, written from scratch. It implements GRPO, the algorithm introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300) and later used for DeepSeek-R1, in about 400 lines of PyTorch. It teaches Qwen2.5-0.5B-Instruct to solve school maths problems (GSM8K) on two free Kaggle T4 GPUs, without an RL library.

| | Test accuracy | Accepting unboxed answers | Tokens per answer |
|---|---|---|---|
| Before training | 48.1% | 49.0% | 310 |
| After training, checkpoint picked on held-out questions (step 300) | **55.8%** | 55.8% | 240 |
| After training, last checkpoint (step 419) | 57.2% | 57.2% | 251 |

All 1,319 test questions, with the model always taking its most likely next token. The gain is 7.7 points (95% interval 3.9 to 11.5). The picked checkpoint is the main result because it was chosen without looking at the test set. The last one scored a little higher, which is within the noise. Qwen [reports](https://qwenlm.github.io/blog/qwen2.5-llm/) 49.6% for the model before training, with its own prompt.

![Accuracy during training](results/accuracy.png)

Nearly all of the gain comes in the first 100 of 419 steps. These questions come from the GSM8K training set, which the model has probably seen before. That would explain why it does better on them than on the test set, even before training.

**Is it only learning to write shorter answers?** Answers became about a fifth shorter, and 5% of the original model's answers hit the 512-token limit used for testing. So I let the original model write up to 1,536 tokens. Its accuracy went from 48.3% to 48.4%, which means the limit does not explain the gain. (This was a separate run, so it differs slightly from the table.)

In training the limit is 320 tokens, and there it does matter: the original model scores only 36.9% with it. Part of the quick rise in reward at the start probably comes from answers that now finish in time.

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

- **In this run the test set is used only before and after training**, on all 1,319 questions. (Earlier trials for the learning rate did use part of it, see [below](#differences-from-the-paper).) The best checkpoint is picked with 512 training questions that were held back.
- **Two scores.** The strict score needs a correct boxed number. The lenient score also accepts a correct last number without a box. If only the strict score rose, the model would just have learned the format.

## Run it

```
pip install -e ".[dev]"
python -m pytest
torchrun --nproc_per_node 2 -m grpo.train --out runs/kl --hours 7.5
python -m grpo.train --out runs/quick --steps 50 --test-questions 200     # one GPU

python scripts/length_limit.py --out results/length_limit.json
python scripts/plots.py results/kl.json                                  # a copy of runs/kl/log.json
```

Training saves the best model in `runs/kl/best`. I did not keep the weights from the run above, so there is no model to download.

## Differences from the paper

- **A much smaller model.** 0.5 billion parameters instead of 7 billion. The paper went from 82.9% to 88.2% on GSM8K, so the two results cannot be compared directly.
- **A simpler reward.** The final answer is either right or wrong. The paper trains a second model to score answers.
- **Less data.** 6,961 GSM8K questions. The paper uses about 144,000, from GSM8K and MATH.
- **Smaller groups.** 8 answers per question instead of 64, and at most 320 tokens each in training instead of 1,024.
- **A higher learning rate.** 3e-6 instead of 1e-6. I picked it in two short trial runs without the KL penalty, scored on 384 of the test questions, so the test set was not completely untouched. At 1e-5 accuracy fell from 49% to 31%.
- **Long answers count for more.** The loss is averaged over all tokens. The paper averages within each answer first.

The KL weight (0.04) and the single update per batch match the paper. This is one training run, so I cannot say how much the result would vary with another random seed.

MIT licence.
