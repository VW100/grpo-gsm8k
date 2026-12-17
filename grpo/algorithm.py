"""Group Relative Policy Optimization, from DeepSeekMath (Shao et al., 2024)."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-4) -> torch.Tensor:
    """Scores each answer against the other answers to the same question.

    This replaces PPO's value network. If every answer earns the same reward there is nothing to
    learn from the question, and its advantages are zero.
    """
    groups = rewards.view(-1, group_size)
    centred = groups - groups.mean(dim=1, keepdim=True)
    return (centred / (groups.std(dim=1, keepdim=True, unbiased=False) + eps)).view(-1)


def pad_batch(prompts, completions, pad: int, device):
    """Right-pads prompt + completion. `mask` marks the positions that predict a completion token."""
    width = max(len(p) + len(c) for p, c in zip(prompts, completions))
    ids = torch.full((len(prompts), width), pad, dtype=torch.long)
    attention = torch.zeros((len(prompts), width), dtype=torch.long)
    mask = torch.zeros((len(prompts), width - 1), dtype=torch.bool)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        n = len(p) + len(c)
        ids[i, :n] = torch.tensor(p + c)
        attention[i, :n] = 1
        mask[i, len(p) - 1:n - 1] = True
    return ids.to(device), attention.to(device), mask.to(device)


def token_logprobs(model, ids, attention, mask, temperature: float = 1.0, chunk: int = 512):
    """Log-probability of each completion token, as one flat vector over mask == True.

    Only completion positions reach the output layer, a chunk at a time, because the vocabulary is
    large enough for full-size logits to fill the GPU.
    """
    hidden = model.model(input_ids=ids[:, :-1], attention_mask=attention[:, :-1], use_cache=False)[0]
    hidden, targets = hidden[mask], ids[:, 1:][mask]

    def score(h, t):
        logits = model.lm_head(h).float() / temperature
        return -torch.nn.functional.cross_entropy(logits, t, reduction="none")

    parts = []
    for i in range(0, len(targets), chunk):
        h, t = hidden[i:i + chunk], targets[i:i + chunk]
        parts.append(checkpoint(score, h, t, use_reentrant=False) if torch.is_grad_enabled() else score(h, t))
    return torch.cat(parts)


def grpo_loss(logp, old_logp, advantages, ref_logp=None, clip: float = 0.2, kl_weight: float = 0.0):
    """Per-token loss: the clipped PPO objective plus an optional penalty for leaving the start model.

    All arguments are flat vectors over completion tokens. The penalty is the unbiased, always
    positive estimator r - 1 - log r from the paper, where r = reference / current probability.
    """
    ratio = torch.exp(logp - old_logp)
    loss = -torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
    kl = torch.zeros_like(logp)
    if ref_logp is not None:
        log_r = ref_logp - logp
        kl = torch.exp(log_r) - 1 - log_r
        loss = loss + kl_weight * kl
    return loss, kl
