"""Batched sampling with a key/value cache."""
from __future__ import annotations

import torch


def left_pad(prompts: list[list[int]], pad: int, device):
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p, device=device)
        mask[i, width - len(p):] = 1
    return ids, mask


@torch.no_grad()
def generate(model, prompts, max_new_tokens: int, eos: set[int], pad: int, temperature=1.0, generator=None,
             compact_every=32):
    """Samples one completion per prompt and returns token lists, each including its stop token.

    Finished sequences are removed from the batch from time to time, so a few long answers do not
    keep the whole batch busy. temperature=0 means greedy.
    """
    from transformers import DynamicCache

    device = next(model.parameters()).device
    ids, mask = left_pad(prompts, pad, device)
    eos_ids = torch.tensor(sorted(eos), device=device)
    rows = torch.arange(len(prompts), device=device)  # which prompt each batch row belongs to
    out = torch.full((len(prompts), max_new_tokens), pad, dtype=torch.long, device=device)
    length = torch.full((len(prompts),), max_new_tokens, device=device)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    cache, position = DynamicCache(), mask.cumsum(1) - 1
    step_ids, step_pos = ids, position.clamp(min=0)
    for t in range(max_new_tokens):
        logits = model(input_ids=step_ids, attention_mask=mask, position_ids=step_pos, past_key_values=cache,
                       use_cache=True, logits_to_keep=1).logits[:, -1].float()
        if temperature == 0:
            token = logits.argmax(-1)
        else:
            token = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator)[:, 0]
        token = torch.where(done, torch.full_like(token, pad), token)
        out[rows, t] = token
        stopped = ~done & torch.isin(token, eos_ids)
        length[rows[stopped]] = t + 1
        done |= stopped
        if t % compact_every == compact_every - 1 or t == max_new_tokens - 1:
            if done.all():
                break
            if done.float().mean() > 0.2:
                keep = torch.nonzero(~done)[:, 0]
                cache.batch_select_indices(keep)
                rows, done, token, mask, step_pos = rows[keep], done[keep], token[keep], mask[keep], step_pos[keep]
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        step_ids, step_pos = token[:, None], step_pos[:, -1:] + 1
    return [out[i, :length[i]].tolist() for i in range(len(prompts))]
