"""Bounded question/state pairs for a shared encoder, without additional weights."""
from __future__ import annotations

import torch


def joint_inputs(batch, max_len):
    """Build [CLS] question [SEP][SEP] state [SEP], one pair per question.

    State batches carry their boundary tokens; separate question batches contain
    raw question tokens. Options remain separately encoded, so this reader never
    places option positions into the context encoder.
    """
    if max_len < 6 or getattr(batch, "question_ids", None) is None:
        raise ValueError("joint reading requires separate question tokens and a context limit of at least 6")
    states = batch.state_ids[batch.q_row]
    state_lengths = batch.state_mask[batch.q_row].sum(-1).long() - 2
    question_lengths = batch.question_mask.sum(-1).long()
    used_questions = question_lengths.clamp(max=max_len - 5)
    used_states = torch.minimum(state_lengths, max_len - used_questions - 4)
    lengths = used_questions + used_states + 4
    width = int(lengths.max().item())
    positions = torch.arange(width, device=states.device)[None, :]
    q_index = (positions - 1).expand(len(states), -1).clamp(0, batch.question_ids.size(1) - 1)
    s_index = (positions - used_questions[:, None] - 2).clamp(0, states.size(1) - 1)
    ids = torch.zeros((len(states), width), dtype=states.dtype, device=states.device)
    question_part = (positions >= 1) & (positions <= used_questions[:, None])
    state_part = (positions >= used_questions[:, None] + 3) & (positions < lengths[:, None] - 1)
    ids = torch.where(question_part, batch.question_ids.gather(1, q_index), ids)
    ids = torch.where(state_part, states.gather(1, s_index), ids)
    separators = states.gather(1, (state_lengths + 1)[:, None])
    separator_part = (positions == used_questions[:, None] + 1) | \
        (positions == used_questions[:, None] + 2) | (positions == lengths[:, None] - 1)
    ids = torch.where(separator_part, separators, ids)
    ids[:, 0] = states[:, 0]
    mask = positions < lengths[:, None]
    return ids, mask, used_states, used_questions
