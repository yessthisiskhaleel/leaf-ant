"""Joint reader input and inference invariants; no optimizers or backward passes."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from leafant import LeafAnt
from leafant.joint_reader import joint_inputs


def paired_batch():
    return SimpleNamespace(state_ids=torch.tensor([[0, 11, 12, 2, 1], [0, 21, 2, 1, 1]]),
        state_mask=torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]]), q_row=torch.tensor([0, 0, 1]),
        question_ids=torch.tensor([[31, 32, 1], [41, 1, 1], [51, 52, 53]]),
        question_mask=torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1]]))


def test_pairs_preserve_each_question_and_its_state_without_padding_tokens():
    ids, mask, states, questions = joint_inputs(paired_batch(), 12)
    assert [ids[i][mask[i]].tolist() for i in range(3)] == [
        [0, 31, 32, 2, 2, 11, 12, 2], [0, 41, 2, 2, 11, 12, 2], [0, 51, 52, 53, 2, 2, 21, 2]]
    assert states.tolist() == [2, 2, 1] and questions.tolist() == [2, 1, 3]


def test_long_questions_leave_bounded_state_content_and_keep_all_separators():
    batch = paired_batch()
    batch.question_ids = torch.tensor([[31, 32, 33, 34, 35, 36]] * 3)
    batch.question_mask = torch.ones(3, 6, dtype=torch.long)
    ids, mask, states, questions = joint_inputs(batch, 8)
    assert ids.shape == (3, 8) and mask.all()
    assert questions.tolist() == [3, 3, 3] and states.tolist() == [1, 1, 1]
    assert ids[0].tolist() == [0, 31, 32, 33, 2, 2, 11, 2]


def config():
    return dict(d_model=16, n_heads=2, set_layers=1, dropout=0, separate_question_encoding=True,
        question_conditioned_abstention=True, joint_state_question_encoding=True, max_question_len=24,
        max_state_len=48, max_opt_len=16, encoder_cache_bytes=1000000,
        tokenizer={'kind': 'hash', 'vocab_size': 128},
        tower={'kind': 'tiny', 'vocab_size': 128, 'd_model': 16, 'n_layers': 1, 'n_heads': 2, 'dropout': 0, 'max_len': 64})


def test_choice_output_identifiers_are_independent_of_option_encoding():
    from leafant.format import normalize_questions

    criteria = {'r:2': 'Queue payments', 'r:1': 'Queue support'}
    questions = {'ordinary': {'criteria': criteria},
                 'output_ids': {'criteria': criteria, 'choice_definitions_only': True},
                 'descriptions': {'criteria': list(criteria.values())}}
    ordinary, ids, descriptions = normalize_questions(questions)
    assert ordinary['options'] == ['r:2: Queue payments', 'r:1: Queue support']
    assert ids['options'] == descriptions['options'] == list(criteria.values())
    assert ids['labels'] == ordinary['labels'] == list(criteria)

    agent = LeafAnt.build(config(), 'cpu')
    answers = agent.predict('The charge was duplicated.', questions)['answers']
    mapped = answers['output_ids']
    assert list(mapped['probabilities']) == list(criteria)
    assert list(mapped['probabilities'].values()) == pytest.approx(
        list(answers['descriptions']['probabilities'].values()), abs=1e-7, rel=0)
    assert criteria[mapped['choice']] == answers['descriptions']['choice']


def test_joint_reading_keeps_option_order_and_cache_equivalence_for_multiple_questions():
    agent = LeafAnt.build(config(), 'cpu')
    questions = {'intent': {'type': 'choice', 'instructions': 'Choose the supported intent.', 'criteria': ['a', 'b', 'c']},
                 'claim': {'type': 'noul', 'instructions': 'Does the text support the claim?'}}
    original = agent.predict('The passage supports category b.', questions)
    reverse = {**questions, 'intent': {**questions['intent'], 'criteria': ['c', 'b', 'a']}}
    repeated = agent.predict('The passage supports category b.', reverse)
    agent.configure_encoder_cache(0)
    uncached = agent.predict('The passage supports category b.', questions)
    for qid in questions:
        for label, probability in original['answers'][qid]['probabilities'].items():
            assert np.isclose(probability, repeated['answers'][qid]['probabilities'][label], atol=1e-6)
            assert np.isclose(probability, uncached['answers'][qid]['probabilities'][label], atol=1e-6)
    assert all('state_tokens_for_question' in answer for answer in original['answers'].values())


def test_joint_reader_has_no_extra_weights_and_requires_question_encoding():
    joint = LeafAnt.build(config(), 'cpu')
    standard = LeafAnt.build({**config(), 'joint_state_question_encoding': False}, 'cpu')
    assert joint.model.state_dict().keys() == standard.model.state_dict().keys()
    assert sum(p.numel() for p in joint.model.parameters()) == sum(p.numel() for p in standard.model.parameters())
    with pytest.raises(ValueError, match='joint reading'):
        LeafAnt.build({**config(), 'separate_question_encoding': False, 'question_conditioned_abstention': False}, 'cpu')


def test_joint_reader_reuses_only_identical_bounded_question_state_pairs():
    agent = LeafAnt.build(config(), 'cpu')
    questions = {'choice': {'criteria': ['a', 'b'], 'instructions': 'Choose an option.'},
                 'confirm': {'type': 'noul', 'instructions': 'Does the state support this?'}}
    first_state = 'Check the premises and compare all alternatives.'
    other_state = 'Another passage has different evidence and a longer alternative to read.'
    first = agent.predict(first_state, questions)
    again = agent.predict(first_state, questions)
    assert again['answers'] == first['answers']
    assert again['usage']['batch_encoder_cache']['encoded_sequences'] == 0

    mixed = agent.predict_batch([first_state, other_state], [questions, questions])
    assert mixed[0]['usage']['batch_encoder_cache']['encoded_sequences'] == len(questions)
    assert agent.encoder_cache_stats()['resident_bytes'] <= config()['encoder_cache_bytes']
    agent.configure_encoder_cache(0)
    uncached = agent.predict_batch([first_state, other_state], [questions, questions])
    for cached_row, reference_row in zip(mixed, uncached):
        for qid in questions:
            cached = cached_row['answers'][qid]
            reference = reference_row['answers'][qid]
            assert cached['decision'] == reference['decision']
            assert cached['abstention'] == reference['abstention']
            assert cached['probabilities'] == pytest.approx(reference['probabilities'], abs=1e-6)
