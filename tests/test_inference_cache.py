"""Encoder reuse tests: inference only, with no optimizer or model training."""
import copy

import pytest
import torch

from leafant import LeafAnt
from leafant.backbone import Tower
from leafant.inference_cache import EncoderCache

CFG = {"d_model": 32, "n_heads": 2, "set_layers": 1, "dropout": 0.0,
       "tokenizer": {"kind": "hash", "vocab_size": 512},
       "tower": {"kind": "tiny", "vocab_size": 512, "d_model": 32,
                 "n_layers": 1, "dropout": 0.0},
       "separate_question_encoding": True}
Q = {"q": {"type": "choice", "instructions": "Which subject is discussed?",
            "criteria": {"alpha": "alpha invoices", "beta": "beta crashes", "gamma": "gamma packages"}},
     "urgent": {"type": "noul", "instructions": "Is this urgent?"},
     "priority": {"type": "score", "criteria": ["low", "medium", "high"]}}


def test_cached_predictions_match_uncached_across_states_and_permutations():
    torch.manual_seed(42)
    agent = LeafAnt.build(CFG)
    states = ["alpha invoices today", "beta crashes without urgency", "gamma packages delayed"]
    baseline = [agent.predict(state, Q)["answers"] for state in states]
    agent.configure_encoder_cache(1_000_000)
    actual = [agent.predict(state, Q)["answers"] for state in states]
    for first, second in zip(baseline, actual):
        for qid in Q:
            assert first[qid]["decision"] == second[qid]["decision"]
            assert first[qid]["probabilities"] == pytest.approx(second[qid]["probabilities"], abs=2e-6)
            assert first[qid]["answer_confidence"] == pytest.approx(second[qid]["answer_confidence"], abs=1e-4)
    permuted = copy.deepcopy(Q)
    permuted["q"]["criteria"] = dict(reversed(list(Q["q"]["criteria"].items())))
    result = agent.predict(states[0], permuted)["answers"]
    assert result["q"]["probabilities"] == pytest.approx(actual[0]["q"]["probabilities"], abs=2e-6)
    assert agent.encoder_cache_stats()["hits"] > 0


def test_warm_cache_skips_question_and_option_encoder_calls():
    agent = LeafAnt.build(CFG)
    agent.configure_encoder_cache(1_000_000)
    calls = []
    handle = agent.model.state_tower.register_forward_pre_hook(lambda module, args: calls.append(len(args[0])))
    first = agent.predict("alpha invoices", Q)
    cold_calls = len(calls)
    second = agent.predict("beta crashes", Q)
    assert cold_calls == 3
    assert len(calls) - cold_calls == 1  # only the new state is encoded
    assert first["usage"]["batch_encoder_cache"]["misses"] > 0
    assert second["usage"]["batch_encoder_cache"]["encoded_sequences"] == 0
    assert second["usage"]["batch_encoder_cache"]["hits"] > 0
    handle.remove()


def test_reloading_weights_invalidates_cached_encoder_outputs():
    agent = LeafAnt.build(CFG)
    agent.configure_encoder_cache(1_000_000)
    agent.predict("alpha", Q)
    agent.predict("alpha", Q)
    assert agent.encoder_cache_stats()["hits"] > 0
    agent.model.load_state_dict(agent.model.state_dict())
    result = agent.predict("alpha", Q)
    assert result["usage"]["batch_encoder_cache"]["invalidations"] == 1
    assert result["usage"]["batch_encoder_cache"]["misses"] > 0


def test_cache_is_byte_bounded_and_deduplicates_sequences_within_batch():
    tower = Tower(32, d_model=8, n_layers=1, n_heads=2, dropout=0.0).eval()
    cache = EncoderCache(200)
    ids = torch.tensor([[1, 5, 2], [1, 5, 2], [1, 6, 2], [1, 7, 2]])
    mask = torch.ones_like(ids)
    calls = []
    handle = tower.register_forward_pre_hook(lambda module, args: calls.append(args[0].shape[0]))
    with torch.no_grad():
        hidden = cache.encode(tower, ids, mask)
    assert calls == [3]
    assert torch.equal(hidden[0], hidden[1])
    assert cache.stats()["reused_in_batch"] == 1
    assert cache.stats()["resident_bytes"] <= 200
    assert cache.stats()["entries"] == 2
    handle.remove()


def test_cache_does_not_drop_gradients_or_reuse_training_outputs():
    tower = Tower(32, d_model=8, n_layers=1, n_heads=2, dropout=0.0).eval()
    cache = EncoderCache(10000)
    ids, mask = torch.tensor([[1, 5, 2]]), torch.ones(1, 3, dtype=torch.long)
    with torch.no_grad():
        cache.encode(tower, ids, mask)
    with torch.enable_grad():
        hidden = cache.encode(tower, ids, mask)
    assert hidden.requires_grad
    assert cache.stats()["entries"] == 0
    tower.train()
    with torch.no_grad():
        cache.encode(tower, ids, mask)
    assert cache.stats()["entries"] == 0


def test_precision_change_invalidates_cache():
    tower = Tower(32, d_model=8, n_layers=1, n_heads=2, dropout=0.0).eval()
    cache = EncoderCache(10000)
    ids, mask = torch.tensor([[1, 5, 2]]), torch.ones(1, 3, dtype=torch.long)
    with torch.no_grad():
        cache.encode(tower, ids, mask)
        tower.double()
        hidden = cache.encode(tower, ids, mask)
    assert hidden.dtype == torch.float64
    assert cache.stats()["invalidations"] == 1


def test_padding_and_mask_are_part_of_sequence_identity():
    tower = Tower(32, d_model=8, n_layers=1, n_heads=2, dropout=0.0).eval()
    cache = EncoderCache(10000)
    ids = torch.tensor([[1, 5, 2, 0], [1, 6, 7, 2]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    with torch.no_grad():
        expected = tower(ids, mask)
        actual = cache.encode(tower, ids, mask)
        torch.testing.assert_close(actual[mask.bool()], expected[mask.bool()], atol=1e-6, rtol=1e-5)
        changed = mask.clone()
        changed[1, 1] = 0
        again = cache.encode(tower, ids, changed)
        expected = tower(ids, changed)
        torch.testing.assert_close(again[changed.bool()], expected[changed.bool()], atol=1e-6, rtol=1e-5)
    assert cache.stats()["misses"] == 3


def test_invalid_cache_limits_are_rejected():
    for limit in [-1, True, "100"]:
        with pytest.raises(ValueError):
            EncoderCache(limit)
