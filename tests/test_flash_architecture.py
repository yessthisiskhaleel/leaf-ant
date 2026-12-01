"""Flash structural invariants; no optimizer, backward pass, or local training."""
import copy

import pytest
import torch

from leafant import LeafAnt
from leafant.model import cloud_model_config
from leafant.set_mixer import AdaptiveSetMixer

CFG = {"d_model": 32, "n_heads": 2, "set_layers": 1, "dropout": 0.,
       "set_mixer": "adaptive_latent", "set_inducing_points": 4, "set_exact_threshold": 8,
       "separate_question_encoding": True, "question_conditioned_abstention": True,
       "model_name": "leaf-ant-flash", "architecture_version": "flash/1",
       "tokenizer": {"kind": "hash", "vocab_size": 512},
       "tower": {"kind": "tiny", "vocab_size": 512, "d_model": 32, "n_layers": 1, "dropout": 0.}}


@pytest.mark.parametrize("k", [2, 32, 33, 77, 150, 256, 257, 512])
def test_flash_mixer_is_permutation_equivariant_at_both_branches(k):
    torch.manual_seed(42)
    mixer = AdaptiveSetMixer(32, 2, inducing_points=8, exact_threshold=32, dropout=0.).eval()
    values = torch.randn(1, k, 32)
    mask = torch.zeros(1, k, dtype=torch.bool)
    order = torch.randperm(k)
    with torch.no_grad():
        expected = mixer(values, mask)[:, order]
        actual = mixer(values[:, order], mask)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_flash_mixer_preserves_predictions_when_small_and_large_sets_share_a_batch():
    torch.manual_seed(42)
    mixer = AdaptiveSetMixer(32, 2, inducing_points=4, exact_threshold=8, dropout=0.).eval()
    values = torch.randn(3, 77, 32)
    live = torch.tensor([2, 8, 77])
    mask = torch.arange(77)[None] >= live[:, None]
    with torch.no_grad():
        batched = mixer(values, mask)
        for row, k in enumerate(live.tolist()):
            individual = mixer(values[row:row + 1, :k], mask[row:row + 1, :k])
            torch.testing.assert_close(batched[row, :k], individual[0], atol=2e-5, rtol=2e-5)
            assert (batched[row, k:] == 0).all()
        modified = values.clone()
        modified[mask] = 1e5
        torch.testing.assert_close(mixer(modified, mask), batched, atol=2e-5, rtol=2e-5)


def test_flash_checkpoint_roundtrip_and_cache_keep_same_decisions(tmp_path):
    a = LeafAnt.build(CFG)
    q = {"q": {"type": "choice", "instructions": "Which intent fits?",
                "criteria": {f"intent_{i}": f"operation {i}" for i in range(40)}}}
    expected = a.predict("operation 13", q)["answers"]
    a.configure_encoder_cache(1000000)
    assert a.predict("operation 13", q)["answers"] == expected
    a.save(str(tmp_path))
    b = LeafAnt.load(str(tmp_path))
    assert isinstance(b.model.mixer, AdaptiveSetMixer)
    assert b.config["architecture_version"] == "flash/1"
    assert b.predict("operation 13", q)["answers"] == expected
    permuted = copy.deepcopy(q)
    permuted["q"]["criteria"] = dict(reversed(list(q["q"]["criteria"].items())))
    actual = b.predict("operation 13", permuted)["answers"]["q"]
    assert actual["decision"] == expected["q"]["decision"]
    assert actual["probabilities"] == pytest.approx(expected["q"]["probabilities"], abs=2e-6)


def test_flash_abstention_features_include_question_context():
    a = LeafAnt.build(CFG)
    captured = []
    hook = a.model.act_head.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))
    q = {key: {"type": "choice", "instructions": text, "criteria": ["a", "b"]}
         for key, text in [("first", "alpha invoices"), ("second", "beta crashes")]}
    a.predict("same state", q)
    hook.remove()
    assert not torch.equal(captured[0][0, :32], captured[0][1, :32])


def test_flash_handles_all_primitives_and_declines_without_emitting_values():
    a = LeafAnt.build(CFG)
    a.configure_encoder_cache(1000000)
    q = {"intent": {"type": "choice", "criteria": {f"intent_{i}": None for i in range(40)}},
         "urgent": {"type": "noul", "instructions": "Is this urgent?"},
         "priority": {"type": "score", "criteria": ["low", "medium", "high"]}}
    result = a.predict("request", q)
    assert result["usage"]["forward_passes"] == 1
    assert set(result["answers"]) == set(q)
    for answer in result["answers"].values():
        assert sum(answer["probabilities"].values()) == pytest.approx(1., abs=1e-6)
        assert all(0 <= value <= 1 for value in answer["probabilities"].values())
    declined = a.predict("request", q, min_confidence=1.)
    assert all(answer["decision"] is None for answer in declined["answers"].values())


def test_cloud_architecture_mapping_preserves_flash_controls():
    raw = {**CFG, "backbone": "intfloat/multilingual-e5-small", "max_question_len": 128}
    shape = cloud_model_config({"model": raw, "data": {"max_state_len": 256, "max_opt_len": 48}})
    for key in ["set_mixer", "set_inducing_points", "set_exact_threshold",
                "question_conditioned_abstention", "architecture_version", "model_name"]:
        assert shape[key] == raw[key]
    assert shape["tower"]["name"] == raw["backbone"]


def test_flash_rejects_invalid_conditioning_or_padding():
    with pytest.raises(ValueError, match="separate question encoding"):
        LeafAnt.build({**CFG, "separate_question_encoding": False})
    mixer = AdaptiveSetMixer(32, 2, inducing_points=4, dropout=0.)
    with pytest.raises(ValueError, match="trailing padding"):
        mixer(torch.randn(1, 3, 32), torch.tensor([[False, True, False]]))
    with pytest.raises(ValueError, match="live option"):
        mixer(torch.randn(1, 3, 32), torch.ones(1, 3, dtype=torch.bool))


def test_default_threshold_retains_exact_path_and_can_route_small_sets_to_latents():
    mixer = AdaptiveSetMixer(32, 2, inducing_points=4, dropout=0., latent_train_probability=1.)
    calls = []
    first = mixer.small.register_forward_pre_hook(lambda module, args: calls.append("exact"))
    second = mixer.large[0].register_forward_pre_hook(lambda module, args: calls.append("latent"))
    with torch.no_grad():
        mixer.eval()
        mixer(torch.randn(1, 150, 32), torch.zeros(1, 150, dtype=torch.bool))
        assert calls == ["exact"]
        calls.clear()
        mixer(torch.randn(1, 257, 32), torch.zeros(1, 257, dtype=torch.bool))
        assert calls == ["latent"]
        calls.clear()
        # Forward-only routing verification; no backward pass or optimizer.
        mixer.train()
        mixer(torch.randn(1, 2, 32), torch.zeros(1, 2, dtype=torch.bool))
        assert calls == ["latent"]
    first.remove()
    second.remove()
