"""CPU-only checks for frame alignment, causal caching and the flow path."""
from unittest.mock import patch

import pytest
import torch

from model import MiniPhonon, ModelConfig


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        cfg = ModelConfig(vocab_size=16, latent_dim=8, d_model=32, n_layers=2,
                          n_heads=4, ff_dim=64, flow_width=32, dropout=0.0)
        yield MiniPhonon(cfg)


def batch():
    return (torch.tensor([[1, 4, 2, 0, 0], [1, 5, 6, 7, 2]]),
            torch.tensor([3, 5]), torch.tensor([0, 1]),
            torch.randn(2, 5, 8), torch.tensor([3, 5]))


def test_default_budget():
    with torch.device("meta"):
        network = MiniPhonon(ModelConfig())
    assert 8_000_000 <= sum(p.numel() for p in network.lm.parameters()) <= 12_000_000
    assert 1_500_000 <= sum(p.numel() for p in network.flow.parameters()) <= 2_000_000
    assert network.lm.speaker.num_embeddings == 2


def test_padding_and_gradients(model):
    tokens, lengths, speakers, frames, counts = batch()
    torch.manual_seed(13)
    original = model(tokens, lengths, speakers, frames, counts)
    original["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert (model.lm.speaker.weight.grad.abs().sum(1) > 0).all()
    tokens[0, 3:] = 15
    frames[0, 3:] = 20
    torch.manual_seed(13)
    changed = model(tokens, lengths, speakers, frames, counts)
    for key in ("loss", "flow_loss", "eos_loss"):
        torch.testing.assert_close(original[key], changed[key])


def test_causality_and_eos_alignment(model):
    tokens, lengths, speakers, frames, counts = batch()
    model.eval()
    hidden, logits = model.lm(tokens, lengths, speakers, frames)
    altered = frames.clone()
    altered[:, 1] += 10
    other, _ = model.lm(tokens, lengths, speakers, altered)
    torch.testing.assert_close(hidden[:, :2], other[:, :2])
    assert not torch.allclose(hidden[:, 2], other[:, 2])
    # Every real frame target is non-stop. One extra state predicts stop.
    expected = sum(
        torch.nn.functional.softplus(row[:n]).sum()
        + model.config.eos_pos_weight * torch.nn.functional.softplus(-row[n])
        for row, n in zip(logits, counts)
    ) / (counts + 1).sum()
    result = model(tokens, lengths, speakers, frames, counts)
    torch.testing.assert_close(result["eos_loss"], expected)


def test_stream_cache_matches_teacher_forcing(model):
    tokens, lengths, speakers, frames, counts = batch()
    model.eval()
    hidden, _ = model.lm(tokens, lengths, speakers, frames)
    for b, count in enumerate(counts.tolist()):
        forced = list(frames[b:b + 1, :count].split(1, dim=1))
        with patch.object(model.flow, "sample", side_effect=forced) as sample:
            actual = list(model.stream(tokens[b:b + 1, :lengths[b]], speakers[b].item(),
                                       max_frames=count, min_frames=count))
        assert len(actual) == count
        cached = torch.cat([call.args[0] for call in sample.call_args_list], dim=1)
        torch.testing.assert_close(cached[0], hidden[b, :count], rtol=1e-5, atol=2e-6)


def test_cfm_path_and_euler_direction(model):
    target, h = torch.randn(2, 3, 8), torch.randn(2, 3, 32)
    torch.manual_seed(23)
    noise = torch.randn_like(target)
    t = torch.rand_like(target[..., :1])
    torch.manual_seed(23)
    with patch.object(model.flow, "forward", return_value=target - noise) as velocity:
        error = model.flow.loss(target, h)
        torch.testing.assert_close(error, torch.zeros_like(error))
        x, times, _ = velocity.call_args.args
        torch.testing.assert_close(x, noise + t * (target - noise))
        torch.testing.assert_close(times, t)

    for steps in (6, 8):
        with patch.object(model.flow, "forward", return_value=target) as velocity:
            result = model.flow.sample(h, steps=steps, temperature=0)
            torch.testing.assert_close(result, target)
            assert [c.args[1].item() for c in velocity.call_args_list] == pytest.approx(
                [k / steps for k in range(steps)])


def test_stream_bounds_and_seed(model):
    tokens = torch.tensor([[1, 4, 2]])
    model.eval()
    with torch.no_grad():
        model.lm.stop.weight.zero_()
        model.lm.stop.bias.fill_(20)
    frames = list(model.stream(tokens, 0, max_frames=5, min_frames=2))
    assert len(frames) == 2 and frames[0].shape == (1, 1, 8)
    with torch.no_grad():
        model.lm.stop.bias.fill_(-20)

    def run(speaker_id):
        generator = torch.Generator().manual_seed(99)
        return torch.cat(list(model.stream(tokens, speaker_id, max_frames=3,
                                           steps=6, generator=generator)), dim=1)
    a = run(1)
    assert a.shape == (1, 3, 8) and torch.isfinite(a).all()
    torch.testing.assert_close(a, run(1))
    assert not torch.allclose(a, run(0))
    with pytest.raises(ValueError):
        run(2)


def test_bfloat16_autocast_keeps_loss_and_integration_in_float(model):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        losses = model(*batch())
        model.eval()
        frames = list(model.stream(torch.tensor([[1, 4, 2]]), 0, max_frames=2, min_frames=2))
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all()
               for t in [*losses.values(), *frames])
    losses["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
