import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from train.checkpoint import load_checkpoint, save_checkpoint
from train.data import ShardBatches
from train.run import TrainConfig, _amp, train


@pytest.mark.parametrize(("capability", "dtype"), [
    ((7, 5), torch.float16), ((8, 0), torch.bfloat16), ((8, 9), torch.bfloat16),
])
def test_colab_auto_precision(monkeypatch, capability, dtype):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.amp, "GradScaler", lambda device: "scaled", raising=False)
    assert _amp(torch.device("cuda"), "auto") == (dtype, "scaled" if dtype == torch.float16 else None)
    if dtype == torch.float16:
        with pytest.raises(ValueError, match="bf16"):
            _amp(torch.device("cuda"), "bf16")


@pytest.fixture
def tiny(tmp_path):
    index = {
        "vocab_size": 64, "latent_dim": 8, "tokenizer_sha256": "test",
        "stats": {"mean": [1.] * 8, "std": [2.] * 8},
        "shards": [],
    }
    gen = torch.Generator().manual_seed(123)
    i = 0
    for file, count in (("a.pt", 3), ("b.pt", 6), ("c.pt", 4)):
        rows = []
        for _ in range(count):
            i += 1
            rows.append({"id": str(i), "tokens": torch.tensor([1, i + 3, 2]), "speaker_id": i % 2,
                         "latents": torch.randn(i % 4 + 1, 8, generator=gen).half()})
        torch.save(rows, tmp_path / file)
        index["shards"].append({"file": file, "count": count})
    (tmp_path / "index.json").write_text(json.dumps(index))
    config = Path(__file__).resolve().parents[1] / "configs" / "train.json"
    cfg = replace(TrainConfig(**json.loads(config.read_text())), batch_size=2, grad_accum=2,
                  warmup_steps=2, total_steps=5, save_every=1, val_fraction=0.25,
                  model=dict(d_model=32, n_layers=1, n_heads=4, ff_dim=64,
                             flow_width=32, flow_blocks=1, dropout=0.1))
    return cfg, index


def test_batches(tmp_path, tiny):
    cfg, index = tiny
    data = ShardBatches(tmp_path, index, cfg)
    stream = data.training()
    first = [next(stream) for _ in range(12)]
    prior = [i for b in first[:data.batches_per_epoch] for i in b[0][:, 1].tolist()]
    val = [i for b in data.validation() for i in b[0][:, 1].tolist()]
    assert set(prior).isdisjoint(val)
    assert len(set(prior + val)) == 13
    for i in range(len(first)):
        resumed = next(data.training(i))
        assert all(torch.equal(x, y) for x, y in zip(first[i], resumed))
    batch = data.collate([
        {"tokens": torch.tensor([1, 2]), "speaker_id": 0, "latents": torch.ones(1, 8) * 5},
        {"tokens": torch.tensor([1, 4, 2]), "speaker_id": 1, "latents": torch.ones(2, 8)},
    ])
    assert batch[0][0, 2].item() == 0 and batch[4].tolist() == [1, 2]
    assert batch[3][0, 0, 0].item() == 2 and batch[3][0, 1, 0].item() == 0


def test_train_resume_is_exact_and_previews_isolated(tmp_path, tiny, monkeypatch):
    cfg, _ = tiny
    preview_runs = []

    def fake_save(model, root, stats, output_dir):
        assert not model.training
        assert stats["mean"] == [1.] * 8
        torch.rand(45)
        random.random()
        for i in range(6):
            (output_dir / f"{i}.wav").touch()
        preview_runs.append(output_dir)

    monkeypatch.setitem(sys.modules, "infer.stream", SimpleNamespace(save_previews=fake_save))
    a, b = tmp_path / "interrupted", tmp_path / "continuous"
    assert train(a, tmp_path, cfg, device="cpu", max_steps=2) == 2
    assert train(a, tmp_path, cfg, device="cpu") == 5
    assert train(b, tmp_path, cfg, device="cpu", previews=False) == 5
    assert len(preview_runs) == 5
    assert len(list((a / "checkpoints").glob("*.pt"))) == 3
    sa, sb = load_checkpoint(a), load_checkpoint(b)
    assert sa["micro_step"] == 10
    assert sa["validation"] == sb["validation"]
    for k in sa["model"]:
        torch.testing.assert_close(sa["model"][k], sb["model"][k], atol=0, rtol=0)
    assert sa["optimizer"]["param_groups"][0]["lr"] == cfg.min_lr
    assert cfg.lr(1) == cfg.max_lr / 2 and cfg.lr(2) == cfg.max_lr
    with pytest.raises(ValueError, match="batch_size"):
        train(a, tmp_path, replace(cfg, batch_size=3), device="cpu")


def test_fallback_and_explicit_path(tmp_path):
    assert load_checkpoint(tmp_path) is None
    save_checkpoint(tmp_path, {"step": 1}, 3)
    newest = save_checkpoint(tmp_path, {"step": 2}, 3)
    newest.write_bytes(b"truncated")
    with pytest.warns(UserWarning, match="SHA256"):
        assert load_checkpoint(tmp_path)["step"] == 1
    with pytest.raises(ValueError, match="SHA256"):
        load_checkpoint(tmp_path, newest)
