"""Real FLAC, ZIP, SentencePiece and Torch I/O. Only the pretrained Mimi is stubbed."""
import io
import json
import math
import zipfile

import numpy as np
import pytest
import sentencepiece as spm
import soundfile as sf
import torch
from torch.nn import functional as F

from data_prep import features
from data_prep.files import sha256
from model.codec import DIM, HOP, RATE
from tokenizer.train import train


class ToyCodec:
    def __init__(self):
        self.calls = 0
        self.interrupt_at = None

    def encode(self, audio):
        self.calls += 1
        if self.calls == self.interrupt_at:
            raise InterruptedError("simulated Colab disconnect")
        assert audio.ndim == 2 and audio.dtype == torch.float32
        padded = F.pad(audio, (0, -audio.shape[-1] % HOP))
        energy = padded.unfold(-1, HOP, HOP).square().mean(-1, keepdim=True)
        return energy * torch.linspace(1, 2, DIM)


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    root = tmp_path / "drive"
    for directory in ["audio", "qc", "manifests"]:
        (root / directory).mkdir(parents=True)
    texts = ["我们来试试合成语音。", "This is a test.", "今天训练 Mini Phonon。",
             "Different lengths in one batch.", "这里有一段新的中文语音。"]
    rows = []
    for i, duration in enumerate([3.1, 3.23, 3.18, 3.0, 3.19]):
        samples = round(duration * RATE)
        row = dict(id=str(i), speaker_id=i % 2, text=texts[i], duration=duration,
                   archive=f"audio/part{i // 3}.zip", member=f"{i}.flac")
        tone = (0.15 + i * 0.05) * np.sin(2 * np.pi * 400 * np.arange(samples) / RATE)
        buf = io.BytesIO()
        sf.write(buf, tone, RATE, format="FLAC")
        with zipfile.ZipFile(root / row["archive"], mode="a") as z:
            z.writestr(row["member"], buf.getvalue())
        rows.append(row)
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (root / "manifests/text.jsonl").write_text(lines)
    (root / "qc/accepted.jsonl").write_text(lines)
    train(root, pilot=True)
    codec = ToyCodec()
    monkeypatch.setattr(features, "load_mimi", lambda device: codec)
    return root, rows, codec


def _corrupt(path):
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)


def test_interrupt_and_resume_extract(pilot):
    root, rows, codec = pilot
    codec.interrupt_at = 2
    target = root / "features"
    with pytest.raises(InterruptedError):
        features.extract(root, shard_size=2, batch_size=2, device="cpu")
    valid = target / "00000.pt"
    assert valid.exists() and not (target / "index.json").exists()
    before = valid.stat().st_mtime_ns
    index = features.extract(root, shard_size=2, batch_size=2, device="cpu")
    assert codec.calls == 4 and valid.stat().st_mtime_ns == before
    assert [s["count"] for s in index["shards"]] == [2, 2, 1]
    assert index == json.loads((target / "index.json").read_text())

    sp = spm.SentencePieceProcessor(model_file=str(root / "tokenizer/bpe.model"))
    assert index["vocab_size"] == sp.vocab_size()
    all_rows = []
    for shard in index["shards"]:
        path = target / shard["file"]
        assert sha256(path) == shard["sha256"]
        all_rows.extend(torch.load(path, weights_only=True, map_location="cpu"))
    for item, expected in zip(all_rows, rows, strict=True):
        assert (item["id"], item["speaker_id"]) == (expected["id"], expected["speaker_id"])
        ids = item["tokens"]
        assert ids.dtype == torch.long and ids.ndim == 1
        assert ids.tolist() == sp.encode(expected["text"], add_bos=True, add_eos=True)
        nf = math.ceil(round(RATE * expected["duration"]) / HOP)
        assert item["latents"].dtype == torch.float16
        assert item["latents"].shape == (nf, DIM)
    latents = torch.cat([r["latents"] for r in all_rows]).double()
    stats = index["stats"]
    torch.testing.assert_close(torch.tensor(stats["mean"], dtype=torch.float64), latents.mean(0))
    torch.testing.assert_close(torch.tensor(stats["std"], dtype=torch.float64),
                               latents.std(0, unbiased=False))

    features.extract(root, shard_size=2, device="cpu")
    assert codec.calls == 4
    _corrupt(target / "00001.pt")
    repaired = features.extract(root, shard_size=2, device="cpu")
    assert codec.calls == 5 and repaired["stats"] == stats
    assert sha256(target / "00001.pt") == repaired["shards"][1]["sha256"]
    with pytest.raises(ValueError, match="shard size"):
        features.extract(root, shard_size=3, device="cpu")


def test_local_cache_reuse_and_repair(tmp_path, pilot):
    root, _, _ = pilot
    index = features.extract(root, shard_size=2, device="cpu")
    local = tmp_path / "content"
    cache = features.sync_shards(root, local)
    assert json.loads((cache / "index.json").read_text()) == index
    cache_file = cache / "00000.pt"
    before = cache_file.stat().st_mtime_ns
    _corrupt(cache / "00001.pt")
    (cache / "00002.pt").unlink()
    features.sync_shards(root, local)
    assert cache_file.stat().st_mtime_ns == before
    assert all(sha256(cache / s["file"]) == s["sha256"] for s in index["shards"])
    with pytest.raises(ValueError, match="local cache"):
        features.sync_shards(root, root)
    _corrupt(root / "features/00001.pt")
    with pytest.raises(IOError, match="Checksum"):
        features.sync_shards(root, tmp_path / "fresh")
    assert not (tmp_path / "fresh/features/index.json").exists()
    _corrupt(root / "tokenizer/bpe.model")
    with pytest.raises(ValueError, match="BPE"):
        features.sync_shards(root, local)


def test_resume_after_broken_metadata(pilot):
    root, _, codec = pilot
    before = features.extract(root, shard_size=2, device="cpu")
    marker = root / "features/00001.json"
    marker.write_text('{"file":')
    after = features.extract(root, shard_size=2, device="cpu")
    assert codec.calls == 4
    assert before["stats"] == after["stats"]
    assert json.loads(marker.read_text())["count"] == 2
