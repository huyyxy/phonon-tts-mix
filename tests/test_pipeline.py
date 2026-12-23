"""Offline corpus tests and opt-in integration with official Mimi weights."""
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import soundfile as sf
import torch

from data_prep.files import records
from data_prep.text import clean, prepare
from infer.stream import Synthesizer, write_wav
from model import MiniPhonon, ModelConfig
from model.codec import DIM, HOP, RATE, load_mimi
from tokenizer.train import train

PILOT = Path(__file__).parents[1] / "examples/pilot.jsonl"


def test_prepare_and_tokenize(tmp_path):
    assert clean("# **欢迎**来看 [项目](https://example.org)！🎧") == "欢迎来看 项目！"
    assert clean("图 ![标题](picture.jpg) 没了。") == "图 没了。"
    assert clean("bad\ufffd") == ""
    path = prepare(PILOT, tmp_path, 40)
    rows = list(records(path))
    assert Counter(r["category"] for r in rows) == {"zh": 16, "en": 14, "mix": 8, "hard": 2}
    for category in ("zh", "en", "mix", "hard"):
        c = Counter(r["speaker_id"] for r in rows if r["category"] == category)
        assert c[0] == c[1]
    before = path.read_bytes()
    prepare(PILOT, tmp_path, 40)
    with pytest.raises(ValueError, match="frozen"):
        prepare(PILOT, tmp_path, 40, seed=1)
    assert before == path.read_bytes()
    with pytest.raises(ValueError, match="Insufficient"):
        prepare(PILOT, tmp_path, 80)
    model = train(tmp_path, pilot=True)
    assert train(tmp_path, pilot=True) == model
    proc = spm.SentencePieceProcessor(model_file=str(model))
    text = "今天的 podcast，试用第 3 次。𠮷"
    assert proc.unk_id() not in proc.encode(text)
    assert proc.decode(proc.encode(text)) == text


def test_full_bpe(tmp_path):
    # Independent synthetic strings for the production vocabulary size check.
    root = tmp_path / "manifests"
    root.mkdir()
    rng = np.random.default_rng(123)
    with (root / "text.jsonl").open("w") as f:
        for _ in range(1800):
            text = "Test " + "".join(map(chr, rng.integers(0x4E00, 0x4E00 + 4500, 25)))
            print(json.dumps({"text": text}), file=f)
    proc = spm.SentencePieceProcessor(model_file=str(train(tmp_path)))
    assert proc.vocab_size() == 7000


@pytest.mark.skipif(not os.getenv("MINI_MIMI_PATH"), reason="Set MINI_MIMI_PATH to run frozen Mimi")
def test_actual_mimi(tmp_path):
    prepare(PILOT, tmp_path, 40)
    sp = spm.SentencePieceProcessor(model_file=str(train(tmp_path, pilot=True)))
    codec = load_mimi("cpu")
    x = torch.sin(torch.arange(HOP * 3 + 11) * 0.1)[None] * 0.2
    z = codec.encode(x)
    assert z.shape == (1, 4, DIM)
    with torch.inference_mode():
        codes = codec.net.encode(x[:, None])
        assert torch.equal(codec.net.quantizer.encode(z.transpose(1, 2)), codes)
        chunks = list(codec.decode(z.split(1, dim=1)))
        torch.testing.assert_close(torch.cat(chunks), codec.net.decode(codes).flatten(),
                                   atol=2e-4, rtol=1e-3)
    net = MiniPhonon(ModelConfig(vocab_size=sp.vocab_size())).eval()
    synth = Synthesizer(net, tmp_path, {"mean": [0.] * DIM, "std": [0.05] * DIM})
    path = tmp_path / "demo.wav"
    for speaker in (0, 1):
        stream = synth.stream("今天的 podcast。", speaker, steps=6, min_frames=2, max_frames=2)
        first, seconds = write_wav(path, stream)
        assert first >= 0 and seconds == 0.16 and sf.info(path).samplerate == RATE
