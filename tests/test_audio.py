"""No model downloads. Exercise model contracts, real FLAC I/O and resume."""
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data_prep import quality, synthesize
from data_prep.audio_store import write_jsonl
from data_prep.files import records


@pytest.fixture()
def config():
    obj = json.loads((Path(__file__).parents[1] / "configs/audio.json").read_text(encoding="utf8"))
    obj["synthesis"].update(shard_size=4, commit_size=2, batch_size=2)
    return obj


def test_metrics_and_boundaries(config):
    rate = quality.error_rate
    assert rate("ＡＩ，开会！", "a i 开会", "mix") == 0
    assert rate("We're here.", "WE’RE HERE", "en") == 0
    assert rate("a b c", "a b C D", "en") == pytest.approx(1 / 3)
    assert rate("中国", "国", "zh") == 0.5
    assert rate("", "", "zh") == 1
    assert rate("花了3.14元", "花了314元", "zh") > 0
    assert quality.longest_silence(np.r_[np.zeros(48000), np.ones(480), np.zeros(960)], -45) == 2
    stats = {"transcript": "中" * 19, "duration": 3, "longest_silence": 1.2}
    row = {"text": "中" * 20, "lang": "zh"}
    assert not quality.evaluate(row, stats, config["quality"])["reasons"]
    stats.update(transcript="中" * 18, duration=12.1, longest_silence=1.22)
    assert quality.evaluate(row, stats, config["quality"])["reasons"] == ["cer", "duration", "silence"]


def test_wrappers(config, monkeypatch):
    class FakeQwen:
        @staticmethod
        def from_pretrained(name, **kwargs):
            return FakeQwen()

        def get_supported_speakers(self):
            return ["uncle_fu", "serena"]

        def generate_custom_voice(self, **kwargs):
            return kwargs

    monkeypatch.setitem(sys.modules, "qwen_tts", SimpleNamespace(Qwen3TTSModel=FakeQwen))
    qwen = synthesize.Qwen(config["synthesis"], "cpu")
    rows = [
        {"id": str(i), "text": "x", "speaker_id": i % 2, "lang": lang}
        for i, lang in enumerate(("zh", "en", "mix"))
    ]
    params = qwen(rows)
    assert params["language"] == ["Chinese", "English", "Auto"]
    assert params["speaker"] == ["Uncle_Fu", "Serena", "Uncle_Fu"]

    model = SimpleNamespace(generate=lambda **kw: [{"text": "<|zh|><|NEUTRAL|>" + kw["language"]}])
    monkeypatch.setitem(sys.modules, "funasr", SimpleNamespace(AutoModel=lambda **kw: model))
    asr = quality.Recognizers(config["quality"], "cpu")
    assert asr("zh", [np.zeros(8000)]) == ["zh"]
    assert asr("mix", [np.zeros(8000)]) == ["auto"]

    def decode(model, features, options):
        assert options.language == "en"
        assert features.shape[1:] == (128, 3000)
        return [SimpleNamespace(text="hello") for _ in features]

    monkeypatch.setitem(sys.modules, "whisper", SimpleNamespace(
        load_model=lambda *args, **kw: SimpleNamespace(dims=SimpleNamespace(n_mels=128)),
        pad_or_trim=lambda w: w,
        log_mel_spectrogram=lambda w, n_mels, device: torch.zeros((n_mels, 3000), device=device),
        DecodingOptions=SimpleNamespace, decode=decode,
    ))
    assert asr("en", [np.zeros(8000)] * 2) == ["hello", "hello"]


def test_disconnect_and_resume(tmp_path, config, monkeypatch):
    lang = ["en", "zh", "mix", "en", "mix"]
    rows = [
        {"id": f"a_{i}", "text": tag, "lang": tag, "category": tag, "speaker_id": i % 2}
        for i, tag in enumerate(lang)
    ]
    path = tmp_path / "manifests/text.jsonl"
    write_jsonl(path, rows)
    calls = []

    def engine(batch, retry=False):
        if len(calls) == 2 and len(batch) == 2:
            raise KeyboardInterrupt()
        calls.extend(r["id"] for r in batch)
        wave = 0.3 * np.sin(np.arange(24_000 * 4) * 0.04)
        return [wave if r["id"] != "a_4" else wave * 0 for r in batch], 24_000

    cfg = config["synthesis"]
    monkeypatch.setattr(synthesize, "Qwen", lambda *_: engine)
    with pytest.raises(KeyboardInterrupt):
        synthesize.synthesize(tmp_path, cfg, "cpu")
    assert not (tmp_path / "audio/index.jsonl").exists()
    cfg["batch_size"] = 1
    synthesize.synthesize(tmp_path, cfg, "cpu")
    assert calls == [r["id"] for r in rows]
    assert not list((tmp_path / "audio/pending").glob("*.zip"))
    with zipfile.ZipFile(tmp_path / "audio/000000.zip") as archive:
        assert len(archive.namelist()) == 4
        assert archive.testzip() is None
    monkeypatch.setattr(synthesize, "Qwen", lambda *_: pytest.fail("loaded Qwen after completion"))
    synthesize.synthesize(tmp_path, cfg, "cpu", verify=True)
    asr_calls = []

    def asr(lang, waves):
        assert all(w.shape == (16_000 * 4,) for w in waves)
        asr_calls.extend([lang] * len(waves))
        return [lang] * len(waves)

    monkeypatch.setattr(quality, "Recognizers", lambda *_: asr)
    summary = quality.quality(tmp_path, config, "cpu")
    assert sorted(asr_calls) == sorted(lang)
    assert summary["rejection_reasons"] == {"silence": 1}
    assert [r["id"] for r in records(tmp_path / "qc/accepted.jsonl")] == calls[:4]
    assert quality.quality(tmp_path, config, "cpu") == summary
    assert len(asr_calls) == 5
    rows[0]["text"] = "changed"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="config changed"):
        synthesize.synthesize(tmp_path, cfg, "cpu")

def test_split_and_retry_invalid_waveforms():
    def engine(rows, retry=False):
        if len(rows) > 1:
            raise RuntimeError("out of memory")
        wave = np.sin(np.arange(240)) if retry else np.full(240, np.nan)
        return [wave], 24_000

    files = synthesize.synth_batch(engine, [{"id": "a"}, {"id": "b"}])
    assert list(files) == ["a.flac", "b.flac"]
    assert all(f.startswith(b"fLaC") for f in files.values())
