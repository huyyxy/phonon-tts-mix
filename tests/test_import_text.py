import json

import pytest

from data_prep.import_text import convert
from data_prep.text import inputs


@pytest.mark.parametrize("fmt,category,content,expected", [
    ("aishell3", "zh", "sample.wav\t今 jin1 天 tian1", ["今天"]),
    ("id-text", "mix", "recording_id    来聊聊 football 吧。", ["来聊聊 football 吧。"]),
    ("dailydialog", "en", "Who is it ? __eou__ It's me ! __eou__", ["Who is it?", "It's me!"]),
    ("text", "hard", "\ufeff价格是12元。\n\n", ["价格是12元。"]),
    ("jsonl", "zh", '{"body":"天气\\n晴朗。","audio":"ignored.wav"}', ["天气 晴朗。"]),
])
def test_text_formats(tmp_path, fmt, category, content, expected):
    path = tmp_path / "source.txt"
    path.write_text(content)
    folder = tmp_path / "sources"
    convert(path, fmt, category, folder, name="sample", field="body")
    assert list(inputs(folder)) == [
        {"source": "sample", "category": category, "text": text + "\n"} for text in expected]


@pytest.mark.parametrize("fmt,row,expected", [
    ("wenetspeech", {"text": "天色渐晚", "subsets": ["L"]}, "天色渐晚"),
    ("gigaspeech", {"text_tn": "WELL <COMMA> WHY <QUESTIONMARK>", "subsets": ["{XL}"]},
     "WELL, WHY?"),
])
def test_segment_metadata(tmp_path, fmt, row, expected):
    path = tmp_path / "manifest.json"
    skipped = [dict(row, subsets=["{DEV}"]), dict(row, text="<NOISE>", text_tn="<NOISE>")]
    path.write_text(json.dumps({"audios": [{"segments": skipped}, {"segments": [row]}]}))
    out = convert(path, fmt, "zh" if fmt == "wenetspeech" else "en", tmp_path)
    assert out.read_text().splitlines() == [expected]


def test_libritts_reads_normalized_text_once_per_chapter(tmp_path):
    for chapter in ("a", "b"):
        folder = tmp_path / chapter
        folder.mkdir()
        (folder / "sample.normalized.txt").write_text("Separate sentence.")
        (folder / "sample.wav").write_bytes(b"\xff\x00")
    (tmp_path / "a/series.trans.tsv").write_text("id\t1.\tOne.\n")
    out = convert(tmp_path, "libritts", "en", tmp_path / "sources")
    assert out.read_text().splitlines() == ["One.", "Separate sentence."]


def test_invalid_input_and_limit(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text('{"text":"First."}\n{"no_text":"Second."}\n')
    with pytest.raises(ValueError, match=":2"):
        convert(path, "jsonl", "en", tmp_path)
    out = convert(path, "jsonl", "en", tmp_path, limit=1)
    assert out.read_text() == "First.\n"
    with pytest.raises(FileExistsError):
        convert(path, "jsonl", "en", tmp_path)
    wave = tmp_path / "test.wav"
    wave.write_bytes(b"never read")
    with pytest.raises(ValueError, match="plain transcript"):
        convert(wave, "text", "zh", tmp_path)
