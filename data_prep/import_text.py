"""Convert one offline transcript source to a text file for data_prep.text."""
import argparse
import json
import os
import re
from pathlib import Path

from .files import atomic
from .text import QUOTAS

FORMATS = ("wenetspeech", "gigaspeech", "aishell3", "libritts", "dailydialog",
           "text", "jsonl", "id-text")
PUNCTUATION = {"COMMA": ",", "PERIOD": ".", "QUESTIONMARK": "?",
               "EXCLAMATIONPOINT": "!", "EXCLAMATIONMARK": "!"}


def _segments(path, fmt):
    import ijson

    giga = fmt == "gigaspeech"
    training = {"XS", "S", "M", "L", "XL"} if giga else {"S", "M", "L"}
    with path.open("rb") as stream:
        for row in ijson.items(stream, "audios.item.segments.item"):
            if "subsets" in row and not training.intersection(s.strip("{}") for s in row["subsets"]):
                continue
            text = row.get("text_tn" if giga else "text")
            if not text:
                continue
            if giga:
                for tag, mark in PUNCTUATION.items():
                    text = text.replace(f"<{tag}>", mark)
                text = re.sub(r"\s+([,.?!])", r"\1", text)
            if "<" not in text:  # skip residual non-speech annotations
                yield text


def _files(path, fmt):
    if fmt == "libritts" and path.is_dir():
        for folder, dirs, names in os.walk(path):
            dirs.sort()
            names = sorted(n for n in names if not n.startswith("."))
            # A chapter often contains both representations.
            tsv = [n for n in names if n.endswith(".trans.tsv")]
            for name in tsv or [n for n in names if n.endswith(".normalized.txt")]:
                yield Path(folder) / name
    elif path.is_file() and path.suffix.lower() in {"", ".json", ".jsonl", ".txt", ".tsv"}:
        yield path
    else:
        raise ValueError(f"Expected a plain transcript file or LibriTTS directory: {path}")


def _lines(path, fmt, field):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                if fmt == "jsonl":
                    text = json.loads(line)[field]
                    if not isinstance(text, str):
                        raise ValueError(f"{field} must be a string")
                    yield text
                elif fmt == "id-text":
                    yield line.split(maxsplit=1)[1]
                elif fmt == "aishell3":
                    pairs = line.split("\t", 1)[1].split()
                    if len(pairs) % 2:
                        raise ValueError("expected alternating characters and pinyin")
                    yield "".join(pairs[::2])
                elif fmt == "dailydialog":
                    for turn in line.split("__eou__"):
                        yield re.sub(r"\s+([,.?!])", r"\1", turn)
                elif fmt == "libritts" and path.suffix == ".tsv":
                    _, _, normalized = line.split("\t")
                    yield normalized
                elif fmt == "libritts" and not path.name.endswith(".normalized.txt"):
                    raise ValueError("expected *.normalized.txt or a three-column TSV")
                else:
                    yield line
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                raise ValueError(f"{path}:{number} invalid {fmt} transcript: {exc}") from exc


def convert(path: Path, fmt: str, category: str, sources: Path, name=None, field="text", limit=None):
    name = name or fmt
    if fmt not in FORMATS or category not in QUOTAS or not re.fullmatch(r"[\w-][\w.-]*", name):
        raise ValueError("Invalid format, category or source name")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    output = sources / category / f"{name}.txt"
    if output.exists():
        raise FileExistsError(f"Already imported: {output}. Use a new --name for a new source.")
    count = 0
    with atomic(output) as tmp:
        with tmp.open("w", encoding="utf-8") as out:
            for file in _files(path, fmt):
                lines = (_segments(file, fmt) if fmt in {"wenetspeech", "gigaspeech"}
                         else _lines(file, fmt, field))
                for text in lines:
                    text = " ".join(text.split())
                    if text:
                        print(text, file=out)
                        count += 1
                    if count == limit:
                        break
                if count == limit:
                    break
        if not count:
            raise ValueError(f"No transcripts found. Check {path} and --format {fmt}")
    print(f"Imported {count} candidates into {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="path", type=Path, required=True)
    parser.add_argument("--format", dest="fmt", choices=FORMATS, required=True)
    parser.add_argument("--category", choices=QUOTAS, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--name", help="Output filename stem and source label (default: format)")
    parser.add_argument("--field", default="text", help="Text key for JSONL")
    parser.add_argument("--limit", type=int, help="Stop after this many nonempty candidate texts")
    convert(**vars(parser.parse_args()))
