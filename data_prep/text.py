"""Build an immutable, balanced, text-only Qwen input manifest."""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from data_prep.files import atomic, records, write_json

QUOTAS = {"zh": 40, "en": 35, "mix": 20, "hard": 5}
HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U0002fa1f]")
WORD = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27bf\u200d\ufe0f\u20e3]")
BROKEN = re.compile(r"\ufffd|Ã.|Â[\x80-\xbf]|â€|锟斤拷|[\ud800-\udfff]")


def clean(text: str) -> str:
    if BROKEN.search(text):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)|```.*?```|<[^<>]*>", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^\s*(?:#{1,6}|>|[-*+])\s+|[*_`]|~~", "", text)
    text = re.sub(r"https?://[^\s，。！？；、）\]]+", " ", text)
    text = EMOJI.sub("", text)
    text = "".join(" " if unicodedata.category(c).startswith("C") else c for c in text)
    return " ".join(text.split())


def measure(text: str):
    zh, en = len(HAN.findall(text)), len(WORD.findall(text))
    lang = ("mix" if en else "zh") if zh else ("en" if en else None)
    # Coarse prefilter only. QC measures exact duration from the synthesized audio.
    seconds = zh / 4.6 + en / 2.6 + len(re.findall(r"\d", text)) / 4
    return lang, seconds


def inputs(path: Path):
    if path.is_file():
        yield from records(path)
        return
    for category in QUOTAS:
        for filename in sorted((path / category).glob("*")):
            if filename.suffix == ".txt":
                with filename.open(encoding="utf-8-sig") as stream:
                    for line in stream:
                        yield dict(text=line, category=category, source=filename.stem)
            elif filename.suffix == ".jsonl":
                for row in records(filename):
                    yield dict(row, category=category, source=row.get("source") or filename.stem)


def prepare(source: Path, root: Path, count: int, seed: int = 2026) -> Path:
    if count < 40 or count % 40:
        raise ValueError("Use a positive multiple of 40 for exact category and speaker quotas")
    rng = random.Random(seed)
    groups = {key: [] for key in QUOTAS}
    seen, totals, drops = set(), Counter(), Counter()
    for row in inputs(source):
        cat = row["category"]
        if cat not in groups:
            raise ValueError(f"Unknown category: {cat}")
        text = clean(row["text"])
        lang, seconds = measure(text)
        key = text.casefold().strip(" ,.!?。，！？")
        if not lang or (cat != "hard" and cat != lang):
            drops["language_or_encoding"] += 1
        elif not 3 <= seconds <= 12 or len(text) > 300:
            drops["length"] += 1
        elif key in seen:
            drops["duplicate"] += 1
        else:
            seen.add(key)
            # Reservoir sampling prevents earlier source files dominating the split.
            totals[cat] += 1
            item = dict(id=hashlib.sha256(text.encode()).hexdigest()[:24], text=text,
                        lang=lang, category=cat, source=row.get("source", source.stem))
            n = count * QUOTAS[cat] // 100
            if totals[cat] <= n:
                groups[cat].append(item)
            else:
                j = rng.randrange(totals[cat])
                if j < n:
                    groups[cat][j] = item

    missing = {k: count * pct // 100 - len(groups[k]) for k, pct in QUOTAS.items()}
    if any(missing.values()):
        raise ValueError(f"Insufficient usable text per category: {missing}. Drops: {dict(drops)}")
    items = []
    for rows in groups.values():
        # Match the speaker duration distributions within each category.
        rng.shuffle(rows)
        rows.sort(key=lambda r: measure(r["text"])[1])
        for i in range(0, len(rows), 2):
            first = rng.randrange(2)
            rows[i]["speaker_id"], rows[i + 1]["speaker_id"] = first, 1 - first
        items.extend(rows)
    rng.shuffle(items)
    path = root / "manifests/text.jsonl"
    with atomic(path) as tmp:
        with tmp.open("w", encoding="utf-8") as out:
            for item in items:
                print(json.dumps(item, ensure_ascii=False), file=out)
        if path.exists() and path.read_bytes() != tmp.read_bytes():
            raise ValueError(f"{path} is already frozen. Use a new run directory for changed input.")
    report = dict(count=count, seed=seed, eligible=totals, dropped=drops,
                  sources=Counter(row["source"] for row in items),
                  categories=Counter(row["category"] for row in items),
                  speakers=Counter(row["speaker_id"] for row in items),
                  estimated_hours=sum(measure(row["text"])[1] for row in items) / 3600)
    write_json(path.parent / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--count", type=int, default=140000)
    parser.add_argument("--seed", type=int, default=2026)
    prepare(**vars(parser.parse_args()))
