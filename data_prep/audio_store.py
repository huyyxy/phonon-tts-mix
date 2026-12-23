"""Shared Drive file protocol for audio production and quality control."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

from .files import atomic, records, write_json


def arguments(stage):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/audio.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, help="override only this stage")
    if stage == "synthesis":
        parser.add_argument("--verify-existing", action="store_true", help="read and CRC-check entire archives")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.batch_size is not None:
        config[stage]["batch_size"] = args.batch_size
    if config[stage]["batch_size"] <= 0:
        parser.error("batch size must be positive")
    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return args, config


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def digest(obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def write_jsonl(path, rows):
    with atomic(path) as temp, temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def load_manifest(root, cfg, create=False):
    rows = list(records(root / "manifests/text.jsonl"))
    if not rows:
        raise ValueError("empty text manifest")
    seen = set()
    for row in rows:
        key = row["id"]
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in seen
                or type(row["speaker_id"]) is not int or row["speaker_id"] not in (0, 1)
                or row["lang"] not in ("zh", "en", "mix") or not row["text"].strip()):
            raise ValueError(f"duplicate or invalid record: {row}")
        seen.add(key)
    # Do not mix old voices, partitions or transcripts when reconnecting.
    recipe = {k: v for k, v in cfg.items() if k != "batch_size"}
    run = {"version": 1, "manifest_sha256": digest(rows), "synthesis": recipe}
    marker = root / "audio/run.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != run:
            raise ValueError("manifest or synthesis config changed. Use a fresh --root.")
    elif create and not any(marker.parent.rglob("*.zip")):
        write_json(marker, run)
    else:
        raise ValueError("missing audio/run.json. Run synthesis with a fresh --root first.")
    return rows
