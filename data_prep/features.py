"""Extract continuous Mimi frames, commit complete PT shards and mirror them locally."""
import argparse
import io
import json
import tempfile
import zipfile
from pathlib import Path

import sentencepiece as spm
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence

from data_prep.files import copy_checked, records, sha256, write_json
from model.codec import DIM, HOP, RATE, SHA256, load_mimi


class AudioReader:
    """Buffer one archive in RAM to avoid random Drive reads for every FLAC."""
    def __init__(self, root: Path):
        self.root = root
        self.name = self.archive = None

    def read(self, row):
        if self.name != row["archive"]:
            if self.archive is not None:
                self.archive.close()
            name = Path(row["archive"])
            if name.is_absolute() or ".." in name.parts or name.parts[0] != "audio":
                raise ValueError(f"Invalid archive path {name}")
            self.archive = zipfile.ZipFile(io.BytesIO((self.root / name).read_bytes()))
            self.name = row["archive"]
        wav, rate = sf.read(io.BytesIO(self.archive.read(row["member"])), dtype="float32")
        if rate != RATE or wav.ndim != 1 or not (3 * RATE <= len(wav) <= 12 * RATE):
            raise ValueError(f"Expected a 3–12 s, mono 24 kHz QC sample: {row['id']}")
        return torch.from_numpy(wav)


def _encode(rows, reader, sp, codec, batch_size):
    data = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        audio = [reader.read(row) for row in batch]
        z = codec.encode(pad_sequence(audio, batch_first=True)).half().cpu()
        if not torch.isfinite(z).all():
            raise ValueError(f"Non-finite Mimi latent in batch starting at {batch[0]['id']}")
        for row, x, wav in zip(batch, z, audio):
            frames = (wav.numel() + HOP - 1) // HOP
            tokens = sp.encode(row["text"], out_type=int, add_bos=True, add_eos=True)
            data.append(dict(id=row["id"], speaker_id=row["speaker_id"],
                             tokens=torch.tensor(tokens, dtype=torch.long),
                             latents=x[:frames].contiguous().clone()))
    return data


def _stats(data):
    # Accumulate in small blocks. Do not materialize a second full shard in fp64.
    sums = torch.zeros(DIM, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    n = 0
    for start in range(0, len(data), 32):
        z = torch.cat([row["latents"] for row in data[start:start + 32]]).double()
        sums += z.sum(0)
        squares += z.square().sum(0)
        n += len(z)
    return dict(frames=n, sums=sums.tolist(), squares=squares.tolist())


def _combine(parts):
    n = sum(part["frames"] for part in parts)
    mean = torch.tensor([p["sums"] for p in parts], dtype=torch.float64).sum(0) / n
    ex2 = torch.tensor([p["squares"] for p in parts], dtype=torch.float64).sum(0) / n
    std = (ex2 - mean.square()).clamp_min(1e-10).sqrt()
    return dict(mean=mean.tolist(), std=std.tolist())


def extract(root: Path, shard_size=1200, batch_size=8, device="auto"):
    if min(shard_size, batch_size) < 1:
        raise ValueError("Positive shard and batch sizes required")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    accepted = root / "qc/accepted.jsonl"
    tokenizer = root / "tokenizer/bpe.model"
    directory = root / "features"
    key = dict(version=1, accepted_sha256=sha256(accepted), tokenizer_sha256=sha256(tokenizer),
               mimi_sha256=SHA256, latent_dim=DIM, hop=HOP, shard_size=shard_size)
    rows = list(records(accepted))
    if not rows or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Empty or duplicate IDs in QC manifest")
    if set(r["speaker_id"] for r in rows) != {0, 1}:
        raise ValueError("Both speakers must pass QC before feature extraction")
    # Group by archive, preserving the randomized corpus order within each archive.
    rows.sort(key=lambda r: r["archive"])
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    if (sp.pad_id(), sp.bos_id(), sp.eos_id()) != (0, 1, 2):
        raise ValueError("Tokenizer special IDs do not match the LM")
    plan = directory / "plan.json"
    if plan.exists() and json.loads(plan.read_text()) != key:
        raise ValueError("Changed QC, tokenizer, codec or shard size. Use a separate run.")
    if not plan.exists():
        write_json(plan, key)
    reader = AudioReader(root)
    parts, shards = [], []
    for i, start in enumerate(range(0, len(rows), shard_size)):
        sample_rows = rows[start:start + shard_size]
        path = directory / f"{i:05d}.pt"
        marker = path.with_suffix(".json")
        try:
            meta = json.loads(marker.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            meta = None
        required = {"bytes", "count", "sha256", "moments", "file"}
        if not (isinstance(meta, dict) and required <= meta.keys() and meta["file"] == path.name
                and path.exists() and path.stat().st_size == meta["bytes"]
                and meta["count"] == len(sample_rows) and sha256(path) == meta["sha256"]):
            print(f"Mimi shard {path.name}: {start+1}..{start+len(sample_rows)}/{len(rows)}", flush=True)
            data = _encode(sample_rows, reader, sp, load_mimi(device), batch_size)
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / path.name
                torch.save(data, local)
                digest = sha256(local)
                copy_checked(local, path, digest)
            meta = dict(file=path.name, sha256=digest, count=len(data),
                        bytes=path.stat().st_size, moments=_stats(data))
            write_json(marker, meta)
            del data
        parts.append(meta.pop("moments"))
        shards.append(meta)
    index = dict(**key, shards=shards, vocab_size=sp.vocab_size(), stats=_combine(parts),
                 count=len(rows), hours=sum(r["duration"] for r in rows) / 3600)
    write_json(directory / "index.json", index)
    print(f"{len(shards)} shards, {len(rows)} samples, {index['hours']:.2f} h")
    return index


def sync_shards(root: Path, local: Path) -> Path:
    """Never train from Drive. Reuse only verified local copies after reconnects."""
    src = root / "features"
    index = json.loads((src / "index.json").read_text())
    if index["tokenizer_sha256"] != sha256(root / "tokenizer/bpe.model"):
        raise ValueError("Mismatched BPE model")
    if index["mimi_sha256"] != SHA256 or index["accepted_sha256"] != sha256(root / "qc/accepted.jsonl"):
        raise ValueError("Codec or QC manifest changed since extraction")
    dest = local / "features"
    if dest.resolve() == src.resolve():
        raise ValueError("Use a separate local cache, e.g. /content/mini-cache")
    dest.mkdir(parents=True, exist_ok=True)
    for item in index["shards"]:
        name = item["file"]
        if Path(name).name != name or not name.endswith(".pt"):
            raise ValueError("Invalid shard filename")
        path = dest / name
        if not path.exists() or sha256(path) != item["sha256"]:
            print(f"Syncing {name}", flush=True)
            copy_checked(src / name, path, item["sha256"])
    write_json(dest / "index.json", index)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    extract(**vars(parser.parse_args()))
