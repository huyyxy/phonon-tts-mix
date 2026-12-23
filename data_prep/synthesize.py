"""Generate the two fixed Qwen3 voices and persist resumable FLAC archives."""
import io
import zipfile

import numpy as np
import soundfile as sf
import torch

from .audio_store import arguments, chunks, digest, load_manifest, write_jsonl
from .files import atomic, write_json


class Qwen:
    def __init__(self, cfg, device):
        from qwen_tts import Qwen3TTSModel

        dtype = torch.float32
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        self.cfg = cfg
        self.model = Qwen3TTSModel.from_pretrained(
            cfg["model"], device_map=device, dtype=dtype, attn_implementation="sdpa"
        )
        supported = self.model.get_supported_speakers()
        if supported and not set(map(str.lower, cfg["speakers"])) <= set(map(str.lower, supported)):
            raise ValueError(f"unknown voice, choose from {supported}")

    @torch.inference_mode()
    def __call__(self, rows, *, retry=False):
        cfg = self.cfg
        languages = {"zh": "Chinese", "en": "English", "mix": "Auto"}
        torch.manual_seed(cfg["seed"] + int(digest([r["id"] for r in rows])[:8], 16) + int(retry))
        return self.model.generate_custom_voice(
            text=[r["text"] for r in rows],
            language=[languages[r["lang"]] for r in rows],
            speaker=[cfg["speakers"][r["speaker_id"]] for r in rows],
            instruct=[cfg["instruct"]] * len(rows),
            **cfg["generation"],
        )


def encode_flac(wave):
    data = np.asarray(wave, dtype=np.float32).squeeze()
    if data.ndim != 1 or not len(data) or not np.isfinite(data).all():
        raise ValueError("invalid audio from Qwen3")
    peak = float(np.max(np.abs(data)))
    if peak > 1:
        data = data * (0.999 / peak)
    buf = io.BytesIO()
    sf.write(buf, data, 24000, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def synth_batch(engine, rows, retry=False):
    """Split failed batches outside the except block to release CUDA temporaries."""
    try:
        waves, rate = engine(rows, retry=retry)
        if rate != 24000 or len(waves) != len(rows):
            raise ValueError(f"expected {len(rows)} mono waveforms at 24 kHz, got {len(waves)} at {rate}")
        return {r["id"] + ".flac": encode_flac(w) for r, w in zip(rows, waves)}
    except (RuntimeError, ValueError) as err:
        if len(rows) == 1 and retry:
            raise RuntimeError(f"failed synthesis for {rows[0]['id']}") from err
        print(f"Retrying {len(rows)} item(s) starting at {rows[0]['id']}: {err}", flush=True)
    torch.cuda.empty_cache()
    if len(rows) == 1:
        return synth_batch(engine, rows, retry=True)
    half = len(rows) // 2
    return synth_batch(engine, rows[:half]) | synth_batch(engine, rows[half:])


def save_archive(path, content):
    # Build on local RAM. Drive only sees a sequential write and one rename.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in content.items():
            archive.writestr(name, data)
    with atomic(path) as temp:
        temp.write_bytes(buf.getbuffer())


def read_archive(path, rows, *, data=False, verify=False):
    """Return file names and CRCs or, for small pending commits, actual bytes."""
    if not path.exists():
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            expected = [r["id"] + ".flac" for r in rows]
            if archive.namelist() != expected or (verify and archive.testzip() is not None):
                raise zipfile.BadZipFile("member or checksum mismatch")
            return {name: archive.read(name) if data else archive.getinfo(name).CRC for name in expected}
    except zipfile.BadZipFile as err:
        print(f"Regenerating corrupt archive {path} ({err})", flush=True)
        return None


def synthesize(root, cfg, device, verify=False):
    if len(cfg["speakers"]) != 2 or len(set(map(str.lower, cfg["speakers"]))) != 2:
        raise ValueError("expected distinct voices [male, female]")
    if min(cfg["commit_size"], cfg["shard_size"], cfg["batch_size"]) <= 0:
        raise ValueError("invalid batch or archive size")
    folder = root / "audio"
    pending = folder / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(root, cfg, create=True)
    engine = None
    index = []
    for i, part in enumerate(chunks(rows, cfg["shard_size"])):
        path = folder / f"{i:06d}.zip"
        checksums = read_archive(path, part, verify=verify)
        if checksums is None:
            content = {}
            for j, group in enumerate(chunks(part, cfg["commit_size"])):
                commit = pending / f"{i:06d}-{j:04d}.zip"
                files = read_archive(commit, group, data=True)
                if files is None:
                    if engine is None:
                        engine = Qwen(cfg, device)
                    files = {}
                    for batch in chunks(group, cfg["batch_size"]):
                        try:
                            files.update(synth_batch(engine, batch))
                        except Exception as err:
                            write_json(folder / "failure.json", {
                                "ids": [row["id"] for row in batch], "error": repr(err)
                            })
                            raise
                    save_archive(commit, files)
                content.update(files)
                print(f"Qwen3 committed {len(index) + len(content)}/{len(rows)}", flush=True)
            save_archive(path, content)
            checksums = read_archive(path, part)
            if checksums is None:
                raise OSError(f"failed archive commit: {path}")
        for row in part:
            member = row["id"] + ".flac"
            index.append(dict(row, archive=f"audio/{path.name}", member=member, crc32=checksums[member]))
        # Reclaim only committed fragments, including those left after a disconnect.
        for fragment in pending.glob(f"{i:06d}-*.zip"):
            fragment.unlink()
    write_jsonl(folder / "index.jsonl", index)
    (folder / "failure.json").unlink(missing_ok=True)
    print(f"Qwen3 complete: {len(rows)} samples")


if __name__ == "__main__":
    args, config = arguments("synthesis")
    synthesize(args.root, config["synthesis"], args.device, args.verify_existing)
