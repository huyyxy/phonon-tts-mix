"""Batched ASR on every synthetic utterance. Keep the original text for BPE."""
import io
import json
import re
import unicodedata
import zipfile
from collections import Counter
from itertools import groupby

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from .audio_store import arguments, chunks, digest, load_manifest, write_jsonl
from .files import records, write_json


class Recognizers:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.sense = self.whisper = None

    @torch.inference_mode()
    def __call__(self, lang, waves):
        if lang == "en":
            import whisper

            if self.whisper is None:
                self.whisper = whisper.load_model(self.cfg["whisper"], device=self.device)
            features = torch.stack([
                whisper.log_mel_spectrogram(
                    whisper.pad_or_trim(w), n_mels=self.whisper.dims.n_mels, device=self.device
                ) for w in waves
            ])
            options = whisper.DecodingOptions(
                language="en", without_timestamps=True, fp16=self.device.startswith("cuda")
            )
            return [item.text.strip() for item in whisper.decode(self.whisper, features, options)]

        if self.sense is None:
            from funasr import AutoModel

            self.sense = AutoModel(
                model=self.cfg["sensevoice"], hub="hf", device=self.device,
                disable_update=True, disable_pbar=True, trust_remote_code=False,
            )
        results = self.sense.generate(
            input=waves, fs=16000, batch_size=len(waves),
            language="zh" if lang == "zh" else "auto", use_itn=True,
        )
        return [re.sub(r"<\|[^|]*\|>", "", item["text"]).strip() for item in results]


def units(text, lang):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"['’]", "", text)
    words = re.findall(r"[^\W_]+|[%¥$£€]|(?<=\d)\.(?=\d)", text)
    return words if lang == "en" else "".join(words)


def error_rate(reference, hypothesis, lang):
    ref, hyp = units(reference, lang), units(hypothesis, lang)
    if not ref:
        return 1.0
    prev = list(range(len(hyp) + 1))
    for i, truth in enumerate(ref, 1):
        curr = [i]
        for j, prediction in enumerate(hyp, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (truth != prediction)))
        prev = curr
    return prev[-1] / len(ref)


def longest_silence(wave, dbfs):
    """Measure consecutive 20 ms RMS windows, including leading and trailing silence."""
    frame = 480
    samples = wave[:len(wave) // frame * frame].reshape(-1, frame)
    silent = np.mean(samples**2, axis=1) <= 10 ** (dbfs / 10)
    edges = np.flatnonzero(np.diff(np.r_[False, silent, False]))
    return float((edges[1::2] - edges[::2]).max(initial=0)) / 50


def recognize(asr, lang, inputs):
    try:
        return asr(lang, inputs)
    except torch.cuda.OutOfMemoryError:
        if len(inputs) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(inputs) // 2
    return recognize(asr, lang, inputs[:half]) + recognize(asr, lang, inputs[half:])


def transcribe(root, rows, cfg, asr):
    results = []
    for name, group in groupby(rows, key=lambda r: r["archive"]):
        part = list(group)
        # One sequential Drive read, including every compressed FLAC member.
        with zipfile.ZipFile(io.BytesIO((root / name).read_bytes())) as archive:
            for lang in ("zh", "mix", "en"):
                for batch in chunks([r for r in part if r["lang"] == lang], cfg["batch_size"]):
                    inputs, statistics = [], []
                    for row in batch:
                        if archive.getinfo(row["member"]).CRC != row["crc32"]:
                            raise ValueError(f"modified audio: {row['id']}. Re-run synthesis --verify-existing")
                        data = archive.read(row["member"])
                        wave, rate = sf.read(io.BytesIO(data), dtype="float32")
                        if rate != 24000 or wave.ndim != 1:
                            raise ValueError(f"unexpected audio format: {row['id']}")
                        statistics.append({
                            "id": row["id"], "duration": len(wave) / rate,
                            "longest_silence": longest_silence(wave, cfg["silence_dbfs"]),
                        })
                        audio = resample_poly(wave, 2, 3).astype(np.float32)
                        inputs.append(np.pad(audio, (0, max(0, 8000 - len(audio)))))
                    transcripts = recognize(asr, lang, inputs)
                    if len(transcripts) != len(batch):
                        raise RuntimeError(f"ASR output count mismatch, archive {name}")
                    for stats, transcript in zip(statistics, transcripts):
                        results.append(dict(stats, transcript=transcript))
    return results


def evaluate(row, stats, cfg):
    rate = error_rate(row["text"], stats["transcript"], row["lang"])
    metric = "wer" if row["lang"] == "en" else "cer"
    reasons = []
    if rate > cfg["max_error_rate"]:
        reasons.append(metric)
    if not cfg["min_seconds"] <= stats["duration"] <= cfg["max_seconds"]:
        reasons.append("duration")
    if stats["longest_silence"] > cfg["max_silence_seconds"]:
        reasons.append("silence")
    return {**row, **stats, "metric": metric, "error_rate": rate, "reasons": reasons}


def quality(root, config, device):
    cfg = config["quality"]
    if not 0 <= cfg["max_error_rate"] <= 0.05:
        raise ValueError("max_error_rate must be between 0 and 0.05")
    original = load_manifest(root, config["synthesis"])
    rows = list(records(root / "audio/index.jsonl"))
    size = config["synthesis"]["shard_size"]
    if len(rows) != len(original):
        raise ValueError("incomplete audio index. Re-run synthesis")
    for i, (row, src) in enumerate(zip(rows, original)):
        if (any(row[k] != v for k, v in src.items()) or row["archive"] != f"audio/{i // size:06d}.zip"
                or row["member"] != src["id"] + ".flac"):
            raise ValueError("audio index mismatch. Re-run synthesis")
    folder = root / "qc"
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    asr = Recognizers(cfg, device)
    accepted, rejected = [], []
    for i, group in enumerate(chunks(rows, size * 4)):
        part = folder / "parts" / f"{i:06d}.json"
        key = digest([1, cfg["sensevoice"], cfg["whisper"], cfg["silence_dbfs"], group])
        try:
            cache = json.loads(part.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            cache = {}
        if cache.get("key") != key or len(cache.get("results", [])) != len(group):
            results = transcribe(root, group, cfg, asr)
            write_json(part, {"key": key, "results": results})
        else:
            results = cache["results"]
        by_id = {r["id"]: r for r in results}
        for row in group:
            report = evaluate(row, by_id[row["id"]], cfg)
            (rejected if report["reasons"] else accepted).append(report)
        print(f"QC {len(accepted) + len(rejected)}/{len(rows)}, accepted {len(accepted)}", flush=True)
    summary = {
        "total": len(rows), "accepted": len(accepted), "rejected": len(rejected),
        "rejection_reasons": dict(Counter(reason for r in rejected for reason in r["reasons"])),
        "accepted_by_category": dict(Counter(r["category"] for r in accepted)),
        "accepted_by_speaker": dict(Counter(r["speaker_id"] for r in accepted)),
        "accepted_hours_by_speaker": {
            str(s): sum(r["duration"] for r in accepted if r["speaker_id"] == s) / 3600 for s in (0, 1)
        },
    }
    write_jsonl(folder / "rejected.jsonl", rejected)
    write_json(folder / "summary.json", summary)
    write_jsonl(folder / "accepted.jsonl", accepted)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not accepted:
        raise ValueError("No utterances passed quality checks. Inspect qc/rejected.jsonl.")
    return summary


if __name__ == "__main__":
    args, config = arguments("quality")
    quality(args.root, config, args.device)
