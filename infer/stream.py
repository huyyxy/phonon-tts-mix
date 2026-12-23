"""Text in, 24 kHz mono PCM packets out. One cached LM and decoder session per sentence."""
import argparse
import time
from collections.abc import Iterator
from pathlib import Path

import sentencepiece as spm
import soundfile as sf
import torch

from data_prep.files import atomic, sha256
from data_prep.text import clean
from model import MiniPhonon, ModelConfig
from model.codec import DIM, HOP, RATE, load_mimi
from train.checkpoint import load_checkpoint

SENTENCES = {
    "zh": "傍晚的风吹过湖面，远处的灯光一盏一盏亮了起来。",
    "en": "The first train leaves at sunrise, so let's get to the station early.",
    "mix": "请先打开 Bluetooth，然后在设备列表里找到你的耳机。",
}


def load_model(root: Path, checkpoint: Path | None = None, device="auto"):
    state = load_checkpoint(root, checkpoint)
    if state is None:
        raise FileNotFoundError(f"No training checkpoint at {root}/checkpoints")
    if sha256(root / "tokenizer/bpe.model") != state["tokenizer_sha256"]:
        raise ValueError("Checkpoint was trained with a different tokenizer")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MiniPhonon(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    print(f"Loaded step {state['step']} on {device}")
    return model.eval().to(device), state["stats"]


class Synthesizer:
    """Sequential API. Consume or close one iterator before opening the next."""
    def __init__(self, model, root: Path, stats: dict):
        self.device = next(model.parameters()).device
        self.model = model
        self.sp = spm.SentencePieceProcessor(model_file=str(root / "tokenizer/bpe.model"))
        if self.sp.vocab_size() != model.config.vocab_size or model.config.latent_dim != DIM:
            raise ValueError("Incompatible tokenizer or Mimi latent dimension")
        self.mean = torch.tensor(stats["mean"], device=self.device, dtype=torch.float32)
        self.std = torch.tensor(stats["std"], device=self.device, dtype=torch.float32)
        self.codec = load_mimi(str(self.device))

    @torch.inference_mode()
    def stream(self, text: str, speaker_id: int, *, steps=8, temperature=1.0,
               min_frames=8, max_frames=150, seed=42) -> Iterator[torch.Tensor]:
        """Yield [1920] float32 CPU tensors. Supply a complete sentence, up to 12 s."""
        text = clean(text)
        if not text:
            raise ValueError("No speakable text after cleaning")
        ids = self.sp.encode(text, out_type=int, add_bos=True, add_eos=True)
        if len(ids) > 384:
            raise ValueError("Please split the text into shorter sentences")
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        frames = self.model.stream(tokens, speaker_id, steps=steps, temperature=temperature,
                                   min_frames=min_frames, max_frames=max_frames, generator=rng)
        yield from self.codec.decode((z * self.std + self.mean for z in frames))


def write_wav(path: Path, packets: Iterator[torch.Tensor]):
    """Write incrementally. Return wall time to first audio and total audio seconds."""
    start = time.perf_counter()
    first, n = None, 0
    with atomic(path) as tmp:
        with sf.SoundFile(tmp, "w", RATE, channels=1, format="WAV", subtype="PCM_16") as f:
            for packet in packets:
                if first is None:
                    first = time.perf_counter() - start
                f.write(packet.clamp(-1, 1).numpy())
                n += packet.numel()
            if not n:
                raise RuntimeError("Empty audio stream")
    return first, n / RATE


def save_previews(model, root: Path, stats: dict, output_dir: Path):
    synth = Synthesizer(model, root, stats)
    for speaker in (0, 1):
        for lang, text in SENTENCES.items():
            write_wav(output_dir / f"{speaker}_{lang}.wav", synth.stream(text, speaker))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--speaker-id", type=int, choices=(0, 1), default=0)
    p.add_argument("--text", default=SENTENCES["mix"])
    p.add_argument("--steps", type=int, choices=(6, 7, 8), default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    model, stats = load_model(args.root, args.checkpoint, args.device)
    synth = Synthesizer(model, args.root, stats)
    start = time.perf_counter()
    packets = synth.stream(args.text, args.speaker_id, steps=args.steps,
                           temperature=args.temperature, seed=args.seed)
    first, seconds = write_wav(args.output, packets)
    print(f"{args.output}: {seconds:.2f}s, {HOP} samples/packet, first PCM {first*1e3:.0f}ms "
          f"(excluding load), RTF including file I/O {(time.perf_counter()-start)/seconds:.3f}")


if __name__ == "__main__":
    main()
