"""Mimi adapter. The LM always sees continuous, *pre*-RVQ encoder frames."""
import hashlib
import os
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor

RATE, HOP, DIM = 24_000, 1_920, 512
REPO = "kyutai/moshiko-pytorch-bf16"
REVISION = "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
FILENAME = "tokenizer-e351c8d8-checkpoint125.safetensors"
SHA256 = "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50"


def weights() -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(os.environ.get("MINI_MIMI_PATH") or hf_hub_download(
        repo_id=REPO, filename=FILENAME, revision=REVISION
    ))
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Mimi checkpoint checksum mismatch: {path}")
    return path


class Mimi:
    def __init__(self, device: str):
        from moshi.models import loaders

        self.device = torch.device(device)
        self.net = loaders.get_mimi(weights(), device=self.device, num_codebooks=32)
        self.net.eval().requires_grad_(False)
        if (self.net.sample_rate, self.net.frame_size, self.net.channels) != (RATE, HOP, 1):
            raise RuntimeError("Unexpected Mimi sample rate, frame size or channels")

    @torch.inference_mode()
    def encode(self, wav: Tensor) -> Tensor:
        """Batch of zero-padded mono samples [B,N] -> [B,ceil(N/1920),512]."""
        from moshi.utils.compile import no_compile

        if wav.ndim != 2 or not wav.size(1):
            raise ValueError("Expected a nonempty mono batch [B,N]")
        with no_compile():
            z = self.net.encode_to_latent(wav[:, None].to(self.device, torch.float32), quantize=False)
        if z.shape != (len(wav), DIM, (wav.size(1) + HOP - 1) // HOP):
            raise RuntimeError(f"Unexpected Mimi encoder output {z.shape}")
        return z.transpose(1, 2).contiguous()

    @torch.inference_mode()
    def decode(self, frames: Iterable[Tensor]) -> Iterator[Tensor]:
        """A fresh causal decoder state per utterance. One CPU float PCM chunk per frame."""
        from moshi.utils.compile import no_compile, no_cuda_graph

        with no_compile(), no_cuda_graph(), self.net.streaming(batch_size=1):
            for z in frames:
                if z.shape != (1, 1, DIM):
                    raise ValueError(f"Expected [1,1,{DIM}] pre-RVQ frame, got {z.shape}")
                codes = self.net.quantizer.encode(z.to(self.device, torch.float32).transpose(1, 2))
                pcm = self.net.decode(codes).reshape(-1).float().cpu()
                if pcm.numel() != HOP or not torch.isfinite(pcm).all():
                    raise RuntimeError("Invalid Mimi audio packet")
                yield pcm


@lru_cache(maxsize=1)
def load_mimi(device: str) -> Mimi:
    return Mimi(device)
