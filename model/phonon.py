"""Causal text-to-continuous-frame LM and conditional flow matching."""

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 7000
    latent_dim: int = 512
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    ff_dim: int = 1024
    flow_width: int = 512
    flow_blocks: int = 2
    dropout: float = 0.1
    eos_weight: float = 0.1
    eos_pos_weight: float = 10.0

    def __post_init__(self):
        if min(self.vocab_size, self.latent_dim, self.d_model, self.n_heads,
               self.n_layers, self.ff_dim, self.flow_width, self.flow_blocks) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.d_model % (2 * self.n_heads):
            raise ValueError("RoPE requires an even number of channels per head")
        if not 0 <= self.dropout < 1 or min(self.eos_weight, self.eos_pos_weight) <= 0:
            raise ValueError("Invalid dropout or EOS weights")


class _KVCache:
    """One per layer and utterance. Allocate using the actual autocast dtype."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.length = 0

    def append(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        start, stop = self.length, self.length + k.size(2)
        if stop > self.capacity or (start and stop != start + 1):
            raise ValueError("Expected a single new frame after the text prefix")
        if not start:
            shape = (k.size(0), k.size(1), self.capacity, k.size(-1))
            self.keys, self.values = k.new_empty(shape), v.new_empty(shape)
        self.keys[:, :, start:stop] = k
        self.values[:, :, start:stop] = v
        self.length = stop
        return self.keys[:, :, :stop], self.values[:, :, :stop]


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class _DecoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.pre_attn = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.pre_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, cfg.ff_dim), nn.GELU(approximate="tanh"),
                                nn.Linear(cfg.ff_dim, d))
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: _KVCache | None) -> Tensor:
        b, length, d = x.shape
        qkv = self.qkv(self.pre_attn(x)).view(b, length, 3, self.n_heads, -1)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if cache is not None:
            k, v = cache.append(k, v)
        # A single incremental query may see the entire cached prefix. SDPA's
        # upper-left triangular mask would otherwise restrict it to key zero.
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=length > 1)
        x = x + self.dropout(self.out(attn.transpose(1, 2).reshape(b, length, d)))
        return x + self.dropout(self.ff(self.pre_ff(x)))


class FlowLM(nn.Module):
    """Hidden state i conditions frame i on text, speaker and frames [0, i)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.text = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        nn.init.normal_(self.text.weight[1:], std=0.5)
        self.speaker = nn.Embedding(2, d)
        nn.init.normal_(self.speaker.weight, std=0.25)
        self.audio_bos = nn.Parameter(torch.randn(1, 1, d) * 0.5)
        self.audio_in = nn.Linear(cfg.latent_dim, d)
        self.layers = nn.ModuleList(_DecoderBlock(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(d)
        self.stop = nn.Linear(d, 1)
        nn.init.constant_(self.stop.bias, -2.2)
        dim = d // cfg.n_heads
        freq = 10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        self.register_buffer("inv_freq", freq, persistent=False)

    def positions(self, length: int) -> tuple[Tensor, Tensor]:
        indices = torch.arange(length, device=self.inv_freq.device)
        angle = indices[:, None] * self.inv_freq.float()
        return angle.cos(), angle.sin()

    def decode(self, x: Tensor, cos: Tensor, sin: Tensor,
               cache: list[_KVCache] | None = None) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache[i] if cache is not None else None)
        return self.norm(x)

    def forward(self, tokens: Tensor, token_lengths: Tensor, speakers: Tensor,
                latents: Tensor) -> tuple[Tensor, Tensor]:
        # Pack [text, audio BOS, frames] against the left edge of each row.
        # Only trailing positions are padding, so the causal mask suffices.
        speaker = self.speaker(speakers)[:, None]
        audio = torch.cat((self.audio_bos + speaker, self.audio_in(latents) + speaker), dim=1)
        indices = token_lengths.long()[:, None] + torch.arange(audio.size(1), device=tokens.device)
        indices = indices.unsqueeze(-1).expand_as(audio)
        x = F.pad(self.text(tokens), (0, 0, 0, audio.size(1)))
        x = x.scatter(1, indices, audio.to(x.dtype))
        hidden = self.decode(x, *self.positions(x.size(1))).gather(1, indices)
        return hidden, self.stop(hidden).squeeze(-1)


class FlowMatchingHead(nn.Module):
    """Estimate dx/dt on the straight path from Gaussian noise to a Mimi frame."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        w = cfg.flow_width
        inner = max(1, w * 3 // 4)
        self.latent_dim = cfg.latent_dim
        self.in_proj = nn.Linear(cfg.latent_dim, w)
        self.context = nn.Linear(cfg.d_model, 2 * w)
        self.register_buffer("freq", torch.logspace(0, 2, 64), persistent=False)
        self.time = nn.Linear(128, 2 * w)
        self.norm = nn.LayerNorm(w, elementwise_affine=False)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(w, inner), nn.SiLU(), nn.Linear(inner, w))
            for _ in range(cfg.flow_blocks)
        )
        self.out_proj = nn.Linear(w, cfg.latent_dim)

    def forward(self, x: Tensor, t: Tensor, context: Tensor) -> Tensor:
        """x [..., latent_dim], t [..., 1], context [..., d_model]."""
        phase = t.float() * self.freq.float()
        time = torch.cat((phase.sin(), phase.cos()), dim=-1)
        # Share adaptive LayerNorm parameters across the residual blocks.
        cond = self.context(context) + self.time(time.to(x.dtype))
        scale, shift = cond.chunk(2, dim=-1)
        h = self.in_proj(x)
        for block in self.blocks:
            h = h + block(self.norm(h) * (1 + scale) + shift)
        return self.out_proj(h)

    def loss(self, target: Tensor, context: Tensor) -> Tensor:
        """Per-frame mean squared error. The caller masks padded frames."""
        target = target.float()
        noise = torch.randn_like(target)
        t = torch.rand_like(target[..., :1])
        point = torch.lerp(noise, target, t)
        velocity = self(point.to(context.dtype), t, context)
        return (velocity.float() - (target - noise)).square().mean(-1)

    @torch.no_grad()
    def sample(self, context: Tensor, *, steps: int = 8, temperature: float = 1.0,
               generator: torch.Generator | None = None) -> Tensor:
        if steps < 1 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Expected positive steps and finite nonnegative temperature")
        x = torch.randn(*context.shape[:-1], self.latent_dim, device=context.device,
                        dtype=torch.float32, generator=generator) * temperature
        # Keep Euler accumulation in fp32 even under mixed precision.
        times = torch.arange(steps, device=context.device, dtype=torch.float32) / steps
        for t in times.view(steps, 1):
            velocity = self(x.to(context.dtype), t, context)
            x.add_(velocity.float(), alpha=1 / steps)
        return x


class MiniPhonon(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.lm = FlowLM(config)
        self.flow = FlowMatchingHead(config)
        self.register_buffer("pos_weight", torch.tensor(float(config.eos_pos_weight)), persistent=False)

    def forward(self, tokens: Tensor, token_lengths: Tensor, speakers: Tensor,
                latents: Tensor, frame_lengths: Tensor) -> dict[str, Tensor]:
        """Teacher forcing with a final, stop-only prediction after the last frame."""
        hidden, logits = self.lm(tokens, token_lengths, speakers, latents)
        idx = torch.arange(logits.size(1), device=logits.device)
        stop = idx == frame_lengths[:, None]
        valid = idx < frame_lengths[:, None]
        frame_loss = self.flow.loss(latents, hidden[:, :-1])
        mask = valid[:, :-1]
        flow_loss = (frame_loss * mask).sum() / mask.sum().clamp_min(1)
        bce = F.binary_cross_entropy_with_logits(
            logits.float(), stop.float(), pos_weight=self.pos_weight, reduction="none")
        eos_mask = valid | stop
        eos_loss = (bce * eos_mask).sum() / eos_mask.sum()
        return {"loss": flow_loss + self.config.eos_weight * eos_loss,
                "flow_loss": flow_loss, "eos_loss": eos_loss}

    @torch.inference_mode()
    def stream(self, tokens: Tensor, speaker_id: int, *, max_frames: int, min_frames: int = 1,
               steps: int = 8, temperature: float = 1.0, eos_threshold: float = 0.5,
               generator: torch.Generator | None = None) -> Iterator[Tensor]:
        """Yield one normalized [1, 1, latent_dim] frame at a time for a text prefix."""
        if self.training:
            raise RuntimeError("Set model.eval() before streaming")
        if tokens.ndim != 2 or tokens.size(0) != 1 or tokens.size(1) < 1:
            raise ValueError("Pass one unpadded token sequence of shape [1, T]")
        if speaker_id not in (0, 1) or not 1 <= min_frames <= max_frames:
            raise ValueError("Use speaker_id 0 or 1 and 1 <= min_frames <= max_frames")
        if not 0 < eos_threshold < 1:
            raise ValueError("eos_threshold must lie strictly between 0 and 1")
        threshold = math.log(eos_threshold / (1 - eos_threshold))
        speaker = self.lm.speaker.weight[speaker_id].view(1, 1, -1)
        x = torch.cat((self.lm.text(tokens), self.lm.audio_bos + speaker), dim=1)
        capacity = tokens.size(1) + max_frames
        cos, sin = self.lm.positions(capacity)
        cache = [_KVCache(capacity) for _ in self.lm.layers]
        offset = 0
        for i in range(max_frames):
            end = offset + x.size(1)
            h = self.lm.decode(x, cos[offset:end], sin[offset:end], cache)[:, -1:]
            offset = end
            if i >= min_frames and self.lm.stop(h).item() >= threshold:
                break
            frame = self.flow.sample(h, steps=steps, temperature=temperature, generator=generator)
            if i + 1 < max_frames:
                # A decoder may denormalize the yielded frame in place.
                x = self.lm.audio_in(frame.to(speaker.dtype)) + speaker
            yield frame
