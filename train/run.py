"""Single-GPU Mini-Phonon training. Run with python -m train.run."""
import argparse
import contextlib
import hashlib
import json
import math
import random
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from model import MiniPhonon, ModelConfig

from .checkpoint import load_checkpoint, save_checkpoint
from .data import ShardBatches


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    grad_accum: int
    total_steps: int
    warmup_steps: int
    max_lr: float
    min_lr: float
    weight_decay: float
    grad_clip: float
    precision: str
    seed: int
    log_every: int
    save_every: int
    keep_last: int
    val_fraction: float
    val_max_examples: int
    model: dict

    def __post_init__(self):
        if min(self.batch_size, self.grad_accum, self.total_steps, self.log_every,
               self.save_every, self.keep_last, self.val_max_examples) < 1:
            raise ValueError("Batch size, accumulation, intervals and limits must be positive")
        if not (0 <= self.warmup_steps < self.total_steps and 0 <= self.min_lr <= self.max_lr
                and self.max_lr > 0 and self.grad_clip > 0 and self.weight_decay >= 0
                and 0 <= self.val_fraction < 1):
            raise ValueError("Invalid training schedule, optimizer or split settings")

    def lr(self, step):
        peak = max(self.warmup_steps, 1)
        if step <= peak:
            return self.max_lr * step / peak
        progress = (step - peak) / (self.total_steps - peak)
        return self.min_lr + (self.max_lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2


def _amp(device, precision):
    # is_bf16_supported() can include software emulation on pre-Ampere cards.
    native_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
                   and torch.cuda.is_bf16_supported())
    if precision == "auto":
        precision = ("bf16" if native_bf16 else "fp16") if device.type == "cuda" else "fp32"
    if precision == "fp32":
        return None, None
    if device.type != "cuda" or precision not in {"bf16", "fp16"}:
        raise ValueError("Use fp32 on CPU or choose auto, bf16, fp16 or fp32 on CUDA")
    if precision == "bf16":
        if not native_bf16:
            raise ValueError("This GPU does not support bf16. Use auto or fp16.")
        return torch.bfloat16, None
    scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()
    return torch.float16, scaler


def _rng(device):
    return {
        "cpu": torch.get_rng_state(), "python": random.getstate(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore(state, device):
    torch.set_rng_state(state["cpu"])
    random.setstate(state["python"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


@contextlib.contextmanager
def _evaluating(model, seed):
    device = next(model.parameters()).device
    rng = _rng(device)
    was_training = model.training
    try:
        # Fixed CFM noise for comparable validation losses, isolated from training.
        random.seed(seed)
        torch.manual_seed(seed)
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        model.train(was_training)
        _restore(rng, device)


def _forward(model, batch, device, dtype):
    batch = [t.to(device, non_blocking=True) for t in batch]
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        return model(*batch)


def _validate(model, batches, device, dtype, seed):
    totals = {}
    with _evaluating(model, seed):
        for batch in batches.validation():
            for k, value in _forward(model, batch, device, dtype).items():
                totals[k] = totals.get(k, 0.0) + value * len(batch[0])
    return {k: v.item() / batches.nval for k, v in totals.items()}


def _previews(model, root, stats, step, seed):
    target = root / "previews" / f"step_{step:08d}"
    marker = target / "_SUCCESS"
    try:
        if marker.is_file():
            return
        target.mkdir(parents=True, exist_ok=True)
        with _evaluating(model, seed):
            from infer.stream import save_previews
            save_previews(model, root, stats, target)
        if len(list(target.glob("*.wav"))) < 6:
            raise RuntimeError("Expected six preview WAVs")
        marker.touch()
        print(f"previews={target}", flush=True)
    except Exception:
        print(f"WARNING: preview generation failed at step {step}, checkpoint retained.", flush=True)
        traceback.print_exc()
    finally:
        if next(model.parameters()).is_cuda:
            torch.cuda.empty_cache()


def _check_resume(state, cfg, model_cfg, fingerprint):
    if state["data_sha256"] != fingerprint:
        raise ValueError("Feature index changed. Use a separate root for the new dataset.")
    if state["model_config"] != asdict(model_cfg):
        raise ValueError("Checkpoint architecture differs from config")
    mutable = {"precision", "log_every", "save_every", "keep_last", "model"}
    changed = [k for k, v in asdict(cfg).items() if k not in mutable and v != state["train_config"][k]]
    if changed:
        raise ValueError(f"Incompatible training config on resume: {changed}. "
                         "Use --max-steps for a short run without changing the schedule.")


def train(root: Path, directory: Path, cfg: TrainConfig, *, device="auto",
          max_steps=None, previews=True):
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    stop = min(cfg.total_steps, max_steps or cfg.total_steps)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    dtype, scaler = _amp(device, cfg.precision)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    index = json.loads((directory / "index.json").read_text())
    fingerprint = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
    batches = ShardBatches(directory, index, cfg)
    model_cfg = ModelConfig(vocab_size=index["vocab_size"], latent_dim=index["latent_dim"], **cfg.model)
    model = MiniPhonon(model_cfg).to(device).train()
    groups = [
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(groups, lr=cfg.max_lr, betas=(0.9, 0.95))
    step = micro_step = 0
    state = load_checkpoint(root)
    if state is not None:
        _check_resume(state, cfg, model_cfg, fingerprint)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        if scaler is not None and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        step, micro_step = state["step"], state["micro_step"]
        _restore(state["rng"], device)
        del state
        print(f"resumed step={step} micro_step={micro_step}", flush=True)
        if previews:
            _previews(model, root, index["stats"], step, cfg.seed)

    print(f"device={device} precision={dtype or torch.float32} train={batches.ntrain} "
          f"val={batches.nval} effective_batch={batches.batch_size * cfg.grad_accum} "
          f"stop={stop} schedule={cfg.total_steps}", flush=True)
    stream = batches.training(micro_step)
    failures = 0
    while step < stop:
        start = time.monotonic()
        lr = cfg.lr(step + 1)
        for group in optim.param_groups:
            group["lr"] = lr
        optim.zero_grad(set_to_none=True)
        metrics = {}
        for _ in range(cfg.grad_accum):
            losses = _forward(model, next(stream), device, dtype)
            micro_step += 1
            loss = losses["loss"] / cfg.grad_accum
            (scaler.scale(loss) if scaler else loss).backward()
            for k, value in losses.items():
                metrics[k] = metrics.get(k, 0.0) + value.detach() / cfg.grad_accum

        if scaler:
            scaler.unscale_(optim)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip,
                                             error_if_nonfinite=scaler is None)
        if scaler:
            old_scale = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() < old_scale:
                failures += 1
                print(f"fp16 overflow: skipped update, scale={scaler.get_scale()}", flush=True)
                if failures >= 20:
                    raise FloatingPointError("20 consecutive fp16 overflows")
                continue
        else:
            optim.step()
        step += 1
        failures = 0
        if step == 1 or step % cfg.log_every == 0 or step == stop:
            values = " ".join(f"{k}={v.item():.5f}" for k, v in metrics.items())
            print(f"step={step} lr={lr:.3g} {values} grad_norm={norm.item():.4f} "
                  f"sec/update={time.monotonic() - start:.3f}", flush=True)

        if step % cfg.save_every == 0 or step == stop:
            optim.zero_grad(set_to_none=True)
            val = _validate(model, batches, device, dtype, cfg.seed)
            path = save_checkpoint(root, {
                "step": step, "micro_step": micro_step, "rng": _rng(device),
                "model": model.state_dict(), "model_config": asdict(model_cfg),
                "optimizer": optim.state_dict(), "train_config": asdict(cfg),
                "scaler": scaler.state_dict() if scaler else None,
                "stats": index["stats"], "data_sha256": fingerprint,
                "tokenizer_sha256": index["tokenizer_sha256"], "validation": val,
            }, cfg.keep_last)
            print(f"saved={path} validation={val}", flush=True)
            if previews:
                _previews(model, root, index["stats"], step, cfg.seed)
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Persistent Drive run directory")
    parser.add_argument("--local", type=Path, required=True, help="Local shard cache under /content")
    parser.add_argument("--config", type=Path, default=Path("configs/train.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, help="Absolute early-stop step, retaining the LR schedule")
    parser.add_argument("--no-previews", action="store_true", help="Skip Mimi decoding for smoke tests")
    args = parser.parse_args()
    cfg = TrainConfig(**json.loads(args.config.read_text()))
    from data_prep.features import sync_shards
    directory = sync_shards(args.root, args.local)
    train(args.root, directory, cfg, device=args.device, max_steps=args.max_steps,
          previews=not args.no_previews)


if __name__ == "__main__":
    main()
