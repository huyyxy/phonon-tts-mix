"""Single writer, atomic commit on Drive and verified fallback after interruption."""
import hashlib
import io
import pickle
import warnings
from pathlib import Path

import torch

from data_prep.files import atomic


def _candidates(directory):
    return sorted((p for p in directory.glob("step_*.pt") if p.stem[5:].isdigit()),
                  key=lambda p: int(p.stem[5:]), reverse=True)


def save_checkpoint(root: Path, state: dict, keep_last: int) -> Path:
    if keep_last < 1:
        raise ValueError("keep_last must be positive")
    directory = root / "checkpoints"
    directory.mkdir(exist_ok=True, parents=True)
    dest = directory / f"step_{state['step']:08d}.pt"
    # Buffer before upload: one sequential write, no full reread from Drive.
    with io.BytesIO() as buf, atomic(dest) as tmp:
        torch.save(state, buf)
        digest = hashlib.sha256(buf.getbuffer()).hexdigest()
        tmp.write_bytes(buf.getbuffer())
        # Publish .pt last. A first save interrupted before commit is invisible.
        with atomic(dest.with_suffix(".sha256")) as sha:
            sha.write_text(digest, encoding="ascii")
    # A newer file may be corrupt after fallback. Do not prune the new save for it.
    older = [p for p in _candidates(directory) if int(p.stem[5:]) < state["step"]]
    for path in older[keep_last - 1:]:
        path.unlink(missing_ok=True)
        path.with_suffix(".sha256").unlink(missing_ok=True)
    return dest


def load_checkpoint(root: Path, path: Path | None = None) -> dict | None:
    """Load the latest valid state on CPU. An explicit path disables fallback."""
    candidates = [path] if path is not None else _candidates(root / "checkpoints")
    for candidate in candidates:
        try:
            sidecar = candidate.with_suffix(".sha256")
            expected = sidecar.read_text().strip() if path is None or sidecar.exists() else None
            data = candidate.read_bytes()
            if expected is not None and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("SHA256 mismatch")
            return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            if path is not None:
                raise
            warnings.warn(f"Skipping unreadable checkpoint {candidate}: {exc}", stacklevel=2)
    if candidates:
        raise RuntimeError("No readable checkpoint. Check Drive or select a new run directory.")
    return None
