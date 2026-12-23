"""Deterministic, resumable batches from local feature shards."""
import random
from bisect import bisect_right
from itertools import accumulate, count
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence


class ShardBatches:
    """Only one training shard, a partial batch and the validation set stay in RAM."""

    def __init__(self, directory: Path, index: dict, cfg):
        self.directory = directory
        self.shards = index["shards"]
        self.seed = cfg.seed
        sizes = [s["count"] for s in self.shards]
        if not sizes or min(sizes) < 1:
            raise ValueError("No usable training shards")
        ends = list(accumulate(sizes))
        total = ends[-1]
        nval = min(total - 1, cfg.val_max_examples, max(1, round(total * cfg.val_fraction)))
        if not cfg.val_fraction:
            nval = 0
        self.holdout = [set() for _ in sizes]
        for pos in random.Random(self.seed).sample(range(total), nval):
            i = bisect_right(ends, pos)
            self.holdout[i].add(pos - (ends[i - 1] if i else 0))
        self.val_cache = {}
        self.ntrain, self.nval = total - nval, nval
        self.batch_size = min(cfg.batch_size, self.ntrain)
        self.batches_per_epoch = self.ntrain // self.batch_size

        stats = index["stats"]
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32)
        self.std = torch.tensor(stats["std"], dtype=torch.float32)
        if (self.mean.shape != (index["latent_dim"],) or self.std.shape != self.mean.shape
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all()
                or (self.std <= 0).any()):
            raise ValueError("Invalid latent mean/std in index.json")

    def _load(self, i):
        shard = self.shards[i]
        path = self.directory / shard["file"]
        rows = torch.load(path, map_location="cpu", weights_only=True)
        if len(rows) != shard["count"]:
            raise ValueError(f"Wrong sample count in {path}")
        if self.holdout[i] and i not in self.val_cache:
            # Clone to avoid retaining the whole shard when tensors share storage.
            self.val_cache[i] = [
                {**rows[j], "tokens": rows[j]["tokens"].clone(),
                 "latents": rows[j]["latents"].clone()}
                for j in sorted(self.holdout[i])
            ]
        return rows

    def collate(self, rows):
        ids = [r["tokens"].long() for r in rows]
        x = [(r["latents"].float() - self.mean) / self.std for r in rows]
        return (
            pad_sequence(ids, batch_first=True, padding_value=0),
            torch.tensor([len(t) for t in ids]),
            torch.tensor([r["speaker_id"] for r in rows], dtype=torch.long),
            pad_sequence(x, batch_first=True, padding_value=0.0),
            torch.tensor([len(t) for t in x]),
        )

    def validation(self):
        pending = []
        for i, holdout in enumerate(self.holdout):
            if not holdout:
                continue
            if i not in self.val_cache:
                self._load(i)
            pending.extend(self.val_cache[i])
            while len(pending) >= self.batch_size:
                yield self.collate(pending[:self.batch_size])
                del pending[:self.batch_size]
        if pending:
            yield self.collate(pending)

    def training(self, start_batch=0):
        """Resume at a microbatch boundary without rereading skipped shards."""
        first_epoch, offset = divmod(start_batch, self.batches_per_epoch)
        for epoch in count(first_epoch):
            order = list(range(len(self.shards)))
            random.Random(self.seed + epoch).shuffle(order)
            skip = offset * self.batch_size if epoch == first_epoch else 0
            pending = []
            for i in order:
                n = self.shards[i]["count"] - len(self.holdout[i])
                if skip >= n:
                    skip -= n
                    continue
                rows = self._load(i)
                take = [j for j in range(len(rows)) if j not in self.holdout[i]]
                # Independent RNG per shard makes resume independent of skipped reads.
                random.Random(f"{self.seed}/{epoch}/{i}").shuffle(take)
                for j in take[skip:]:
                    pending.append(rows[j])
                    if len(pending) == self.batch_size:
                        yield self.collate(pending)
                        pending.clear()
                del rows
                skip = 0
            # Drop the random tail (< batch_size) to keep accumulated updates uniform.
