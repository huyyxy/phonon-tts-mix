"""Train a character-preserving bilingual SentencePiece BPE on the frozen manifest."""
import argparse
import io
from collections import Counter
from pathlib import Path

import sentencepiece as spm

from data_prep.files import atomic, records, sha256, write_json


def train(root: Path, vocab_size: int = 7000, pilot: bool = False) -> Path:
    if not 6000 <= vocab_size <= 8000:
        raise ValueError("Choose a production vocabulary in [6000,8000]")
    source = root / "manifests/text.jsonl"
    path = root / "tokenizer/bpe.model"
    meta = path.with_suffix(".json")
    signature = dict(manifest_sha256=sha256(source), requested=vocab_size, pilot=pilot, version=1)
    if meta.exists():
        import json
        prev = json.loads(meta.read_text(encoding="utf-8"))
        if prev["signature"] != signature or prev["sha256"] != sha256(path):
            raise ValueError("Tokenizer parameters or input changed. Start a new run.")
        print(f"Reusing {path} ({prev['size']} pieces)")
        return path
    texts = [r["text"] for r in records(source)]
    if not texts:
        raise ValueError("No text")
    # Keep space for byte fallback and BPE merges on very diverse Han inventories.
    freq = Counter("".join(texts).replace(" ", "▁"))
    total = sum(freq.values()) + len(texts)
    retained = sum(v for _, v in freq.most_common(vocab_size - 900)) + len(texts)
    coverage = max(0.98, min(1.0, retained / total))
    blob = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(texts), model_writer=blob, model_type="bpe",
        vocab_size=vocab_size, hard_vocab_limit=not pilot, character_coverage=coverage,
        normalization_rule_name="identity", byte_fallback=True, split_digits=True,
        pad_id=0, bos_id=1, eos_id=2, unk_id=3, shuffle_input_sentence=False,
        num_threads=1, minloglevel=1,
    )
    proc = spm.SentencePieceProcessor(model_proto=blob.getvalue())
    if not pilot and proc.vocab_size() != vocab_size:
        raise RuntimeError("Unexpected vocabulary size")
    with atomic(path) as tmp:
        tmp.write_bytes(blob.getvalue())
    with atomic(path.with_suffix(".vocab")) as tmp:
        with tmp.open("w", encoding="utf-8") as f:
            for i in range(proc.vocab_size()):
                print(proc.id_to_piece(i), proc.get_score(i), sep="\t", file=f)
    write_json(meta, dict(signature=signature, sha256=sha256(path), size=proc.vocab_size(),
                          character_coverage=coverage))
    print(f"Saved {path} ({proc.vocab_size()} pieces)")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=7000)
    parser.add_argument("--pilot", action="store_true", help="Allow fewer pieces on small test data")
    train(**vars(parser.parse_args()))
