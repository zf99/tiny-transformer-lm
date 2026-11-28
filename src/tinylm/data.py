"""Tiny Shakespeare: download, character vocabulary, contiguous splits, random batches.

    python -m tinylm.data        # download if needed and print a summary
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_BYTES = 1_115_394
DATA_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
SPLITS = ("train", "val", "test")


def repo_root() -> Path:
    """Directory that holds data/ and runs/.

    With the editable install used here (`pip install -e .`) this file lives in
    <repo>/src/tinylm/, so the repository root is two levels up. Anywhere else,
    fall back to the current working directory.
    """
    root = Path(__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").is_file() else Path.cwd()


def _verified(raw: bytes, source: str | Path) -> bytes:
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) != DATA_BYTES or digest != DATA_SHA256:
        raise RuntimeError(
            f"{source} is not the expected Tiny Shakespeare file.\n"
            f"  got      {len(raw):,} bytes, sha256 {digest}\n"
            f"  expected {DATA_BYTES:,} bytes, sha256 {DATA_SHA256}\n"
            "If data/input.txt exists, delete it and run again to download a fresh copy."
        )
    return raw


def load_text(path: str | Path | None = None) -> str:
    """Return the corpus as one string, downloading it to data/input.txt if missing.

    The bytes are checked against the known size and sha256 on every load.
    """
    path = Path(path) if path is not None else repo_root() / "data" / "input.txt"
    if path.is_file():
        return _verified(path.read_bytes(), path).decode("utf-8")

    print(f"downloading {DATA_URL}\n         to {path}")
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        raw = _verified(response.read(), DATA_URL)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(raw)
    partial.replace(path)
    return raw.decode("utf-8")


class CharVocab:
    """Character-level vocabulary: a token id is an index into the sorted unique characters."""

    def __init__(self, chars: str) -> None:
        self.chars = chars
        self._stoi = {ch: i for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> CharVocab:
        return cls("".join(sorted(set(text))))

    def __len__(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> Tensor:
        """Text -> int64 tensor [len(text)]."""
        return torch.tensor([self._stoi[ch] for ch in text], dtype=torch.long)

    def decode(self, ids) -> str:
        """Token ids (1-D tensor or iterable of ints) -> text."""
        return "".join(self.chars[int(i)] for i in ids)


def split_text(text: str) -> dict[str, str]:
    """Contiguous split by position: first 80% train, next 10% val, last 10% test."""
    n = len(text)
    end_train, end_val = n * 8 // 10, n * 9 // 10
    return {"train": text[:end_train], "val": text[end_train:end_val], "test": text[end_val:]}


@dataclass(frozen=True)
class Corpus:
    """The dataset: one vocabulary (built from the full text) and the three splits."""

    vocab: CharVocab
    text: dict[str, str]  # split name -> raw text
    ids: dict[str, Tensor]  # split name -> int64 tensor of token ids

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)


def load_corpus(path: str | Path | None = None) -> Corpus:
    text = load_text(path)
    vocab = CharVocab.from_text(text)
    parts = split_text(text)
    return Corpus(vocab=vocab, text=parts, ids={name: vocab.encode(part) for name, part in parts.items()})


def get_batch(
    data: Tensor,
    block_size: int,
    batch_size: int,
    generator: torch.Generator | None = None,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor]:
    """Sample `batch_size` random windows of `block_size` consecutive tokens.

    Returns x and y, both of shape (B, T), where y is x shifted by one
    position: x[b] = data[i : i + T] and y[b] = data[i + 1 : i + T + 1], so
    y[b, t] is the token that follows x[b, t].
    """
    if len(data) <= block_size:
        raise ValueError(f"need more than block_size={block_size} tokens, got {len(data)}")
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    offsets = starts[:, None] + torch.arange(block_size)
    return data[offsets].to(device), data[offsets + 1].to(device)


def main() -> None:
    corpus = load_corpus()
    print(f"vocabulary: {corpus.vocab_size} characters {corpus.vocab.chars!r}")
    for name in SPLITS:
        print(f"{name:5s} {len(corpus.ids[name]):>9,} characters")


if __name__ == "__main__":
    main()
