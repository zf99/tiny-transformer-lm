"""Count-based baselines and a short report on the three splits.

    python -m tinylm.baselines

Two numbers every trained model should be compared against:

* unigram: p(c) from character counts in train
* bigram:  p(c | previous character) from pair counts in train

Both use add-1 (Laplace) smoothing and are scored like the neural models: mean
negative log-likelihood in nats per character over every character of a split
except its first one (which has no context).

The data report shows how the contiguous splits differ: who speaks in each of
them, and how many of their words never occur in train. Validation and test are
the last two tenths of the file, so their text differs from most of train. That
shift is the first thing to look at when held-out loss is higher than expected,
or when test loss comes out above validation loss.

Results are printed and written to runs/baselines.json.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

import torch
from torch import Tensor

from tinylm.data import SPLITS, Corpus, load_corpus, repo_root

SPEAKER_LINE = re.compile(r"^[A-Z][A-Za-z ]+:$", re.MULTILINE)
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")


def unigram_log_probs(train: Tensor, vocab_size: int, alpha: float = 1.0) -> Tensor:
    """log p(c) with add-alpha smoothing. Returns a float64 tensor [V]."""
    counts = torch.bincount(train, minlength=vocab_size).double()
    return torch.log((counts + alpha) / (counts.sum() + alpha * vocab_size))


def bigram_log_probs(train: Tensor, vocab_size: int, alpha: float = 1.0) -> Tensor:
    """log p(next | previous) with add-alpha smoothing. Returns a float64 tensor [V, V]."""
    pairs = train[:-1] * vocab_size + train[1:]
    counts = torch.bincount(pairs, minlength=vocab_size * vocab_size).double().view(vocab_size, vocab_size)
    return torch.log((counts + alpha) / (counts.sum(dim=1, keepdim=True) + alpha * vocab_size))


def unigram_nll(log_probs: Tensor, ids: Tensor) -> float:
    """Mean NLL (nats/char) of ids[1:] under a unigram model."""
    return -log_probs[ids[1:]].mean().item()


def bigram_nll(log_probs: Tensor, ids: Tensor) -> float:
    """Mean NLL (nats/char) of ids[1:], each predicted from the character before it."""
    return -log_probs[ids[:-1], ids[1:]].mean().item()


def top_speakers(text: str, k: int = 8) -> list[tuple[str, int]]:
    """The k most frequent speaker names: lines that look like `NAME:` on their own."""
    names = (match.group(0)[:-1] for match in SPEAKER_LINE.finditer(text))
    return Counter(names).most_common(k)


def words(text: str) -> list[str]:
    """Lower-cased word tokens (letters, with inner apostrophes as in "o'er")."""
    return [word.lower() for word in WORD.findall(text)]


def unseen_word_share(train_text: str, text: str) -> float:
    """Share of word tokens in `text` whose word never occurs in `train_text`."""
    seen = set(words(train_text))
    tokens = words(text)
    return sum(token not in seen for token in tokens) / len(tokens)


def compute(corpus: Corpus) -> dict:
    v = corpus.vocab_size
    unigram = unigram_log_probs(corpus.ids["train"], v)
    bigram = bigram_log_probs(corpus.ids["train"], v)
    report = {
        "vocab_size": v,
        "ln_vocab": math.log(v),
        "smoothing": "add-1",
        "unigram": {f"{split}_nll": unigram_nll(unigram, corpus.ids[split]) for split in SPLITS},
        "bigram": {f"{split}_nll": bigram_nll(bigram, corpus.ids[split]) for split in SPLITS},
        "data_report": {},
    }
    for split in SPLITS:
        text = corpus.text[split]
        report["data_report"][split] = {
            "n_chars": len(text),
            "n_word_tokens": len(words(text)),
            "unseen_word_share": unseen_word_share(corpus.text["train"], text),
            "top_speakers": [[name, count] for name, count in top_speakers(text)],
        }
    return report


def print_report(report: dict) -> None:
    v = report["vocab_size"]
    print("Baselines: NLL in nats/char, counts from train, add-1 smoothing")
    print(f"  uniform guess: ln {v} = {report['ln_vocab']:.4f}")
    print(f"  {'':8s} {'train':>8s} {'val':>8s} {'test':>8s}")
    for model in ("unigram", "bigram"):
        row = report[model]
        print(f"  {model:8s} {row['train_nll']:8.4f} {row['val_nll']:8.4f} {row['test_nll']:8.4f}")

    print("\nData report (contiguous split by position)")
    for split in SPLITS:
        info = report["data_report"][split]
        speakers = ", ".join(f"{name} {count}" for name, count in info["top_speakers"])
        print(
            f"  {split:5s} {info['n_chars']:>9,} chars  {info['n_word_tokens']:>8,} word tokens  "
            f"{info['unseen_word_share']:6.2%} of them never seen in train"
        )
        print(f"        top speakers: {speakers}")


def main() -> None:
    report = compute(load_corpus())
    print_report(report)
    out = repo_root() / "runs" / "baselines.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
