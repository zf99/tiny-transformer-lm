"""Train a model on Tiny Shakespeare.

    python -m tinylm.train --model gpt        # 5000 steps on CPU -> runs/gpt/
    python -m tinylm.train --model bigram     # -> runs/bigram/
    python -m tinylm.train --model gpt --no-mask --steps 500 --name leak    # leakage demo

Every run writes three files to runs/<name>/:

    ckpt.pt        weights, config and vocabulary
    config.json    the config, plus vocabulary size and parameter count
    history.json   train/val loss estimates over the course of training
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

from tinylm.data import Corpus, get_batch, load_corpus, repo_root
from tinylm.model import GPT, BigramLM, lm_loss

# Files derived from a checkpoint by evaluate.py, calibrate.py and export.py.
# Training removes them so that they can never describe an older checkpoint.
DERIVED_FILES = ("metrics.json", "reliability.png", "model_scripted.pt", "parity_cases.pt")


@dataclass
class TrainConfig:
    model: str = "gpt"  # "gpt" or "bigram"
    name: str = ""  # run name; outputs go to runs/<name>/ (default: the model name)
    block_size: int = 64
    batch_size: int = 32
    d_model: int | None = None  # default: 128 for gpt, 32 for bigram
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1
    causal: bool = True  # False removes the causal mask (leakage demo, gpt only)
    lr: float = 1e-3
    weight_decay: float = 0.01
    steps: int = 5000
    seed: int = 1337
    eval_interval: int = 500
    eval_batches: int = 20
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.model not in ("gpt", "bigram"):
            raise ValueError(f"unknown model {self.model!r}")
        if not self.causal and self.model != "gpt":
            raise ValueError("the causal mask can only be removed from the gpt model")
        if self.d_model is None:
            self.d_model = 128 if self.model == "gpt" else 32
        if not self.name:
            self.name = self.model


def run_dir(name: str, runs_root: str | Path | None = None) -> Path:
    """runs/<name>/ under the repository root (or under `runs_root` if given)."""
    root = Path(runs_root) if runs_root is not None else repo_root() / "runs"
    return root / name


def build_model(cfg: TrainConfig, vocab_size: int) -> nn.Module:
    if cfg.model == "bigram":
        return BigramLM(vocab_size=vocab_size, d_model=cfg.d_model)
    return GPT(
        vocab_size=vocab_size,
        d_model=cfg.d_model,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        block_size=cfg.block_size,
        dropout=cfg.dropout,
        causal=cfg.causal,
    )


@torch.no_grad()
def estimate_loss(model: nn.Module, data: Tensor, cfg: TrainConfig, generator: torch.Generator) -> float:
    """Mean loss over cfg.eval_batches random batches, with the model in eval mode."""
    was_training = model.training
    model.eval()
    total = 0.0
    for _ in range(cfg.eval_batches):
        x, y = get_batch(data, cfg.block_size, cfg.batch_size, generator, cfg.device)
        total += lm_loss(model(x), y).item()
    model.train(was_training)
    return total / cfg.eval_batches


def train(cfg: TrainConfig, runs_root: str | Path | None = None, corpus: Corpus | None = None) -> dict:
    """Train according to `cfg`, save the run and return its loss history."""
    corpus = corpus if corpus is not None else load_corpus()
    out = run_dir(cfg.name, runs_root)
    vocab_size = corpus.vocab_size

    torch.manual_seed(cfg.seed)
    model = build_model(cfg, vocab_size).to(cfg.device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # Separate streams: evaluating more or less often never changes the training batches.
    batch_rng = torch.Generator().manual_seed(cfg.seed)
    eval_rng = torch.Generator().manual_seed(cfg.seed + 1)

    print(f"run '{cfg.name}' -> {out}")
    print(f"model {cfg.model} | {n_params:,} parameters | device {cfg.device}")
    if not cfg.causal:
        print("causal mask OFF: leakage demo, positions can see the token they have to predict")

    history: list[dict] = []
    start = time.perf_counter()

    def record(step: int) -> dict:
        entry = {
            "step": step,
            "train_loss": estimate_loss(model, corpus.ids["train"], cfg, eval_rng),
            "val_loss": estimate_loss(model, corpus.ids["val"], cfg, eval_rng),
            "elapsed_s": round(time.perf_counter() - start, 2),
        }
        history.append(entry)
        return entry

    first = record(0)
    print(
        f"initial loss: train {first['train_loss']:.4f}, val {first['val_loss']:.4f}"
        f"   (uniform guess: ln V = ln {vocab_size} = {math.log(vocab_size):.4f})"
    )

    width = len(str(cfg.steps))
    model.train()
    for step in range(1, cfg.steps + 1):
        x, y = get_batch(corpus.ids["train"], cfg.block_size, cfg.batch_size, batch_rng, cfg.device)
        loss = lm_loss(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss is {loss.item()} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % cfg.eval_interval == 0 or step == cfg.steps:
            entry = record(step)
            print(
                f"step {step:>{width}}/{cfg.steps} | train loss {entry['train_loss']:.4f} | "
                f"val loss {entry['val_loss']:.4f} | {entry['elapsed_s']:.1f}s"
            )

    out.mkdir(parents=True, exist_ok=True)
    for stale in DERIVED_FILES:
        (out / stale).unlink(missing_ok=True)
    torch.save(
        {
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "config": asdict(cfg),
            "vocab": corpus.vocab.chars,
        },
        out / "ckpt.pt",
    )
    summary = {**asdict(cfg), "vocab_size": vocab_size, "n_params": n_params, "torch_version": torch.__version__}
    (out / "config.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"saved ckpt.pt, config.json and history.json to {out}")
    return {"run_dir": str(out), "n_params": n_params, "history": history}


def load_run(
    name: str, device: str = "cpu", runs_root: str | Path | None = None
) -> tuple[nn.Module, TrainConfig, Corpus]:
    """Rebuild the trained model of runs/<name>/ in eval mode. Returns (model, config, corpus)."""
    path = run_dir(name, runs_root) / "ckpt.pt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: train the run first (python -m tinylm.train --name {name})")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = TrainConfig(**ckpt["config"])
    corpus = load_corpus()
    if ckpt["vocab"] != corpus.vocab.chars:
        raise RuntimeError(f"{path} was trained with a different vocabulary than data/input.txt gives")
    model = build_model(cfg, corpus.vocab_size)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), cfg, corpus


def check_device(device: str) -> str:
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: CUDA is not available on this machine")
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps: MPS is not available on this machine")
    return device


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(
        prog="python -m tinylm.train", description="Train a character-level language model on Tiny Shakespeare."
    )
    parser.add_argument("--model", choices=["bigram", "gpt"], default="gpt")
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="gpt only: remove the causal mask. Leakage demo; the result is not a language model.",
    )
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=TrainConfig.steps, help="optimizer steps (default: %(default)s)")
    parser.add_argument(
        "--name",
        default=None,
        help="run name; outputs go to runs/<name>/ (default: the model name, or 'leak' with --no-mask)",
    )
    args = parser.parse_args(argv)
    if args.no_mask and args.model != "gpt":
        parser.error("--no-mask only applies to --model gpt")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    return TrainConfig(
        model=args.model,
        name=args.name or ("leak" if args.no_mask else args.model),
        causal=not args.no_mask,
        steps=args.steps,
        device=check_device(args.device),
    )


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
