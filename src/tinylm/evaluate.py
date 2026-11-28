"""Deterministic evaluation of a trained run on the validation and test splits.

    python -m tinylm.evaluate --name gpt

Each split is cut into consecutive, non-overlapping windows of block_size
characters, so every character except the first of the split is predicted
exactly once, from the characters before it inside its window. Reports mean
negative log-likelihood (nats per character) and top-1 accuracy, and writes them
to runs/<name>/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tinylm.train import check_device, load_run, run_dir

EVAL_SPLITS = ("val", "test")


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    ids: Tensor,
    block_size: int,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor]:
    """Score every next-character target of `ids` exactly once.

    Window j feeds ids[j*T : (j+1)*T] to the model and is scored against
    ids[j*T + 1 : (j+1)*T + 1], with T = block_size. The last window is shorter
    when len(ids) - 1 is not a multiple of T.

    Returns (logits, targets): float32 [N - 1, V] and int64 [N - 1], both on
    the CPU, where N = len(ids) and row i belongs to the target ids[i + 1].
    """
    model.eval()
    inputs, targets = ids[:-1], ids[1:]
    n_full = len(inputs) // block_size
    full = inputs[: n_full * block_size].view(n_full, block_size)

    chunks = []
    for start in range(0, n_full, batch_size):
        logits = model(full[start : start + batch_size].to(device))
        chunks.append(logits.float().cpu().flatten(0, 1))
    if n_full * block_size < len(inputs):
        logits = model(inputs[n_full * block_size :].unsqueeze(0).to(device))
        chunks.append(logits.float().cpu().flatten(0, 1))

    logits = torch.cat(chunks)
    assert logits.shape[0] == targets.shape[0], (logits.shape, targets.shape)
    return logits, targets


def nll_and_accuracy(logits: Tensor, targets: Tensor) -> dict:
    """Mean NLL in nats per character and top-1 accuracy of logits [N, V] against targets [N]."""
    nll = F.cross_entropy(logits, targets, reduction="none").double().mean().item()
    accuracy = (logits.argmax(dim=-1) == targets).double().mean().item()
    return {"nll": nll, "accuracy": accuracy, "n_tokens": targets.numel()}


def update_metrics(directory: str | Path, updates: dict) -> dict:
    """Merge `updates` into <directory>/metrics.json (replacing top-level keys) and return the result."""
    path = Path(directory) / "metrics.json"
    metrics = json.loads(path.read_text()) if path.is_file() else {}
    metrics.update(updates)
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def evaluate_run(name: str, device: str = "cpu", runs_root: str | Path | None = None) -> dict:
    model, cfg, corpus = load_run(name, device, runs_root)
    updates = {
        "run": name,
        "model": cfg.model,
        "causal": cfg.causal,
        "steps": cfg.steps,
        "n_params": sum(p.numel() for p in model.parameters()),
        "vocab_size": corpus.vocab_size,
        "ln_vocab": math.log(corpus.vocab_size),
        "block_size": cfg.block_size,
    }
    for split in EVAL_SPLITS:
        logits, targets = collect_logits(model, corpus.ids[split], cfg.block_size, device=device)
        updates[split] = nll_and_accuracy(logits, targets)
    return update_metrics(run_dir(name, runs_root), updates)


def print_metrics(metrics: dict) -> None:
    print(f"run '{metrics['run']}': {metrics['model']}, {metrics['steps']} steps, {metrics['n_params']:,} parameters")
    print(f"  {'split':5s} {'characters':>10s} {'NLL (nats/char)':>16s} {'top-1 accuracy':>15s}")
    for split in EVAL_SPLITS:
        row = metrics[split]
        print(f"  {split:5s} {row['n_tokens']:>10,} {row['nll']:>16.4f} {row['accuracy']:>15.4f}")
    print(f"  uniform guess: ln {metrics['vocab_size']} = {metrics['ln_vocab']:.4f}")
    if not metrics["causal"]:
        print(
            "  NOTE: this run was trained WITHOUT the causal mask. Every position except the last of a\n"
            "  window can read its own target from the input, so these numbers measure copying, not\n"
            f"  language modelling. Leak demo validation loss: {metrics['val']['nll']:.4f} nats/char."
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tinylm.evaluate", description="Evaluate a trained run on the validation and test splits."
    )
    parser.add_argument("--name", default="gpt", help="run name under runs/ (default: %(default)s)")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    metrics = evaluate_run(args.name, check_device(args.device))
    print_metrics(metrics)
    print(f"wrote {run_dir(args.name) / 'metrics.json'}")


if __name__ == "__main__":
    main()
