"""Export a trained run to TorchScript, with parity cases for a fresh-process check.

    python -m tinylm.export --name gpt
    cd runs/gpt && python ../../scripts/parity_check.py      # or simply: make export

Writes two files to runs/<name>/:

    model_scripted.pt   the model compiled with torch.jit.script, in eval mode, on the CPU
    parity_cases.pt     random inputs of shape (1, 64), (3, 17) and (5, 1) with the
                        logits the eager (ordinary Python) model gives for them

scripts/parity_check.py then loads both in a process that imports nothing but
torch and checks that the scripted model reproduces the eager logits.

TorchScript is deprecated in current PyTorch, and torch.jit.script and
torch.jit.load say so with a FutureWarning. That is expected here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from tinylm.data import repo_root
from tinylm.evaluate import update_metrics
from tinylm.train import load_run, run_dir

SCRIPTED_FILE = "model_scripted.pt"
CASES_FILE = "parity_cases.pt"
PARITY_SHAPES = ((1, 64), (3, 17), (5, 1))  # (batch, length)


def export_model(model: nn.Module, vocab_size: int, max_length: int, directory: str | Path, seed: int = 0) -> dict:
    """Script `model`, save it to `directory` together with parity cases, and return a summary.

    Sequence lengths above `max_length` (the model's block_size) are clipped.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").eval()
    scripted = torch.jit.script(model)
    scripted.save(str(directory / SCRIPTED_FILE))

    generator = torch.Generator().manual_seed(seed)
    cases, worst = [], 0.0
    with torch.no_grad():
        for batch, length in PARITY_SHAPES:
            idx = torch.randint(vocab_size, (batch, min(length, max_length)), generator=generator)
            eager = model(idx)
            worst = max(worst, (scripted(idx) - eager).abs().max().item())
            cases.append({"input": idx, "logits": eager})
    torch.save(cases, directory / CASES_FILE)

    return {
        "scripted_model": SCRIPTED_FILE,
        "parity_cases": CASES_FILE,
        "case_shapes": [list(case["input"].shape) for case in cases],
        "max_abs_diff_scripted_vs_eager": worst,
    }


def export_run(name: str, runs_root: str | Path | None = None) -> dict:
    model, cfg, corpus = load_run(name, "cpu", runs_root)
    out = run_dir(name, runs_root)
    summary = export_model(model, corpus.vocab_size, cfg.block_size, out)
    update_metrics(out, {"export": summary})
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tinylm.export", description="Export a trained run to TorchScript.")
    parser.add_argument("--name", default="gpt", help="run name under runs/ (default: %(default)s)")
    args = parser.parse_args(argv)
    summary = export_run(args.name)
    out = run_dir(args.name)
    print(f"scripted model: {out / SCRIPTED_FILE}")
    print(f"parity cases:   {out / CASES_FILE}   input shapes {summary['case_shapes']}")
    print(f"max |scripted - eager| in this process: {summary['max_abs_diff_scripted_vs_eager']:.2e}")
    check = repo_root() / "scripts" / "parity_check.py"
    print(f"fresh-process check (`make export` runs it): cd {out} && python {check}")


if __name__ == "__main__":
    main()
