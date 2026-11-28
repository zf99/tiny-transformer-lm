"""Fresh-process parity check for an exported TorchScript model.

Run it from inside a run directory, after `python -m tinylm.export`:

    cd runs/gpt && python ../../scripts/parity_check.py        (`make export` does both steps)

It reads model_scripted.pt and parity_cases.pt from the current directory and
asserts that the scripted model reproduces the stored eager logits.

The only import is torch, on purpose: no tinylm, no model.py. If the check
passes here, the exported file is self-contained. That is also why the run
directory is taken from the working directory rather than from an argument.
"""

import torch

ATOL = 1e-5


def main() -> None:
    model = torch.jit.load("model_scripted.pt", map_location="cpu")
    model.eval()
    cases = torch.load("parity_cases.pt", map_location="cpu", weights_only=True)

    with torch.no_grad():
        for number, case in enumerate(cases):
            logits = model(case["input"])
            expected = case["logits"]
            shapes = f"{tuple(logits.shape)}, expected {tuple(expected.shape)}"
            assert logits.shape == expected.shape, f"case {number}: logits have shape {shapes}"
            diff = (logits - expected).abs().max().item()
            assert torch.allclose(logits, expected, atol=ATOL), f"case {number}: max |scripted - eager| = {diff:.3e}"
            print(
                f"case {number}: input {tuple(case['input'].shape)} -> logits {tuple(logits.shape)}, "
                f"max |scripted - eager| = {diff:.2e}"
            )

    print(f"parity OK: {len(cases)} cases, allclose(atol={ATOL:g})")


if __name__ == "__main__":
    main()
