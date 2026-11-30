# tiny-transformer-lm

A character-level GPT-style language model on Tiny Shakespeare, taken through the
whole loop of a small ML project: **train → evaluate → calibrate → export**.
Plain PyTorch only: no Lightning, Hydra, wandb or Hugging Face.

## What it is

| Stage | What happens | Code |
|---|---|---|
| Data | Tiny Shakespeare: 1,115,394 characters, 65 distinct ones. Character-level vocabulary. Contiguous split by position: first 80% train (892,315), next 10% validation (111,539), last 10% test (111,540). | `src/tinylm/data.py` |
| Baselines | Count-based unigram and bigram models (add-1 smoothing), plus a report on how the three splits differ: who speaks in each, and how many of their words never occur in train. | `src/tinylm/baselines.py` |
| Model | Loss, a neural bigram model and a small GPT. | `src/tinylm/model.py` |
| Train | AdamW, fixed seed, train/val loss every 500 steps. | `src/tinylm/train.py` |
| Evaluate | Deterministic full pass over validation and test: mean negative log-likelihood (nats per character) and top-1 accuracy. | `src/tinylm/evaluate.py` |
| Calibrate | Top-1 reliability diagram and expected calibration error (15 equal-width bins); a single temperature fitted on validation. | `src/tinylm/calibrate.py` |
| Export | TorchScript, checked for parity in a fresh process that imports only `torch`. | `src/tinylm/export.py`, `scripts/parity_check.py` |

The split is not shuffled on purpose. Validation and test are the last two
tenths of the file, so they differ from the training text in who speaks and in
vocabulary. `make baselines` prints a data report that quantifies this for each
split.

There is also a **leakage demo**: the same GPT trained without its causal mask.
Each position can then read the character it is supposed to predict, the loss
collapses within a few hundred steps, and the result is useless as a language
model. It shows what the causality tests protect against.

## Architecture

```
token ids [B, T]
    token embedding + learned position embedding        -> [B, T, C]
    n_layer x Block (pre-LayerNorm, residual):
        causal multi-head self-attention, then MLP (C -> 4C -> GELU -> C)
    final LayerNorm
    linear LM head                                      -> logits [B, T, V]
```

`logits[b, t]` scores the character that follows position `t`; with the causal
mask it depends only on positions `<= t`. Attention is built from primitives
(linear layers, matmul, softmax, masking); `nn.MultiheadAttention`,
`nn.TransformerEncoder`, `nn.TransformerDecoder` (and their layer classes) and
`F.scaled_dot_product_attention` are not used.

Default configuration (`TrainConfig` in `src/tinylm/train.py`):

| | GPT | BigramLM |
|---|---|---|
| `d_model` | 128 | 32 |
| `n_layer`, `n_head` | 4, 4 | n/a |
| `block_size` (context length) | 64 | 64 (window length only) |
| `dropout` | 0.1 | n/a |
| batch size | 32 | 32 |
| optimizer | AdamW, lr 1e-3, weight decay 0.01 | same |
| steps, seed | 5000, 1337 | same |
| vocabulary | 65 characters | same |

## How to run

Setup (Python 3.10 or newer):

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

The dataset is downloaded to `data/input.txt` on first use and checked against
its known size and sha256. All outputs go to `runs/<name>/`.

| Command | What it does | Writes |
|---|---|---|
| `make test` | Runs the test suite. | |
| `make baselines` | Count-based baselines and the data report. | `runs/baselines.json` |
| `make train` | Trains the GPT for 5000 steps on the CPU. | `runs/gpt/ckpt.pt`, `config.json`, `history.json` |
| `make eval` | NLL and top-1 accuracy on validation and test. | `runs/gpt/metrics.json` |
| `make calibrate` | Reliability diagram, ECE, temperature scaling. | `runs/gpt/reliability.png`, `calibration` in `metrics.json` |
| `make leak` | Leakage demo: GPT without the causal mask, 500 steps, then evaluation. | `runs/leak/metrics.json` |
| `make export` | TorchScript export, then the fresh-process parity check. | `runs/gpt/model_scripted.pt`, `parity_cases.pt`, `export` in `metrics.json` |
| `make all` | All of the above, in this order. | |

Every target wraps one module, so each step can also be run directly, for
example `python -m tinylm.train --model gpt --device cpu --steps 5000 --name gpt`
(`--model {bigram,gpt}`, `--no-mask`, `--device {cpu,mps,cuda}`, `--steps`,
`--name`). The Makefile takes the same choices as variables:

```bash
make train eval MODEL=bigram     # the neural bigram model, in runs/bigram/
make train DEVICE=mps            # train on the Apple GPU
```

Training a run again removes that run's `metrics.json`, plot and export, so
those files always describe the current checkpoint.

TorchScript is deprecated in current PyTorch: `make export` prints a
`FutureWarning` from `torch.jit.script` and `torch.jit.load`. That is expected.

### Tests

```bash
make test                          # everything
.venv/bin/pytest -m "not slow"     # skip the test that trains on the real data
```

`tests/test_model.py` is the contract for `model.py`, with one class per
component: `TestLmLoss`, `TestBigramLM`, `TestCausalSelfAttention`, `TestMLP`,
`TestBlock`, `TestGPT` (run one with
`.venv/bin/pytest tests/test_model.py::TestGPT`). It checks shapes, locality of
the bigram model, causality with a negative control, that context and position
are actually used, batch independence, prefix consistency, dropout in train mode
only and none at rate 0, the initial loss, overfitting one batch, TorchScript
parity, and that attention is built from primitives. It also checks the
structure the contract names:

- `BigramLM`: an embedding of width `d_model`, then a linear head.
- `CausalSelfAttention`: the dot products are divided by the square root of the
  head width and go through a softmax, with and without the mask. Queries, keys,
  values and the output projection have weights of their own, and all of them
  are used. The number of heads has an effect.
- `MLP`: the hidden layer is four times as wide, with GELU between the two
  layers.
- `Block`: attention first, then the MLP on its result. Both results are added
  to the stream, each sub-layer reads the stream through a LayerNorm, and both
  are built with the block's own arguments.
- `GPT`: `n_layer` blocks built with the model's arguments, learned position
  embeddings, a final LayerNorm, and a linear head that reads nothing but the
  last block's output. Every parameter takes part in the forward pass.

Some of these tests set the weights to known values or watch `model.py`'s own
classes while they run, so `Block` has to be built from `CausalSelfAttention`
and `MLP`, and `GPT` from `Block`. `tests/test_harness.py` covers the data
pipeline, baselines, evaluation, calibration and export, using stand-ins instead
of the real model.

**What a green run does not show.** The model tests were run against 60
deliberately wrong versions of `model.py`, each with one mistake, and against 23
correct ones written in different styles. None of those files is in this
repository. The correct ones pass. Of the wrong ones, 57 fail at least one test
and three pass every test:

- Attention heads that do not attend independently of each other, for example
  when the scaled dot products are averaged over the heads.
- Dot products that are not scaled, if the attention keeps its weights in
  tensors with more than two dimensions (say, one stacked tensor for all heads).
  The two tests that would notice cannot set such weights and are skipped.
- A block whose two sub-layers share one LayerNorm instead of having one each.

Other mistakes may get through as well. A green run is strong evidence, not a
proof.

The accelerator test (the model on MPS or CUDA) is skipped on a machine that has
neither.

## Results

From `make all` and `make train eval MODEL=bigram` on a CPU, seed 1337; each
cell comes from the file and field named in the last column.

Negative log-likelihood in nats per character, lower is better. A uniform guess
over 65 characters scores ln 65 = 4.174.

| Model | Val NLL | Test NLL | Val top-1 | Test top-1 | Source |
|---|---|---|---|---|---|
| Unigram counts (add-1) | 3.307 | 3.348 | n/a | n/a | `runs/baselines.json`: `unigram.val_nll`, `unigram.test_nll` |
| Bigram counts (add-1) | 2.496 | 2.503 | n/a | n/a | `runs/baselines.json`: `bigram.val_nll`, `bigram.test_nll` |
| BigramLM, trained | 2.501 | 2.505 | 26.0% | 26.4% | `runs/bigram/metrics.json`: `val.nll`, `test.nll`, `val.accuracy`, `test.accuracy` |
| GPT (818,241 parameters: `n_params`) | **1.563** | **1.813** | 53.2% | 49.2% | `runs/gpt/metrics.json`: `val.nll`, `test.nll`, `val.accuracy`, `test.accuracy` |
| GPT without causal mask (leak demo, 500 steps) | 0.045 | n/a | n/a | n/a | `runs/leak/metrics.json`: `val.nll` |

Calibration of the GPT on the test split. The temperature is fitted on
validation only. Source: `calibration` in `runs/gpt/metrics.json`.

| | Temperature | Test NLL | Test ECE (15 bins) | Test top-1 |
|---|---|---|---|---|
| As trained | 1 | 1.813 (`test.nll_before`) | 0.0722 (`test.ece_before`) | 49.2% (`test.accuracy`) |
| Temperature-scaled | 1.132 (`temperature`) | 1.777 (`test.nll_after`) | **0.0373** (`test.ece_after`) | unchanged (`argmax_unchanged`) |

Reliability diagram (top-1, test split, before and after scaling):

![Reliability diagram](assets/reliability.png)

How the splits differ. Source: `data_report` in `runs/baselines.json`.

| Split | Word tokens never seen in train | Most frequent speakers |
|---|---|---|
| train | 0% | GLOUCESTER, ROMEO, MENENIUS, CORIOLANUS |
| val | 5.6% | DUKE VINCENTIO, ISABELLA, LUCIO, Provost |
| test | 9.9% | PETRUCHIO, KATHARINA, TRANIO, PROSPERO |

TorchScript export: max absolute difference between the scripted and the eager
model over the parity cases is 0.0
(`export.max_abs_diff_scripted_vs_eager` in `runs/gpt/metrics.json`).

## What I learned

## Authorship

model.py (loss, bigram baseline, causal self-attention, MLP, block, GPT) is written by hand by me. The data pipeline, the training/evaluation/calibration/export scripts and the test suite were scaffolded with Claude Code and reviewed by me.

## References

- Vaswani et al., "Attention Is All You Need", NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Andrej Karpathy, "Let's build GPT: from scratch, in code, spelled out" (the nanoGPT lecture) and the [nanoGPT](https://github.com/karpathy/nanoGPT) repository: the dataset and the overall design. The text is `tinyshakespeare/input.txt` from [karpathy/char-rnn](https://github.com/karpathy/char-rnn).
- Guo et al., "On Calibration of Modern Neural Networks", ICML 2017: temperature scaling and ECE. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
