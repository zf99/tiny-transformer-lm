# tiny-transformer-lm

A character-level GPT-style language model on Tiny Shakespeare, taken through the
whole loop of a small ML project: **train → evaluate → calibrate → export**.
Plain PyTorch only: no Lightning, Hydra, wandb or Hugging Face.

> **Status: scaffold.** `src/tinylm/model.py` is still stubs, so the pipeline does
> not run yet and the numbers below are placeholders. Delete this note once the
> model is implemented and the tables are filled in.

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
only, the initial loss, overfitting one batch, TorchScript parity, and that
attention is built from primitives. It also checks the structure the contract
names: the embedding width of the bigram model, that the number of heads has an
effect, the pre-LayerNorm residual layout of a block and that its MLP works on
the attention's result, the number of blocks, the learned position embeddings
and the final LayerNorm. Some of these tests watch `model.py`'s own classes
while they run, so `Block` has to be built from `CausalSelfAttention` and `MLP`,
and `GPT` from `Block`. `tests/test_harness.py` covers the data pipeline,
baselines, evaluation, calibration and export, using stand-ins instead of the
real model.

**What a green run does not show.** No test verifies these parts of the
contract in `model.py`'s docstrings. They have to be checked by reading the
code:

- `CausalSelfAttention`: what a head computes. The tests cover the shape, which
  positions an output can see, dropout, the ban on ready-made attention layers
  and that `n_head` has an effect. They do not check that the dot products are
  scaled, nor, if the weights are organised per head, that every head is run.
- `MLP`: that the non-linearity is GELU. The tests only require that there is
  one.
- `BigramLM` and `GPT`: that the LM head is linear.

Deliberately wrong models confirmed the first two points: with unscaled dot
products, with only one of several per-head weight sets in use, or with ReLU in
the MLP, every test still passes.

The accelerator test (the model on MPS or CUDA) is skipped on a machine that has
neither.

## Results

Placeholders: run `make all` (and `make train eval MODEL=bigram` for the bigram
row), then fill each cell from the file and field named in the last column.

Negative log-likelihood in nats per character, lower is better. A uniform guess
over 65 characters scores ln 65 = 4.174.

| Model | Val NLL | Test NLL | Val top-1 | Test top-1 | Source |
|---|---|---|---|---|---|
| Unigram counts (add-1) | TBD | TBD | n/a | n/a | `runs/baselines.json`: `unigram.val_nll`, `unigram.test_nll` |
| Bigram counts (add-1) | TBD | TBD | n/a | n/a | `runs/baselines.json`: `bigram.val_nll`, `bigram.test_nll` |
| BigramLM, trained | TBD | TBD | TBD | TBD | `runs/bigram/metrics.json`: `val.nll`, `test.nll`, `val.accuracy`, `test.accuracy` |
| GPT (TBD parameters: `n_params`) | TBD | TBD | TBD | TBD | `runs/gpt/metrics.json`: `val.nll`, `test.nll`, `val.accuracy`, `test.accuracy` |
| GPT without causal mask (leak demo, 500 steps) | TBD | n/a | n/a | n/a | `runs/leak/metrics.json`: `val.nll` |

Calibration of the GPT on the test split. The temperature is fitted on
validation only. Source: `calibration` in `runs/gpt/metrics.json`.

| | Temperature | Test NLL | Test ECE (15 bins) | Test top-1 |
|---|---|---|---|---|
| As trained | 1 | TBD (`test.nll_before`) | TBD (`test.ece_before`) | TBD (`test.accuracy`) |
| Temperature-scaled | TBD (`temperature`) | TBD (`test.nll_after`) | TBD (`test.ece_after`) | unchanged (`argmax_unchanged`) |

Reliability diagram: `runs/gpt/reliability.png`. The `runs/` folder is not
tracked by git, so copy the image somewhere tracked to show it here.

How the splits differ. Source: `data_report` in `runs/baselines.json`.

| Split | Word tokens never seen in train | Most frequent speakers |
|---|---|---|
| train | 0% | TBD (`train.top_speakers`) |
| val | TBD (`val.unseen_word_share`) | TBD (`val.top_speakers`) |
| test | TBD (`test.unseen_word_share`) | TBD (`test.top_speakers`) |

TorchScript export: parity with the eager model TBD (output of `make export`;
`export.max_abs_diff_scripted_vs_eager` in `runs/gpt/metrics.json`).

## What I learned

## Authorship

model.py (loss, bigram baseline, causal self-attention, MLP, block, GPT) is written by hand by me. The data pipeline, the training/evaluation/calibration/export scripts and the test suite were scaffolded with Claude Code and reviewed by me.

## References

- Vaswani et al., "Attention Is All You Need", NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Andrej Karpathy, "Let's build GPT: from scratch, in code, spelled out" (the nanoGPT lecture) and the [nanoGPT](https://github.com/karpathy/nanoGPT) repository: the dataset and the overall design. The text is `tinyshakespeare/input.txt` from [karpathy/char-rnn](https://github.com/karpathy/char-rnn).
- Guo et al., "On Calibration of Modern Neural Networks", ICML 2017: temperature scaling and ECE. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
