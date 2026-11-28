"""Model code for tinylm. Hand-written by the repository author.

This file is intentionally a set of stubs: every function and method raises
NotImplementedError until it is implemented. The docstrings state the contract;
tests/test_model.py enforces it and defines "done".

Notation
    B  batch size
    T  sequence length, 1 <= T <= block_size
    C  d_model, the width of the residual stream
    V  vocab_size
    idx     int64 tensor [B, T] of token ids in [0, V)
    logits  float tensor [B, T, V]; logits[b, t] are the unnormalised scores
            for the token that follows position t of sequence b

Ground rules (checked by the tests)
    * Plain PyTorch. Attention is built from primitives (linear layers, matmul,
      softmax, masking). PyTorch's ready-made attention and transformer layers
      and its functional attention helper must not appear anywhere in this
      file, not even in a comment; tests/test_model.py lists the exact names.
    * The output for one sequence never depends on the other sequences in the
      batch.
    * Every module that takes a `dropout` argument applies dropout in train
      mode, and only there. In eval mode every module is deterministic.
    * After `.to(device)` a model works on that device (cpu, mps or cuda).
    * GPT compiles with torch.jit.script.
    * The scripts in this package construct the models with the keyword
      arguments shown in the signatures below and use nothing but __init__ and
      forward, so the argument names are part of the contract.
"""

import torch
import torch.nn as nn
from torch import Tensor


def lm_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Language-model loss: mean cross-entropy in nats.

    Args:
        logits: float tensor [B, T, V] of unnormalised scores.
        targets: int64 tensor [B, T]; targets[b, t] is the correct next token
            for position t of sequence b.

    Returns:
        A scalar (0-dim) tensor: the cross-entropy between softmax(logits[b, t])
        and targets[b, t], in nats, averaged over all B*T positions. It is
        differentiable with respect to `logits`. When every position scores all
        V tokens equally, the result is ln(V).
    """
    raise NotImplementedError


class BigramLM(nn.Module):
    """Bigram language model: a token embedding followed by a linear LM head.

    Each position sees only its own token: logits[b, t] is a function of
    idx[b, t] alone. It does not depend on any other position, nor on t.

    Args:
        vocab_size: V, the number of distinct tokens.
        d_model: width of the token embedding.
    """

    def __init__(self, vocab_size: int, d_model: int) -> None:
        raise NotImplementedError

    def forward(self, idx: Tensor) -> Tensor:
        """Map token ids [B, T] to next-token logits [B, T, V], for any T >= 1."""
        raise NotImplementedError


class CausalSelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention, built from primitives.

    Args:
        d_model: C, the input and output width. Divisible by n_head.
        n_head: number of attention heads.
        block_size: the longest sequence the layer has to handle.
        dropout: dropout probability.
        causal: if True (the default), position t attends only to positions
            <= t. If False, no mask is applied and every position attends to
            all T positions. The unmasked variant exists only for the leakage
            demo (`python -m tinylm.train --no-mask`); it is not a language
            model.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        block_size: int,
        dropout: float,
        causal: bool = True,
    ) -> None:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """Map x [B, T, C] to a tensor of the same shape, for any 1 <= T <= block_size.

        With causal=True, output[:, t] is unaffected by any change to x[:, s]
        for s > t, and it does depend on x[:, s] for every s <= t.
        """
        raise NotImplementedError


class MLP(nn.Module):
    """Position-wise feed-forward network: d_model -> 4 * d_model -> GELU -> d_model.

    Args:
        d_model: C, the input and output width.
        dropout: dropout probability.
    """

    def __init__(self, d_model: int, dropout: float) -> None:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """Map x [B, T, C] to a tensor of the same shape.

        Every position is transformed independently of all other positions.
        """
        raise NotImplementedError


class Block(nn.Module):
    """Pre-LayerNorm residual block: self-attention first, then the MLP.

    Args:
        d_model: C, the width of the residual stream.
        n_head: number of attention heads.
        block_size: the longest sequence the block has to handle.
        dropout: dropout probability.
        causal: as for CausalSelfAttention.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        block_size: int,
        dropout: float,
        causal: bool = True,
    ) -> None:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """Map x [B, T, C] to a tensor of the same shape, for any 1 <= T <= block_size.

        With causal=True, output[:, t] is unaffected by any change to x[:, s]
        for s > t, and it does depend on x[:, s] for every s <= t.
        """
        raise NotImplementedError


class GPT(nn.Module):
    """GPT-style decoder-only transformer language model.

    Token embeddings plus learned position embeddings, n_layer Blocks, a final
    LayerNorm and a linear LM head.

    Args:
        vocab_size: V, the number of distinct tokens.
        d_model: C, the width of the residual stream.
        n_head: attention heads per block.
        n_layer: number of Blocks.
        block_size: the longest sequence the model accepts.
        dropout: dropout probability.
        causal: passed on to every Block. False removes the causal mask
            (leakage demo only).

    Required behaviour (in eval mode unless stated otherwise):
        * Causality: with causal=True, logits[:, t] depend only on
          idx[:, : t + 1].
        * Context: logits[:, t] depend on every token in idx[:, : t + 1], not
          just on the last one.
        * Position: a sequence that repeats a single token does not get the
          same logits at every position.
        * Prefix consistency: the logits for the first k positions are the same
          whether the model is given idx[:, :k] or a longer sequence that
          starts with it.
        * A freshly initialised model is close to uniform: its loss on random
          tokens lies in [ln V - 0.1, ln V + 0.45].
        * It can memorise one small batch (see the overfit test).
        * torch.jit.script(model) compiles and reproduces the eager logits.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_head: int,
        n_layer: int,
        block_size: int,
        dropout: float,
        causal: bool = True,
    ) -> None:
        raise NotImplementedError

    def forward(self, idx: Tensor) -> Tensor:
        """Map token ids [B, T] to next-token logits [B, T, V], for any 1 <= T <= block_size."""
        raise NotImplementedError
