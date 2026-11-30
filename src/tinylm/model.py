"""Model code for tinylm. Hand-written by the repository author.

The docstrings state the contract; tests/test_model.py enforces it and defines
"done".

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
import torch.nn.functional as F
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
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


class BigramLM(nn.Module):
    """Bigram language model: a token embedding followed by a linear LM head.

    Each position sees only its own token: logits[b, t] is a function of
    idx[b, t] alone. It does not depend on any other position, nor on t.

    Args:
        vocab_size: V, the number of distinct tokens.
        d_model: width of the token embedding.
    """

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: Tensor) -> Tensor:
        """Map token ids [B, T] to next-token logits [B, T, V], for any T >= 1."""
        return self.lm_head(self.token_embedding(idx))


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
        super().__init__()
        if n_head <= 0 or d_model % n_head != 0:
            raise ValueError("d_model must be divisible by a positive n_head")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.causal = causal
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.projection = nn.Linear(d_model, d_model)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.register_buffer(
            "causal_mask", torch.ones(block_size, block_size, dtype=torch.bool).tril()
        )

    def forward(self, x: Tensor) -> Tensor:
        """Map x [B, T, C] to a tensor of the same shape, for any 1 <= T <= block_size.

        With causal=True, output[:, t] is unaffected by any change to x[:, s]
        for s > t, and it does depend on x[:, s] for every s <= t.
        """
        batch, length, width = x.shape
        # Keep the sequence axis inside each head so batches never mix.
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if self.causal:
            scores = scores.masked_fill(~self.causal_mask[:length, :length], float("-inf"))
        weights = self.attention_dropout(F.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).contiguous().view(batch, length, width)
        return self.output_dropout(self.projection(out))


class MLP(nn.Module):
    """Position-wise feed-forward network: d_model -> 4 * d_model -> GELU -> d_model.

    Args:
        d_model: C, the input and output width.
        dropout: dropout probability.
    """

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Map x [B, T, C] to a tensor of the same shape.

        Every position is transformed independently of all other positions.
        """
        return self.net(x)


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
        super().__init__()
        self.ln_attention = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_head, block_size, dropout, causal)
        self.ln_mlp = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Map x [B, T, C] to a tensor of the same shape, for any 1 <= T <= block_size.

        With causal=True, output[:, t] is unaffected by any change to x[:, s]
        for s > t, and it does depend on x[:, s] for every s <= t.
        """
        x = x + self.attention(self.ln_attention(x))
        return x + self.mlp(self.ln_mlp(x))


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
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[
            Block(d_model, n_head, block_size, dropout, causal) for _ in range(n_layer)
        ])
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        # Small initial logits keep the initial distribution close to uniform.
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: Tensor) -> Tensor:
        """Map token ids [B, T] to next-token logits [B, T, V], for any 1 <= T <= block_size."""
        positions = torch.arange(idx.size(1), device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = self.blocks(self.embedding_dropout(x))
        return self.lm_head(self.ln_final(x))
