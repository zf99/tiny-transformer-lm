"""Contract tests for src/tinylm/model.py: they define "done" for the hand-written model code.

While model.py is still stubs, every test in this file fails with
NotImplementedError. There is one class per stub, in the suggested order of
implementation:

    pytest tests/test_model.py::TestLmLoss
    pytest tests/test_model.py::TestBigramLM
    pytest tests/test_model.py::TestCausalSelfAttention
    pytest tests/test_model.py::TestMLP
    pytest tests/test_model.py::TestBlock
    pytest tests/test_model.py::TestGPT

Everything runs on the CPU and, unless a test says otherwise, in eval mode. One
GPT test additionally moves the model to MPS or CUDA where such a device exists.

What a green run does not show
    Most tests look at the model from outside: shapes, which inputs an output
    may depend on, dropout, loss values, whether training works, export parity.
    A few look at how it is built: they count parameters, or watch model.py's
    own classes while they run. Those need Block to be built from
    CausalSelfAttention and MLP, and GPT from Block.

    No test in this file verifies the following parts of the contract. For
    these, compare your code with the docstrings in model.py:

    * CausalSelfAttention: what a head computes. The tests cover the shape,
      which positions an output can see, dropout, the ban on ready-made
      attention layers and that n_head has an effect. They do not check that
      the dot products are scaled, nor, if the weights are organised per head,
      that every head is run.
    * MLP: that the non-linearity is GELU. The tests only require that there is
      one.
    * BigramLM and GPT: that the LM head is linear.

    Deliberately wrong models confirmed the first two points: with unscaled
    dot products, with only one of several per-head weight sets in use, or
    with ReLU in the MLP, every test still passes.

    The accelerator test is skipped on a machine without MPS or CUDA. A green
    run there says nothing about the `.to(device)` rule.
"""

import math
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tinylm import model as model_module
from tinylm.evaluate import collect_logits, nll_and_accuracy
from tinylm.model import GPT, MLP, BigramLM, Block, CausalSelfAttention, lm_loss
from tinylm.train import TrainConfig, load_run, train

V = 65  # vocabulary size of Tiny Shakespeare
B = 4  # batch size
BLOCK = 32  # block_size of the small test models
D = 64  # d_model of the small test models
HEADS = 4
LENGTHS = [1, 17, BLOCK]  # sequence lengths for the shape tests
T0S = [1, BLOCK // 2, BLOCK - 1]  # where the sequence is cut into "past" and "future"

# Attention has to be built from primitives: none of these may appear in model.py.
FORBIDDEN_NAMES = ("MultiheadAttention", "TransformerEncoder", "TransformerDecoder", "scaled_dot_product_attention")


# --- helpers ------------------------------------------------------------------------------------


def tokens(*shape: int, seed: int = 0) -> torch.Tensor:
    """Random token ids."""
    return torch.randint(V, shape, generator=torch.Generator().manual_seed(seed))


def features(*shape: int, seed: int = 0) -> torch.Tensor:
    """Random real-valued activations."""
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def same(a: torch.Tensor, b: torch.Tensor, atol: float) -> bool:
    return a.shape == b.shape and torch.allclose(a, b, atol=atol)


def scramble(module: torch.nn.Module) -> torch.nn.Module:
    """Add noise to every trainable parameter.

    Who can see what is a property of the architecture, not of particular
    weights, so it is tested on perturbed weights rather than at the
    initialisation. On a fresh model such a check could pass or fail merely
    because of how the weights happen to start, for example when a layer is
    initialised to zero.
    """
    generator = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for parameter in module.parameters():
            if parameter.requires_grad:
                parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))
    return module


def changed_at(x: torch.Tensor, positions: slice, seed: int) -> torch.Tensor:
    """A copy of x in which every entry at `positions` (along the sequence axis) is different."""
    generator = torch.Generator().manual_seed(seed)
    out = x.clone()
    if x.is_floating_point():
        out[:, positions] += torch.randn(out[:, positions].shape, generator=generator)
    else:  # token ids: shift each one by 1..V-1, so that it really is a different token
        out[:, positions] = (out[:, positions] + torch.randint(1, V, out[:, positions].shape, generator=generator)) % V
    return out


@torch.no_grad()
def past_is_unaffected_by_future(module: torch.nn.Module, x: torch.Tensor, t0: int, atol: float = 1e-6) -> bool:
    """Change the input at every position >= t0; report whether the output before t0 stayed the same."""
    return same(module(x)[:, :t0], module(changed_at(x, slice(t0, None), seed=t0))[:, :t0], atol)


@torch.no_grad()
def assert_each_position_depends_on_exactly_its_past(module: torch.nn.Module, x: torch.Tensor) -> None:
    """Position by position: the output at t reacts to the input at s if s <= t, and only then.

    Changes one input position at a time, so a mask that hides too much is
    caught as well as one that hides too little. "Unchanged" means the same as
    in the causality check above (atol 1e-6); "reacts" means a difference far
    above rounding noise at every single position.
    """
    base = module(x)
    for s in range(x.shape[1]):
        out = module(changed_at(x, slice(s, s + 1), seed=s))
        assert same(out[:, :s], base[:, :s], atol=1e-6), f"changing position {s} moved an earlier position"
        moved = (out[:, s:] - base[:, s:]).abs().amax(dim=(0, 2))
        assert (moved > 1e-4).all(), f"changing position {s} did not move every position from {s} on"


@torch.no_grad()
def assert_dropout_only_in_train_mode(module: torch.nn.Module, x: torch.Tensor) -> None:
    module = scramble(module)  # so that no output is zero just because a layer starts at zero
    module.eval()
    assert torch.equal(module(x), module(x)), "eval mode has to be deterministic"
    module.train()
    assert not same(module(x), module(x), atol=1e-6), "dropout has no effect in train mode"


def n_trainable(module: torch.nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def weight_shapes(module: torch.nn.Module) -> dict[str, torch.Size]:
    """Name and shape of every parameter."""
    return {name: parameter.shape for name, parameter in module.named_parameters()}


def watch_forward(
    monkeypatch: pytest.MonkeyPatch, cls: type, on_call: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor]
) -> None:
    """Until the end of the test, pass every output of cls.forward through on_call(module, output).

    The class is patched, not one instance, so every module of that class is
    watched, whether its owner runs it as `module(x)` or as `module.forward(x)`.
    """
    original = cls.forward

    def forward(self, *args, **kwargs):
        return on_call(self, original(self, *args, **kwargs))

    monkeypatch.setattr(cls, "forward", forward)


def make_bigram() -> BigramLM:
    torch.manual_seed(0)
    return BigramLM(vocab_size=V, d_model=32).eval()


def make_attention(causal: bool = True, dropout: float = 0.1, n_head: int = HEADS) -> CausalSelfAttention:
    torch.manual_seed(0)
    return CausalSelfAttention(d_model=D, n_head=n_head, block_size=BLOCK, dropout=dropout, causal=causal).eval()


def make_mlp(dropout: float = 0.1) -> MLP:
    torch.manual_seed(0)
    return MLP(d_model=D, dropout=dropout).eval()


def make_block(causal: bool = True, dropout: float = 0.1) -> Block:
    torch.manual_seed(0)
    return Block(d_model=D, n_head=HEADS, block_size=BLOCK, dropout=dropout, causal=causal).eval()


def make_gpt(causal: bool = True, dropout: float = 0.1, n_layer: int = 2, block_size: int = BLOCK) -> GPT:
    torch.manual_seed(0)
    return GPT(
        vocab_size=V, d_model=D, n_head=HEADS, n_layer=n_layer, block_size=block_size, dropout=dropout, causal=causal
    ).eval()


# --- 1. lm_loss ---------------------------------------------------------------------------------


class TestLmLoss:
    def test_matches_cross_entropy_on_flattened_inputs(self):
        logits = features(B, 17, V, seed=1).requires_grad_()
        targets = tokens(B, 17, seed=2)
        loss = lm_loss(logits, targets)
        expected = F.cross_entropy(logits.reshape(B * 17, V), targets.reshape(B * 17))
        assert loss.shape == (), "the loss is a scalar"
        assert loss.item() == pytest.approx(expected.item(), abs=1e-5)
        loss.backward()
        assert logits.grad is not None and logits.grad.abs().sum() > 0, "the loss is differentiable"

    @pytest.mark.parametrize("value", [0.0, 3.5])
    def test_equal_logits_give_ln_vocab(self, value):
        logits = torch.full((B, 17, V), value)
        assert lm_loss(logits, tokens(B, 17)).item() == pytest.approx(math.log(V), abs=1e-5)


# --- 2. BigramLM --------------------------------------------------------------------------------


class TestBigramLM:
    @pytest.mark.parametrize("length", [1, 17, 64])
    def test_output_shape(self, length):
        logits = make_bigram()(tokens(B, length))
        assert logits.shape == (B, length, V)
        assert logits.is_floating_point()

    def test_embedding_has_width_d_model(self):
        """Some parameter has a dimension of size d_model."""
        model = BigramLM(vocab_size=V, d_model=24)
        assert any(24 in parameter.shape for parameter in model.parameters())

    @pytest.mark.parametrize("j", [0, 8, 16])
    @torch.no_grad()
    def test_changing_one_token_changes_only_its_own_position(self, j):
        model = scramble(make_bigram())
        x = tokens(B, 17)
        before, after = model(x), model(changed_at(x, slice(j, j + 1), seed=j))
        others = [t for t in range(17) if t != j]
        assert same(before[:, others], after[:, others], atol=1e-6), "another position changed"
        assert not same(before[:, j], after[:, j], atol=1e-6), "the changed position did not react"

    @torch.no_grad()
    def test_logits_depend_only_on_the_token(self):
        model = scramble(make_bigram())
        x = tokens(B, 17)
        one_at_a_time = model(x.reshape(B * 17, 1))  # every token alone, as a sequence of length 1
        assert same(model(x).reshape(B * 17, 1, V), one_at_a_time, atol=1e-5)

    @pytest.mark.slow
    def test_trains_to_val_loss_2_60(self, tmp_path, corpus):
        """2000 steps with the training script's defaults reach a validation loss of at most 2.60."""
        train(TrainConfig(model="bigram", steps=2000), runs_root=tmp_path, corpus=corpus)
        model, cfg, _ = load_run("bigram", runs_root=tmp_path)
        logits, targets = collect_logits(model, corpus.ids["val"], cfg.block_size)
        assert nll_and_accuracy(logits, targets)["nll"] <= 2.60


# --- 3. CausalSelfAttention ---------------------------------------------------------------------


class TestCausalSelfAttention:
    @pytest.mark.parametrize("length", LENGTHS)
    def test_output_shape(self, length):
        assert make_attention()(features(B, length, D)).shape == (B, length, D)

    @pytest.mark.parametrize("t0", T0S)
    def test_past_does_not_see_future(self, t0):
        attention = scramble(make_attention())
        assert past_is_unaffected_by_future(attention, features(B, BLOCK, D), t0)

    @pytest.mark.parametrize("t0", T0S)
    def test_without_mask_the_same_check_detects_a_change(self, t0):
        attention = scramble(make_attention(causal=False))
        assert not past_is_unaffected_by_future(attention, features(B, BLOCK, D), t0)

    def test_each_position_depends_on_exactly_its_past(self):
        attention = scramble(make_attention())
        assert_each_position_depends_on_exactly_its_past(attention, features(B, BLOCK, D))

    def test_dropout_is_active_in_train_mode_only(self):
        assert_dropout_only_in_train_mode(make_attention(dropout=0.5), features(B, BLOCK, D))

    @torch.no_grad()
    def test_number_of_heads_matters(self):
        """Given the same weights, one head and four heads do not compute the same output.

        If the weights are organised per head, the two modules cannot share
        them. The test then stops there: it has seen that n_head shapes the
        module, but not what the heads compute.
        """
        four, one = scramble(make_attention(n_head=4)), make_attention(n_head=1)
        if weight_shapes(four) != weight_shapes(one):
            return
        one.load_state_dict(dict(four.named_parameters()), strict=False)  # the weights only, no buffers
        x = features(B, BLOCK, D)
        assert not same(one(x), four(x), atol=1e-4), "n_head has no effect on the output"

    def test_built_from_primitives(self):
        make_attention()(features(1, 2, D))  # an unimplemented file must not pass this check
        source = Path(model_module.__file__).read_text()
        found = [name for name in FORBIDDEN_NAMES if name in source]
        assert not found, f"model.py contains {found}: build attention from primitives instead"


# --- 4. MLP -------------------------------------------------------------------------------------


class TestMLP:
    @pytest.mark.parametrize("length", LENGTHS)
    def test_output_shape(self, length):
        assert make_mlp()(features(B, length, D)).shape == (B, length, D)

    def test_hidden_layer_is_four_times_wider(self):
        assert any(4 * D in parameter.shape for parameter in make_mlp().parameters())

    @torch.no_grad()
    def test_is_not_linear(self):
        mlp = scramble(make_mlp())
        a, b, zero = features(B, 17, D, seed=1), features(B, 17, D, seed=2), torch.zeros(B, 17, D)
        # A map without a non-linearity would satisfy f(a + b) = f(a) + f(b) - f(0).
        assert not same(mlp(a + b), mlp(a) + mlp(b) - mlp(zero), atol=1e-3)

    @torch.no_grad()
    def test_each_position_is_transformed_independently(self):
        mlp = scramble(make_mlp())
        x = features(B, 17, D)
        j = 8
        before, after = mlp(x), mlp(changed_at(x, slice(j, j + 1), seed=j))
        others = [t for t in range(17) if t != j]
        assert same(before[:, others], after[:, others], atol=1e-6), "another position changed"
        assert not same(before[:, j], after[:, j], atol=1e-6), "the changed position did not react"

    def test_dropout_is_active_in_train_mode_only(self):
        assert_dropout_only_in_train_mode(make_mlp(dropout=0.5), features(B, 17, D))


# --- 5. Block -----------------------------------------------------------------------------------


class TestBlock:
    @pytest.mark.parametrize("length", LENGTHS)
    def test_output_shape(self, length):
        assert make_block()(features(B, length, D)).shape == (B, length, D)

    @pytest.mark.parametrize("t0", T0S)
    def test_past_does_not_see_future(self, t0):
        assert past_is_unaffected_by_future(scramble(make_block()), features(B, BLOCK, D), t0)

    @pytest.mark.parametrize("t0", T0S)
    def test_without_mask_the_same_check_detects_a_change(self, t0):
        assert not past_is_unaffected_by_future(scramble(make_block(causal=False)), features(B, BLOCK, D), t0)

    def test_each_position_depends_on_exactly_its_past(self):
        assert_each_position_depends_on_exactly_its_past(scramble(make_block()), features(B, BLOCK, D))

    def test_dropout_is_active_in_train_mode_only(self):
        assert_dropout_only_in_train_mode(make_block(dropout=0.5), features(B, BLOCK, D))

    @torch.no_grad()
    def test_runs_attention_then_the_mlp(self, monkeypatch):
        """CausalSelfAttention runs once, then MLP once, and the MLP works on the attention's result.

        The test watches the forward methods of model.py's CausalSelfAttention
        and MLP classes, so the block has to be built from those two.
        """
        block = scramble(make_block())
        x, nudge = features(B, BLOCK, D), features(B, BLOCK, D, seed=7)
        calls, mlp_outputs, state = [], [], {"nudge": False}

        def after_attention(module, output):
            calls.append("attention")
            return output + nudge if state["nudge"] else output

        def after_mlp(module, output):
            calls.append("mlp")
            mlp_outputs.append(output)
            return output

        watch_forward(monkeypatch, CausalSelfAttention, after_attention)
        watch_forward(monkeypatch, MLP, after_mlp)
        block(x)
        assert calls == ["attention", "mlp"], "expected one CausalSelfAttention call, then one MLP call"
        state["nudge"] = True
        block(x)
        before, after = mlp_outputs
        assert not same(before, after, atol=1e-4), "a change to the attention's output did not reach the MLP"

    @torch.no_grad()
    def test_pre_layernorm_residual(self):
        """Adding one number to all C features of a position adds that number to the output there.

        A pre-LayerNorm residual block has this property. Post-LayerNorm, a
        missing LayerNorm or a missing residual connection breaks it.
        """
        block = scramble(make_block())
        x, shift = features(B, BLOCK, D), features(B, BLOCK, 1, seed=7)
        assert same(block(x + shift), block(x) + shift, atol=1e-4)


# --- 6. GPT -------------------------------------------------------------------------------------


class TestGPT:
    @pytest.mark.parametrize("length", LENGTHS)
    def test_output_shape(self, length):
        logits = make_gpt()(tokens(B, length))
        assert logits.shape == (B, length, V)
        assert logits.is_floating_point()

    @pytest.mark.parametrize("t0", T0S)
    def test_causality(self, t0):
        """Changing tokens at positions >= t0 leaves the logits at positions < t0 unchanged."""
        assert past_is_unaffected_by_future(scramble(make_gpt()), tokens(B, BLOCK), t0)

    @pytest.mark.parametrize("t0", T0S)
    def test_without_mask_the_same_check_detects_a_change(self, t0):
        """Negative control: with causal=False the causality check has to fail."""
        assert not past_is_unaffected_by_future(scramble(make_gpt(causal=False)), tokens(B, BLOCK), t0)

    def test_context_is_used(self):
        """Changing the token at position s changes the logits at every position >= s, and at no other."""
        assert_each_position_depends_on_exactly_its_past(scramble(make_gpt()), tokens(B, BLOCK))

    @torch.no_grad()
    def test_position_information_is_used(self):
        """A sequence that repeats one token still gets different logits at every position."""
        logits = scramble(make_gpt())(tokens(B, 1).repeat(1, BLOCK))
        difference_from_first = (logits[:, 1:] - logits[:, :1]).abs().amax(dim=(0, 2))
        assert (difference_from_first > 1e-3).all()

    @torch.no_grad()
    def test_batch_independence(self):
        """Changing one sequence does not change the logits of the other rows."""
        model = scramble(make_gpt())
        x = tokens(B, BLOCK)
        changed = x.clone()
        changed[0] = (changed[0] + 1) % V
        before, after = model(x), model(changed)
        assert same(before[1:], after[1:], atol=1e-6), "other rows changed"
        assert not same(before[0], after[0], atol=1e-6), "the changed row did not react"

    @pytest.mark.parametrize("k", [1, 5, BLOCK // 2, BLOCK - 1])
    @torch.no_grad()
    def test_prefix_consistency(self, k):
        """The first k positions get the same logits from a length-k input as from a full-length one."""
        model = scramble(make_gpt())
        x = tokens(B, BLOCK)
        assert same(model(x[:, :k]), model(x)[:, :k], atol=1e-5)

    def test_dropout_is_active_in_train_mode_only(self):
        assert_dropout_only_in_train_mode(make_gpt(dropout=0.5), tokens(B, BLOCK))

    @pytest.mark.parametrize("n_layer", [1, 3])
    @torch.no_grad()
    def test_runs_n_layer_blocks(self, monkeypatch, n_layer):
        """The model holds n_layer Blocks, and one forward pass runs each of them once."""
        model = make_gpt(n_layer=n_layer)
        called = []

        def record(module, output):
            called.append(module)
            return output

        watch_forward(monkeypatch, Block, record)
        model(tokens(B, BLOCK))
        assert len(called) == n_layer, f"one forward pass ran a Block {len(called)} times"
        assert len({id(module) for module in called}) == n_layer, "the same Block ran more than once"
        assert sum(isinstance(module, Block) for module in model.modules()) == n_layer

    @torch.no_grad()
    def test_final_layernorm(self, monkeypatch):
        """Adding one number to all C features of a position after the last Block leaves the logits unchanged.

        That is the case when a LayerNorm sits between the last Block and the LM head.
        """
        model = scramble(make_gpt())
        x, shift = tokens(B, BLOCK), features(B, BLOCK, 1, seed=7)
        state = {"calls": 0, "shift_at": 0}

        def shift_one_call(module, output):
            state["calls"] += 1
            return output + shift if state["calls"] == state["shift_at"] else output

        watch_forward(monkeypatch, Block, shift_one_call)
        expected = model(x)  # nothing is shifted yet: this pass only counts the Block calls
        assert state["calls"] > 0, "the forward pass ran no Block"
        state.update(shift_at=state["calls"], calls=0)
        assert same(model(x), expected, atol=1e-4)

    def test_position_embeddings_are_learned(self):
        """One learned vector of width d_model per position.

        So a model that accepts 5 more positions has 5 * d_model more trainable parameters.
        """
        extra = n_trainable(make_gpt(block_size=BLOCK + 5)) - n_trainable(make_gpt())
        assert extra == 5 * D

    @torch.no_grad()
    def test_initial_loss_is_close_to_ln_vocab(self):
        """A fresh model with the training defaults starts near the uniform guess."""
        torch.manual_seed(0)
        model = GPT(vocab_size=V, d_model=128, n_head=4, n_layer=4, block_size=64, dropout=0.1).eval()
        loss = lm_loss(model(tokens(32, 64, seed=1)), tokens(32, 64, seed=2)).item()
        assert math.log(V) - 0.1 <= loss <= math.log(V) + 0.45, f"initial loss {loss:.3f}, ln V = {math.log(V):.3f}"

    def test_overfits_one_batch(self):
        """A tiny model memorises one fixed batch of random sequences with random targets."""
        torch.manual_seed(0)
        model = GPT(vocab_size=V, d_model=64, n_head=4, n_layer=2, block_size=32, dropout=0.0).train()
        x, y = tokens(8, 32, seed=1), tokens(8, 32, seed=2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(300):
            loss = lm_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            final = lm_loss(model.eval()(x), y).item()
        assert final < 0.5, f"loss after 300 steps on one batch: {final:.3f}"

    @torch.no_grad()
    def test_torchscript_matches_eager(self):
        model = scramble(make_gpt())
        scripted = torch.jit.script(model)
        for shape in [(1, BLOCK), (3, 17), (5, 1)]:
            x = tokens(*shape)
            assert same(scripted(x), model(x), atol=1e-6)

    @torch.no_grad()
    def test_runs_on_an_accelerator_if_there_is_one(self):
        """After .to(device) the whole model works on that device (skipped without MPS or CUDA)."""
        model = make_gpt()
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            pytest.skip("no MPS or CUDA device on this machine")
        logits = model.to(device)(tokens(B, BLOCK).to(device))
        assert logits.shape == (B, BLOCK, V)
        assert logits.device.type == device
        assert torch.isfinite(logits).all()
