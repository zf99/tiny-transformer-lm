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
    Others look at how it is built: they count parameters, set weights to known
    values, follow gradients, or watch model.py's own classes while they run.
    Those need Block to be built from CausalSelfAttention and MLP, and GPT from
    Block.

    The tests were run against deliberately wrong versions of model.py, each
    with one mistake. Three kinds of mistake are known to pass every test:

    * Attention heads that do not attend independently of each other, for
      example when the scaled dot products are averaged over the heads. The
      tests that set known weights give every head the same input.
    * Dot products that are not scaled, if the attention keeps its weights in
      tensors with more than two dimensions (say, one stacked tensor for all
      heads). test_dot_products_are_scaled and its companion without the mask
      cannot set such weights and are skipped.
    * A Block whose two sub-layers share one LayerNorm object instead of
      having one each.

    Other mistakes may get through as well: a green run is strong evidence,
    not a proof. When in doubt, compare your code with the docstrings in
    model.py.

    The accelerator test is skipped on a machine without MPS or CUDA. A green
    run there says nothing about the `.to(device)` rule.
"""

import inspect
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


@torch.no_grad()
def assert_no_dropout_at_rate_zero(module: torch.nn.Module, x: torch.Tensor) -> None:
    """A module built with dropout=0.0 is deterministic in train mode as well."""
    module = scramble(module).train()
    assert torch.equal(module(x), module(x)), "something is dropped although the dropout rate is 0"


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


def standardised(x: torch.Tensor) -> torch.Tensor:
    """x with mean 0 and variance 1 over the features of every position."""
    x = x - x.mean(dim=-1, keepdim=True)
    return x / x.pow(2).mean(dim=-1, keepdim=True).sqrt()


def is_bias(parameter: torch.Tensor) -> bool:
    """A trained parameter with at most one dimension longer than 1 is a bias, however it is stored."""
    return sum(size > 1 for size in parameter.shape) <= 1


def pass_input_through(module: torch.nn.Module, width: int) -> bool:
    """Set the weights so that every linear map in `module` hands on its input unchanged.

    Every bias becomes 0. A weight matrix that maps `width` features to
    m * `width` features becomes m copies of the identity, so a layer that
    computes queries, keys and values in one go returns its input three times.
    One that maps `width` features to fewer, as the layers of a single head
    do, keeps the first of them. Parameters that are not trained, such as a
    mask or a constant, are left alone. Returns False if some weight has
    another shape: the weights are then organised in a way this helper cannot
    set.
    """
    identity = torch.eye(width)
    with torch.no_grad():
        for parameter in module.parameters():
            shape = tuple(parameter.shape)
            if not parameter.requires_grad:
                continue
            if is_bias(parameter):
                parameter.zero_()
            elif len(shape) != 2:
                return False
            elif shape[1] == width and shape[0] % width == 0:
                parameter.copy_(identity.repeat(shape[0] // width, 1))
            elif shape[0] == width and shape[1] % width == 0:
                parameter.copy_(identity.repeat(1, shape[1] // width))
            elif shape[1] == width and shape[0] < width:
                parameter.copy_(identity[: shape[0]])
            else:
                return False
    return True


def keep_only_paths(module: torch.nn.Module, paths: dict[tuple[int, int], float]) -> None:
    """Set every trained weight and bias of `module` to 0, except the entries `paths` of each weight matrix.

    `paths` maps (row, column) to a value. In a weight with more than two
    dimensions, such as that of a convolution with kernel size 1, row and
    column are its first two dimensions longer than 1.
    """
    with torch.no_grad():
        for parameter in module.parameters():
            if not parameter.requires_grad:
                continue
            parameter.zero_()
            if is_bias(parameter):
                continue
            long = [axis for axis, size in enumerate(parameter.shape) if size > 1]
            for (row, column), value in paths.items():
                index = [0] * parameter.dim()
                index[long[0]], index[long[1]] = row, column
                parameter[tuple(index)] = value


def last_block_changer(monkeypatch: pytest.MonkeyPatch, model: GPT) -> Callable[..., torch.Tensor]:
    """Returns run(idx, change): the logits for idx when the output of the last Block is passed through `change`.

    Watches model.py's Block class until the end of the test. Every run first
    makes one unchanged forward pass, to count how many Blocks run.
    """
    state = {"calls": 0, "change_at": 0, "change": None}

    def change_one_call(module, output):
        state["calls"] += 1
        return state["change"](output) if state["calls"] == state["change_at"] else output

    watch_forward(monkeypatch, Block, change_one_call)

    def run(idx: torch.Tensor, change: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        state.update(calls=0, change_at=0)
        model(idx)
        assert state["calls"] > 0, "the forward pass ran no Block"
        state.update(calls=0, change_at=state["calls"], change=change)
        logits = model(idx)
        state["change_at"] = 0
        return logits

    return run


def opposite_pair(n_head: int) -> tuple[torch.Tensor, float]:
    """An input of two positions for the attention tests, and the number a it is made of.

    Position 0 holds -a in all D features and position 1 holds +a. a is chosen
    so that the dot products of position 1 with positions 0 and 1 within one
    head, divided by sqrt(head_dim), are -ln(3)/2 and +ln(3)/2. The softmax of
    those two is (1/4, 3/4).
    """
    a = math.sqrt(math.log(3) / (2 * math.sqrt(D // n_head)))
    x = torch.full((B, 2, D), a)
    x[:, 0] = -a
    return x, a


def record_constructions(monkeypatch: pytest.MonkeyPatch, cls: type) -> list[dict]:
    """Until the end of the test, note the arguments of every cls(...) call, by parameter name."""
    seen = []
    original = cls.__init__
    signature = inspect.signature(original)

    def init(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        seen.append(dict(list(bound.arguments.items())[1:]))  # without self
        original(self, *args, **kwargs)

    monkeypatch.setattr(cls, "__init__", init)
    return seen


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

    @torch.no_grad()
    def test_lm_head_is_linear(self):
        """The logits after the V tokens, as a V x V table, have rank d_model once the mean row is removed.

        An embedding of width d_model followed by a linear head gives exactly
        that: every row is a linear function of d_model numbers, plus the
        head's bias, which all rows share. A non-linear head, or a
        non-linearity after the head, gives a higher rank.
        """
        width = 8
        torch.manual_seed(0)
        model = scramble(BigramLM(vocab_size=V, d_model=width).eval())
        table = model(torch.arange(V).view(1, V))[0].double()  # row i: the logits after token i
        table = table - table.mean(dim=0)  # removes what all rows share
        singular = torch.linalg.svdvals(table)
        rank = int((singular > 1e-4 * singular[0]).sum())
        assert rank == width, f"the table has rank {rank}, d_model is {width}"

    @torch.no_grad()
    def test_logits_are_embedding_times_head(self):
        """When every parameter moves along a straight line, each logit follows a parabola.

        The logits are a product of two sets of weights, the embedding and the
        head, plus a bias. A product of two straight lines is a parabola, and
        the third difference of a parabola is zero. A non-linearity between
        the embedding and the head, or after the head, bends it.
        """
        model = scramble(make_bigram())
        weights = [parameter for parameter in model.parameters() if parameter.requires_grad]
        generator = torch.Generator().manual_seed(7)
        steps = [torch.randn(weight.shape, generator=generator) for weight in weights]
        x = tokens(B, 17)
        logits = []
        for _ in range(4):
            logits.append(model(x))
            for weight, step in zip(weights, steps):
                weight.add_(step)
        third_difference = logits[3] - 3 * logits[2] + 3 * logits[1] - logits[0]
        largest = max(at_step.abs().max() for at_step in logits)
        assert third_difference.abs().max() < 1e-3 * largest  # zero, up to the rounding of single precision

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

    def test_dropout_rate_zero_drops_nothing(self):
        assert_no_dropout_at_rate_zero(make_attention(dropout=0.0), features(B, BLOCK, D))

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
        trained = {name: parameter for name, parameter in four.named_parameters() if parameter.requires_grad}
        one.load_state_dict(trained, strict=False)  # the weights only: no buffers, no constants
        x = features(B, BLOCK, D)
        assert not same(one(x), four(x), atol=1e-4), "n_head has no effect on the output"

    @pytest.mark.parametrize("n_head", [1, HEADS])
    @torch.no_grad()
    def test_dot_products_are_scaled(self, n_head):
        """Position 1 attends 1/4 to position 0 and 3/4 to itself if its scaled dot products with them differ by ln 3.

        The test sets the weights so that queries, keys and values are copies
        of the input. Position 0 holds -a in all C features and position 1
        holds +a, with a chosen so that the dot products within one head,
        divided by sqrt(head_dim), are -ln(3)/2 and +ln(3)/2. Their softmax is
        (1/4, 3/4), so position 1 returns -a/4 + 3a/4 = a/2. Position 0 sees
        only itself and returns -a. Without the division position 1 would
        return nearly +a.

        Skipped if the weights are organised in a way the test cannot set, for
        example as tensors with more than two dimensions.
        """
        attention = make_attention(n_head=n_head)
        if not pass_input_through(attention, D):
            pytest.skip("the weights are organised in a way this test cannot set")
        x, a = opposite_pair(n_head)
        expected = torch.full((B, 2, D), a / 2)
        expected[:, 0] = -a
        assert same(attention(x), expected, atol=1e-4)

    @torch.no_grad()
    def test_without_mask_position_0_attends_to_position_1_too(self):
        """The same input without the causal mask: position 0 sees both positions and returns -a/2.

        Its scaled dot products with positions 0 and 1 are +ln(3)/2 and
        -ln(3)/2, so it attends 3/4 to itself and 1/4 to position 1. Skipped
        in the same case as the test above.
        """
        attention = make_attention(causal=False)
        if not pass_input_through(attention, D):
            pytest.skip("the weights are organised in a way this test cannot set")
        x, a = opposite_pair(HEADS)
        expected = torch.full((B, 2, D), a / 2)
        expected[:, 0] = -a / 2
        assert same(attention(x), expected, atol=1e-4)

    def test_weights_for_queries_keys_values_and_the_output(self):
        """The weight matrices hold 4 * d_model^2 numbers.

        d_model^2 each for the queries, the keys, the values and the output
        projection, however they are split over layers or heads.
        """
        weights = sum(p.numel() for p in make_attention().parameters() if p.requires_grad and not is_bias(p))
        assert weights == 4 * D * D, f"{weights} weights, 4 * d_model^2 is {4 * D * D}"

    def test_every_weight_is_used(self):
        """No row, column or other slice of a weight tensor is without effect on the output.

        The test looks at the gradient of the output with respect to the
        weights: no complete slice of it may be zero. It is zero for the
        weights of a head that is never run, or whose result is thrown away.
        """
        attention = scramble(make_attention())
        out = attention(features(B, BLOCK, D))
        (out * features(B, BLOCK, D, seed=7)).sum().backward()
        for name, parameter in attention.named_parameters():
            if not parameter.requires_grad or is_bias(parameter):
                continue
            assert parameter.grad is not None, f"{name} has no effect on the output"
            for axis in range(parameter.dim()):
                others = [d for d in range(parameter.dim()) if d != axis]
                used = parameter.grad.abs().sum(dim=others) > 0
                assert used.all(), f"part of {name} has no effect on the output"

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
        """Checked at a width other than the default, so that a hidden size that is merely fixed does not pass."""
        assert any(4 * 24 in parameter.shape for parameter in MLP(d_model=24, dropout=0.1).parameters())

    @torch.no_grad()
    def test_is_not_linear(self):
        mlp = scramble(make_mlp())
        a, b, zero = features(B, 17, D, seed=1), features(B, 17, D, seed=2), torch.zeros(B, 17, D)
        # A map without a non-linearity would satisfy f(a + b) = f(a) + f(b) - f(0).
        assert not same(mlp(a + b), mlp(a) + mlp(b) - mlp(zero), atol=1e-3)

    @torch.no_grad()
    def test_non_linearity_is_gelu(self):
        """With a single path from input feature 0 to output feature 0, the MLP computes GELU on that feature.

        The path: entry [0, 0] of both weight matrices is 1, every other
        weight and every bias is 0. The exact GELU and its tanh approximation
        both pass; they differ by less than 0.001.
        """
        mlp = make_mlp()
        keep_only_paths(mlp, {(0, 0): 1.0})
        z = torch.linspace(-3, 3, 25)
        x = torch.zeros(1, 25, D)
        x[0, :, 0] = z
        assert same(mlp(x)[0, :, 0], F.gelu(z), atol=2e-3)

    @torch.no_grad()
    def test_non_linearity_sits_between_the_two_layers(self):
        """With two paths of opposite sign from input feature 0 to output feature 0, the MLP returns that feature.

        One path runs through hidden unit 0 with weights +1 and +1, the other
        through hidden unit 1 with weights -1 and -1. The output is then
        GELU(z) - GELU(-z), which is z. A non-linearity before the first layer
        or after the second one gives something else.

        Both matrices get the same three entries, so that the test need not
        know whether a matrix is stored as (out, in) or as (in, out). The
        entry that is not on a path only meets a feature that is zero, or one
        that the test does not look at.
        """
        mlp = make_mlp()
        keep_only_paths(mlp, {(0, 0): 1.0, (0, 1): -1.0, (1, 0): -1.0})
        z = torch.linspace(-3, 3, 25)
        x = torch.zeros(1, 25, D)
        x[0, :, 0] = z
        assert same(mlp(x)[0, :, 0], z, atol=1e-4)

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

    def test_dropout_rate_zero_drops_nothing(self):
        assert_no_dropout_at_rate_zero(make_mlp(dropout=0.0), features(B, 17, D))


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

    def test_dropout_rate_zero_drops_nothing(self):
        assert_no_dropout_at_rate_zero(make_block(dropout=0.0), features(B, BLOCK, D))

    def test_hands_its_arguments_on(self, monkeypatch):
        """The block builds its attention and its MLP with the arguments it was given itself."""
        attentions = record_constructions(monkeypatch, CausalSelfAttention)
        mlps = record_constructions(monkeypatch, MLP)
        given = dict(d_model=48, n_head=6, block_size=10, dropout=0.25, causal=False)
        Block(**given)
        assert attentions, "the block built no CausalSelfAttention"
        assert all(given.items() <= seen.items() for seen in attentions), f"CausalSelfAttention got {attentions}"
        assert mlps, "the block built no MLP"
        assert all(dict(d_model=48, dropout=0.25).items() <= seen.items() for seen in mlps), f"MLP got {mlps}"

    @torch.no_grad()
    def test_runs_attention_then_the_mlp(self, monkeypatch):
        """CausalSelfAttention runs once, then MLP once, and the MLP works on the attention's result.

        The attention's result also stays in the stream: a nudge to it shows up
        in the block's output, on top of what it changes in the MLP's result.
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
        plain = block(x)
        assert calls == ["attention", "mlp"], "expected one CausalSelfAttention call, then one MLP call"
        state["nudge"] = True
        nudged = block(x)
        before, after = mlp_outputs
        assert not same(before, after, atol=1e-4), "a change to the attention's output did not reach the MLP"
        assert same(nudged - plain, nudge + after - before, atol=1e-4), "the attention's result is not in the stream"

    @torch.no_grad()
    def test_pre_layernorm_residual(self):
        """Adding one number to all C features of a position adds that number to the output there.

        A pre-LayerNorm residual block has this property. Post-LayerNorm, a
        missing LayerNorm or a missing residual connection breaks it.
        """
        block = scramble(make_block())
        x, shift = features(B, BLOCK, D), features(B, BLOCK, 1, seed=7)
        assert same(block(x + shift), block(x) + shift, atol=1e-4)

    @torch.no_grad()
    def test_layernorms_remove_the_scale(self, monkeypatch):
        """Doubling what a sub-layer reads does not change its result: a LayerNorm divides the scale away.

        First run: the block on x. Second run: the block on 2 * x, with the
        attention's result replaced by twice its result from the first run, so
        that the MLP reads twice what it read before. Each sub-layer has to
        return what it returned in the first run. The tolerance is wide,
        because the small constant under a LayerNorm's square root makes this
        slightly inexact.
        """
        block = scramble(make_block())
        x = features(B, BLOCK, D)
        results = {"attention": [], "mlp": []}

        def after_attention(module, output):
            results["attention"].append(output)
            return output if len(results["attention"]) == 1 else 2 * results["attention"][0]

        def after_mlp(module, output):
            results["mlp"].append(output)
            return output

        watch_forward(monkeypatch, CausalSelfAttention, after_attention)
        watch_forward(monkeypatch, MLP, after_mlp)
        block(x)
        block(2 * x)
        assert len(results["attention"]) == 2 and len(results["mlp"]) == 2, "expected one call of each per run"
        assert same(results["attention"][1], results["attention"][0], atol=1e-2), "the attention's result changed"
        assert same(results["mlp"][1], results["mlp"][0], atol=1e-2), "the MLP's result changed"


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

    def test_dropout_rate_zero_drops_nothing(self):
        assert_no_dropout_at_rate_zero(make_gpt(dropout=0.0), tokens(B, BLOCK))

    def test_hands_its_arguments_on(self, monkeypatch):
        """The model builds its Blocks with the arguments it was given itself."""
        blocks = record_constructions(monkeypatch, Block)
        given = dict(d_model=48, n_head=6, block_size=10, dropout=0.25, causal=False)
        GPT(vocab_size=11, n_layer=3, **given)
        assert blocks, "the model built no Block"
        assert all(given.items() <= seen.items() for seen in blocks), f"Block got {blocks}"

    def test_every_parameter_takes_part_in_the_forward_pass(self):
        """Backpropagation from the logits reaches every trainable parameter.

        A layer that is built but never called is left without a gradient.
        """
        model = make_gpt()
        model(tokens(B, BLOCK)).sum().backward()
        left_out = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not left_out, f"not used in the forward pass: {left_out}"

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

        So does doubling the features. Both hold when a LayerNorm sits between
        the last Block and the LM head. The doubling gets a wider tolerance,
        because the small constant under a LayerNorm's square root makes it
        slightly inexact.
        """
        model = scramble(make_gpt())
        x, shift = tokens(B, BLOCK), features(B, BLOCK, 1, seed=7)
        expected = model(x)
        run = last_block_changer(monkeypatch, model)
        assert same(run(x, lambda output: output + shift), expected, atol=1e-4)
        assert same(run(x, lambda output: 2 * output), expected, atol=1e-2)

    @torch.no_grad()
    def test_lm_head_is_linear(self, monkeypatch):
        """Past the final LayerNorm, the logits are a linear function of the features.

        The test replaces the output of the last Block by features that have
        mean 0 and variance 1 at every position. A LayerNorm leaves such
        features as they are, apart from its own weight and bias, so the
        logits have to be linear in them. For two such inputs u and v that are
        orthogonal, (u + v) / sqrt(2) is a third one, and its logits follow
        from theirs.
        """
        model = scramble(make_gpt())
        x = tokens(B, BLOCK)
        a, b = standardised(features(B, BLOCK, D, seed=1)), standardised(features(B, BLOCK, D, seed=2))
        u, v = standardised(a + b), standardised(a - b)  # orthogonal, because a and b have the same length
        run = last_block_changer(monkeypatch, model)

        def logits_for(replacement):
            return run(x, lambda output: replacement)

        assert not same(logits_for(u), logits_for(v), atol=1e-4), "the logits ignore the last Block's output"
        centre = (logits_for(u) + logits_for(-u)) / 2  # the logits that the linear function gives for zero
        expected = centre + (logits_for(u) - centre + logits_for(v) - centre) / math.sqrt(2)
        assert same(logits_for((u + v) / math.sqrt(2)), expected, atol=1e-4)

    @torch.no_grad()
    def test_logits_come_only_from_the_last_block(self, monkeypatch):
        """With the last Block's output replaced by one vector at every position, all positions get the same logits.

        And they get them whatever the tokens are. So whatever the tokens and
        the positions contribute has to pass through the last Block.
        """
        model = scramble(make_gpt())
        fixed = features(1, 1, D, seed=1).expand(B, BLOCK, D)
        run = last_block_changer(monkeypatch, model)
        first, second = (run(tokens(B, BLOCK, seed=seed), lambda output: fixed) for seed in (0, 1))
        assert same(first, first[:1, :1].expand_as(first), atol=1e-6), "the logits differ between positions"
        assert same(first, second, atol=1e-6), "the logits depend on the tokens"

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
