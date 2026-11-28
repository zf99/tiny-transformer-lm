"""Tests for everything around the model: data, baselines, evaluation, calibration, export.

None of these touch src/tinylm/model.py, so they pass while it is still stubs.
Where a model is needed, a stand-in with a known answer is used.
"""

import ast
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tinylm import baselines
from tinylm.calibrate import (
    calibration_report,
    expected_calibration_error,
    fit_temperature,
    plot_reliability,
    reliability_bins,
    top1,
)
from tinylm.data import DATA_BYTES, CharVocab, get_batch, split_text
from tinylm.evaluate import collect_logits, nll_and_accuracy, update_metrics
from tinylm.export import CASES_FILE, SCRIPTED_FILE, export_model

REPO = Path(__file__).resolve().parents[1]


class NextTokenOracle(nn.Module):
    """Stand-in for a model: puts all its confidence on (token + 1) mod V."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return 20.0 * F.one_hot((idx + 1) % self.vocab_size, self.vocab_size).float()


class Uniform(nn.Module):
    """Stand-in for a model: scores every token equally."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return torch.zeros(idx.shape[0], idx.shape[1], self.vocab_size)


def synthetic_logits(n: int, sharpen: float, seed: int, vocab_size: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits whose labels are drawn from softmax(logits / sharpen).

    sharpen = 1 gives perfectly calibrated logits; sharpen > 1 gives
    overconfident ones whose ideal temperature is exactly `sharpen`.
    """
    generator = torch.Generator().manual_seed(seed)
    true_logits = 2.0 * torch.randn(n, vocab_size, generator=generator)
    labels = torch.multinomial(torch.softmax(true_logits, dim=-1), 1, generator=generator).squeeze(1)
    return true_logits * sharpen, labels


# --- data ---------------------------------------------------------------------------------------


def test_corpus_size_and_vocabulary(corpus):
    assert sum(len(ids) for ids in corpus.ids.values()) == DATA_BYTES
    assert corpus.vocab_size == 65
    assert list(corpus.vocab.chars) == sorted(set(corpus.vocab.chars))


def test_split_sizes(corpus):
    assert {name: len(ids) for name, ids in corpus.ids.items()} == {
        "train": 892_315,
        "val": 111_539,
        "test": 111_540,
    }


def test_splits_are_contiguous_and_in_order():
    text = "".join(chr(ord("a") + i % 26) for i in range(1000))
    parts = split_text(text)
    assert [len(parts[name]) for name in ("train", "val", "test")] == [800, 100, 100]
    assert parts["train"] + parts["val"] + parts["test"] == text


def test_encode_decode_round_trip(corpus):
    sample = corpus.text["train"][:500]
    ids = corpus.vocab.encode(sample)
    assert ids.dtype == torch.long and ids.shape == (500,)
    assert corpus.vocab.decode(ids) == sample
    assert CharVocab.from_text("hello").chars == "ehlo"


def test_get_batch_shapes_and_shift_by_one():
    data = torch.arange(1000)  # every token equals its position, so the shift is visible
    x, y = get_batch(data, block_size=16, batch_size=8, generator=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (8, 16)
    assert x.dtype == y.dtype == torch.long
    assert torch.equal(y, x + 1)  # y[b, t] is the token after x[b, t]
    assert torch.equal(x[:, 1:], y[:, :-1])  # y is x shifted left by one
    assert torch.equal(x, x[:, :1] + torch.arange(16))  # each row is a contiguous window
    assert x.min() >= 0 and y.max() <= 999


def test_get_batch_on_the_corpus(corpus):
    data = corpus.ids["val"]
    x, y = get_batch(data, block_size=64, batch_size=32, generator=torch.Generator().manual_seed(1))
    assert x.shape == y.shape == (32, 64)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert int(x.max()) < corpus.vocab_size


def test_get_batch_is_reproducible_and_reaches_both_ends():
    data = torch.arange(40)
    first = get_batch(data, 8, 4, torch.Generator().manual_seed(3))
    again = get_batch(data, 8, 4, torch.Generator().manual_seed(3))
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])
    x, y = get_batch(data, 8, 4000, torch.Generator().manual_seed(4))
    assert x.min() == 0 and y.max() == 39  # first and last token are both used, none out of range


# --- baselines ----------------------------------------------------------------------------------


def test_baseline_numbers(corpus):
    report = baselines.compute(corpus)
    assert report["bigram"]["val_nll"] == pytest.approx(2.496, abs=2e-3)
    assert report["bigram"]["test_nll"] == pytest.approx(2.503, abs=2e-3)
    assert report["unigram"]["val_nll"] == pytest.approx(3.307, abs=2e-3)
    assert report["bigram"]["val_nll"] < report["unigram"]["val_nll"] < math.log(65)


def test_add_one_smoothing_by_hand():
    train = torch.tensor([0, 0, 1])  # pairs: (0, 0) and (0, 1); vocabulary of 3
    bigram = baselines.bigram_log_probs(train, vocab_size=3).exp()
    assert torch.allclose(bigram[0], torch.tensor([2 / 5, 2 / 5, 1 / 5], dtype=torch.double))
    assert torch.allclose(bigram[2], torch.full((3,), 1 / 3, dtype=torch.double))  # unseen context
    assert torch.allclose(bigram.sum(dim=1), torch.ones(3, dtype=torch.double))
    unigram = baselines.unigram_log_probs(train, vocab_size=3).exp()
    assert torch.allclose(unigram, torch.tensor([3 / 6, 2 / 6, 1 / 6], dtype=torch.double))


def test_data_report(corpus):
    report = baselines.compute(corpus)["data_report"]
    assert report["train"]["unseen_word_share"] == 0.0
    for split in ("val", "test"):
        assert 0.0 < report[split]["unseen_word_share"] < 0.5
    for split in ("train", "val", "test"):
        speakers = report[split]["top_speakers"]
        assert len(speakers) == 8
        assert [count for _, count in speakers] == sorted((count for _, count in speakers), reverse=True)
    assert baselines.top_speakers("ROMEO:\nHi.\n\nFirst Citizen:\nNo: not a name.\nROMEO:\nBye.\n") == [
        ("ROMEO", 2),
        ("First Citizen", 1),
    ]
    assert baselines.words("O'er the HILL, 'tis") == ["o'er", "the", "hill", "tis"]


# --- evaluation ---------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [65, 129, 200, 1000])  # with and without a shorter last window
def test_collect_logits_scores_every_target_once_and_in_order(n):
    vocab_size, block_size = 7, 16
    ids = torch.arange(n) % vocab_size  # the next token is always (token + 1) mod V
    logits, targets = collect_logits(NextTokenOracle(vocab_size), ids, block_size, batch_size=3)
    assert logits.shape == (n - 1, vocab_size)
    assert torch.equal(targets, ids[1:])
    metrics = nll_and_accuracy(logits, targets)
    assert metrics["n_tokens"] == n - 1
    assert metrics["accuracy"] == 1.0  # only true if row i is aligned with target i
    assert metrics["nll"] < 1e-6


def test_uniform_model_scores_ln_vocab():
    vocab_size = 11
    ids = torch.randint(vocab_size, (500,), generator=torch.Generator().manual_seed(0))
    logits, targets = collect_logits(Uniform(vocab_size), ids, block_size=32)
    assert nll_and_accuracy(logits, targets)["nll"] == pytest.approx(math.log(vocab_size), abs=1e-6)


def test_update_metrics_merges(tmp_path):
    update_metrics(tmp_path, {"val": {"nll": 1.0}, "run": "x"})
    merged = update_metrics(tmp_path, {"calibration": {"temperature": 1.1}, "run": "y"})
    assert merged == {"val": {"nll": 1.0}, "run": "y", "calibration": {"temperature": 1.1}}


# --- calibration --------------------------------------------------------------------------------


def test_ece_by_hand():
    confidence = torch.tensor([0.9, 0.9, 0.9, 0.9, 0.55, 0.55])
    correct = torch.tensor([True, True, False, False, True, False])
    # bin of 0.9: accuracy 0.5, gap 0.4, weight 4/6; bin of 0.55: accuracy 0.5, gap 0.05, weight 2/6
    assert expected_calibration_error(confidence, correct) == pytest.approx(4 / 6 * 0.4 + 2 / 6 * 0.05)
    bins = reliability_bins(confidence, correct)
    assert sum(bins["count"]) == 6 and len(bins["count"]) == 15
    assert bins["count"][13] == 4 and bins["count"][8] == 2  # (0.867, 0.933] and (0.533, 0.6]


def test_ece_calibrated_vs_overconfident():
    calibrated = synthetic_logits(50_000, sharpen=1.0, seed=0)
    overconfident = synthetic_logits(50_000, sharpen=2.0, seed=0)

    def ece(logits, labels):
        confidence, prediction = top1(logits)
        return expected_calibration_error(confidence, prediction == labels)

    assert ece(*calibrated) < 0.02
    assert ece(*overconfident) > 0.15


@pytest.mark.parametrize("true_temperature", [0.5, 1.0, 2.0])
def test_fit_temperature_recovers_known_temperature(true_temperature):
    logits, labels = synthetic_logits(50_000, sharpen=true_temperature, seed=1)
    assert fit_temperature(logits, labels) == pytest.approx(true_temperature, rel=0.03)


def test_calibration_report_and_plot(tmp_path):
    data = {
        "val": synthetic_logits(20_000, sharpen=1.5, seed=2),
        "test": synthetic_logits(20_000, sharpen=1.5, seed=3),
    }
    report = calibration_report(data)
    assert report["temperature"] == pytest.approx(1.5, rel=0.05)
    assert report["argmax_unchanged"] is True
    for split in ("val", "test"):
        assert report[split]["ece_after"] < report[split]["ece_before"]
        assert report[split]["nll_after"] < report[split]["nll_before"]
        assert sum(report["reliability"][split]["before"]["count"]) == 20_000
    plot_reliability(report, tmp_path / "reliability.png")
    assert (tmp_path / "reliability.png").stat().st_size > 10_000


# --- export -------------------------------------------------------------------------------------


def run_parity_check(directory: Path) -> subprocess.CompletedProcess:
    script = REPO / "scripts" / "parity_check.py"
    return subprocess.run([sys.executable, str(script)], cwd=directory, capture_output=True, text=True)


def test_export_passes_parity_check_in_a_fresh_process(tmp_path):
    summary = export_model(NextTokenOracle(65), vocab_size=65, max_length=64, directory=tmp_path)
    assert summary["case_shapes"] == [[1, 64], [3, 17], [5, 1]]
    assert summary["max_abs_diff_scripted_vs_eager"] <= 1e-6
    result = run_parity_check(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "parity OK: 3 cases" in result.stdout


def test_parity_check_fails_on_a_mismatch(tmp_path):
    export_model(NextTokenOracle(65), vocab_size=65, max_length=64, directory=tmp_path)
    cases = torch.load(tmp_path / CASES_FILE)
    cases[1]["logits"] = cases[1]["logits"] + 1e-3
    torch.save(cases, tmp_path / CASES_FILE)
    result = run_parity_check(tmp_path)
    assert result.returncode != 0
    assert "AssertionError" in result.stderr and "case 1" in result.stderr


def test_parity_check_imports_only_torch():
    tree = ast.parse((REPO / "scripts" / "parity_check.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert imported == {"torch"}


def test_export_clips_lengths_to_block_size(tmp_path):
    summary = export_model(Uniform(65), vocab_size=65, max_length=8, directory=tmp_path)
    assert summary["case_shapes"] == [[1, 8], [3, 8], [5, 1]]
    assert (tmp_path / SCRIPTED_FILE).is_file()
