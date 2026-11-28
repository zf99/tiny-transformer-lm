"""Calibration of a trained run: reliability diagram, ECE and temperature scaling.

    python -m tinylm.calibrate --name gpt

A model is calibrated when its confidence matches its accuracy: of all the
predictions made with 70% confidence, 70% should be right. This script

1. bins the top-1 predictions on val and test into 15 equal-width confidence
   bins and computes the expected calibration error (ECE),
2. fits a single temperature T on the validation logits by minimising the NLL
   of softmax(logits / T),
3. reports NLL and ECE before and after scaling, and checks that scaling leaves
   every argmax (and so the accuracy) unchanged,
4. saves runs/<name>/reliability.png and adds everything to metrics.json.

Method and metric follow Guo et al., "On Calibration of Modern Neural Networks"
(2017).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from tinylm.evaluate import EVAL_SPLITS, collect_logits, update_metrics
from tinylm.train import check_device, load_run, run_dir

N_BINS = 15
SPARSE_BIN = 20  # the plot marks bins with fewer predictions than this as unreliable


def top1(logits: Tensor, temperature: float = 1.0) -> tuple[Tensor, Tensor]:
    """Confidence and class of the top-1 prediction of softmax(logits / temperature)."""
    confidence, prediction = torch.softmax(logits / temperature, dim=-1).max(dim=-1)
    return confidence, prediction


def reliability_bins(confidence: Tensor, correct: Tensor, n_bins: int = N_BINS) -> dict[str, list]:
    """Group predictions into equal-width confidence bins.

    Bin b holds the predictions with confidence in (b / n_bins, (b + 1) / n_bins].
    Returns, per bin, the number of predictions, their mean confidence and
    their accuracy (both 0.0 for an empty bin).
    """
    index = torch.clamp(torch.ceil(confidence * n_bins).long() - 1, 0, n_bins - 1)
    count = torch.bincount(index, minlength=n_bins)
    weight = count.clamp(min=1).double()
    mean_confidence = torch.bincount(index, weights=confidence.double(), minlength=n_bins) / weight
    accuracy = torch.bincount(index, weights=correct.double(), minlength=n_bins) / weight
    return {"count": count.tolist(), "confidence": mean_confidence.tolist(), "accuracy": accuracy.tolist()}


def expected_calibration_error(confidence: Tensor, correct: Tensor, n_bins: int = N_BINS) -> float:
    """ECE: the |accuracy - confidence| gap of each bin, weighted by the share of predictions in it."""
    bins = reliability_bins(confidence, correct, n_bins)
    total = sum(bins["count"])
    return sum(
        count / total * abs(accuracy - mean_confidence)
        for count, mean_confidence, accuracy in zip(bins["count"], bins["confidence"], bins["accuracy"])
    )


def fit_temperature(logits: Tensor, targets: Tensor) -> float:
    """The temperature T > 0 that minimises the NLL of softmax(logits / T) against targets.

    One parameter (log T, so that T stays positive), optimised with L-BFGS on
    the full set of logits. The NLL is convex in 1 / T, so there is a single
    minimum.
    """
    logits = logits.double()
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_t], lr=1.0, max_iter=200, tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe"
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return log_t.exp().item()


def _summarize(logits: Tensor, targets: Tensor, temperature: float) -> dict:
    confidence, prediction = top1(logits, temperature)
    correct = prediction == targets
    return {
        "nll": F.cross_entropy(logits / temperature, targets).item(),
        "ece": expected_calibration_error(confidence, correct),
        "accuracy": correct.double().mean().item(),
        "bins": reliability_bins(confidence, correct),
        "prediction": prediction,
    }


def calibration_report(data: dict[str, tuple[Tensor, Tensor]]) -> dict:
    """Fit T on the validation logits and summarise val and test before and after scaling.

    `data` maps "val" and "test" to (logits [N, V], targets [N]). Raises if
    scaling changes any argmax, which dividing logits by T > 0 must never do.
    """
    # float64 throughout: the fit is better conditioned and logits / T cannot create ties.
    data = {split: (logits.double(), targets) for split, (logits, targets) in data.items()}
    temperature = fit_temperature(*data["val"])

    report: dict = {
        "method": "temperature scaling: one T fitted on validation logits by minimising NLL",
        "n_bins": N_BINS,
        "temperature": temperature,
        "argmax_unchanged": True,
        "reliability": {"bin_edges": [b / N_BINS for b in range(N_BINS + 1)]},
    }
    for split in EVAL_SPLITS:
        logits, targets = data[split]
        before = _summarize(logits, targets, 1.0)
        after = _summarize(logits, targets, temperature)
        if not torch.equal(before["prediction"], after["prediction"]):
            report["argmax_unchanged"] = False
        report[split] = {
            "nll_before": before["nll"],
            "nll_after": after["nll"],
            "ece_before": before["ece"],
            "ece_after": after["ece"],
            "accuracy": before["accuracy"],
        }
        report["reliability"][split] = {"before": before["bins"], "after": after["bins"]}

    if not report["argmax_unchanged"]:
        raise RuntimeError("temperature scaling changed an argmax; dividing logits by T > 0 must never do that")
    return report


def calibrate_run(name: str, device: str = "cpu", runs_root: str | Path | None = None) -> dict:
    model, cfg, corpus = load_run(name, device, runs_root)
    out = run_dir(name, runs_root)
    data = {
        split: collect_logits(model, corpus.ids[split], cfg.block_size, device=device) for split in EVAL_SPLITS
    }
    report = calibration_report(data)
    plot_reliability(report, out / "reliability.png", title=f"Reliability of top-1 predictions, run '{name}'")
    report["plot"] = "reliability.png"
    update_metrics(out, {"calibration": report})
    return report


def plot_reliability(report: dict, path: str | Path, title: str = "Reliability of top-1 predictions") -> None:
    """Reliability diagram: accuracy against confidence, before and after temperature scaling.

    One column per split. The square panel shows each non-empty bin at its
    mean confidence and accuracy; a calibrated model sits on the diagonal.
    Bins with fewer than SPARSE_BIN predictions are drawn hollow and left out
    of the line. The strip below shows how the predictions are spread over the
    bins, which is what weights each bin's gap in the ECE.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink_soft, ink_muted = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
    grid_color, axis_color = "#e1e0d9", "#c3c2b7"
    edges = report["reliability"]["bin_edges"]
    series = (
        ("before", "#2a78d6", "o", "as trained (T = 1)"),
        ("after", "#eb6834", "s", f"temperature-scaled (T = {report['temperature']:.3f})"),
    )
    panel_titles = {"val": "Validation", "test": "Test"}
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]

    # Explicit layout in inches, so that the reliability panels are exactly square.
    side, strip_height, gap = 3.3, 0.85, 0.18
    left, between, bottom, header = 0.85, 0.95, 0.65, 1.15
    fig_w = left + len(EVAL_SPLITS) * side + (len(EVAL_SPLITS) - 1) * between + 0.6
    panel_top = bottom + strip_height + gap + side
    fig_h = panel_top + header

    with plt.rc_context({"font.family": "sans-serif", "font.size": 9, "axes.unicode_minus": False}):
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor=surface)
        handles = []
        has_sparse_bins = False
        for column, split in enumerate(EVAL_SPLITS):
            x0 = left + column * (side + between)
            strip = fig.add_axes([x0 / fig_w, bottom / fig_h, side / fig_w, strip_height / fig_h])
            panel = fig.add_axes(
                [x0 / fig_w, (bottom + strip_height + gap) / fig_h, side / fig_w, side / fig_h], sharex=strip
            )

            handles = panel.plot([0, 1], [0, 1], color=axis_color, linewidth=1.0, zorder=1, label="perfect calibration")
            for key, color, marker, label in series:
                bins = report["reliability"][split][key]
                solid = [b for b, count in enumerate(bins["count"]) if count >= SPARSE_BIN]
                sparse = [b for b, count in enumerate(bins["count"]) if 0 < count < SPARSE_BIN]
                handles += panel.plot(
                    [bins["confidence"][b] for b in solid],
                    [bins["accuracy"][b] for b in solid],
                    color=color,
                    linewidth=1.5,
                    marker=marker,
                    markersize=6.5,
                    markeredgecolor=surface,
                    markeredgewidth=1.4,
                    zorder=3,
                    clip_on=False,
                    label=label,
                )
                if sparse:
                    # Too few predictions for a stable accuracy: shown, but hollow and unconnected.
                    has_sparse_bins = True
                    panel.plot(
                        [bins["confidence"][b] for b in sparse],
                        [bins["accuracy"][b] for b in sparse],
                        linestyle="none",
                        marker=marker,
                        markersize=5.5,
                        markerfacecolor=surface,
                        markeredgecolor=color,
                        markeredgewidth=1.3,
                        zorder=2,
                        clip_on=False,
                    )
                total = sum(bins["count"])
                strip.stairs([count / total for count in bins["count"]], edges, color=color, linewidth=1.5, zorder=3)

            stats = report[split]
            panel.text(
                0.0,
                1.0 + 0.30 / side,
                panel_titles[split],
                transform=panel.transAxes,
                color=ink,
                fontsize=11,
                fontweight="bold",
            )
            panel.text(
                0.0,
                1.0 + 0.09 / side,
                f"ECE {stats['ece_before']:.3f} → {stats['ece_after']:.3f}      "
                f"NLL {stats['nll_before']:.3f} → {stats['nll_after']:.3f}",
                transform=panel.transAxes,
                color=ink_soft,
                fontsize=9,
            )
            panel.set_xlim(0, 1)
            panel.set_ylim(0, 1)
            panel.set_yticks(ticks)
            panel.tick_params(labelbottom=False)
            strip.set_xticks(ticks)
            strip.set_ylim(bottom=0)
            strip.set_xlabel("confidence of the top-1 prediction", color=ink_soft)
            if column == 0:
                panel.set_ylabel("accuracy", color=ink_soft)
                strip.set_ylabel("share of\npredictions", color=ink_soft)
            for ax in (panel, strip):
                ax.set_facecolor(surface)
                ax.grid(True, color=grid_color, linewidth=0.8, linestyle="-")
                ax.set_axisbelow(True)
                ax.tick_params(colors=ink_muted, length=0, labelsize=8)
                for edge in ("top", "right", "left"):
                    ax.spines[edge].set_visible(False)
                ax.spines["bottom"].set_color(axis_color)

        fig.text(
            left / fig_w,
            (panel_top + 0.95) / fig_h,
            f"{title} ({report['n_bins']} equal-width bins)",
            color=ink,
            fontsize=12,
            fontweight="bold",
            va="center",
        )
        fig.legend(
            [handles[1], handles[2], handles[0]],
            [handles[1].get_label(), handles[2].get_label(), handles[0].get_label()],
            loc="center left",
            bbox_to_anchor=((left - 0.08) / fig_w, (panel_top + 0.66) / fig_h),
            ncol=3,
            frameon=False,
            labelcolor=ink_soft,
            fontsize=9,
            handlelength=2.2,
            columnspacing=2.2,
            borderaxespad=0.0,
        )
        if has_sparse_bins:
            fig.text(
                left / fig_w,
                0.14 / fig_h,
                f"Hollow markers: bins with fewer than {SPARSE_BIN} predictions.",
                color=ink_muted,
                fontsize=8,
            )
        fig.savefig(path, dpi=200, facecolor=surface)
        plt.close(fig)


def print_report(report: dict, name: str) -> None:
    print(f"run '{name}': temperature fitted on validation logits: T = {report['temperature']:.4f}")
    header = ("NLL before", "NLL after", "ECE before", "ECE after", "accuracy")
    print(f"  {'split':5s} " + " ".join(f"{column:>10s}" for column in header))
    for split in EVAL_SPLITS:
        row = report[split]
        print(
            f"  {split:5s} {row['nll_before']:>10.4f} {row['nll_after']:>10.4f} "
            f"{row['ece_before']:>10.4f} {row['ece_after']:>10.4f} {row['accuracy']:>10.4f}"
        )
    print(f"  argmax unchanged by scaling: {'yes' if report['argmax_unchanged'] else 'NO'}")

    edges = report["reliability"]["bin_edges"]
    before, after = (report["reliability"]["test"][key] for key in ("before", "after"))
    print("\n  test reliability per bin (as trained | temperature-scaled)")
    print(f"  {'confidence bin':16s} {'count':>8s} {'conf':>6s} {'acc':>6s}  | {'count':>8s} {'conf':>6s} {'acc':>6s}")
    for b in range(report["n_bins"]):
        cells = []
        for bins in (before, after):
            if bins["count"][b]:
                cells.append(f"{bins['count'][b]:>8,} {bins['confidence'][b]:>6.3f} {bins['accuracy'][b]:>6.3f}")
            else:
                cells.append(f"{0:>8} {'-':>6s} {'-':>6s}")
        print(f"  ({edges[b]:.3f}, {edges[b + 1]:.3f}]   {cells[0]}  | {cells[1]}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tinylm.calibrate",
        description="Reliability diagram, ECE and temperature scaling for a trained run.",
    )
    parser.add_argument("--name", default="gpt", help="run name under runs/ (default: %(default)s)")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    report = calibrate_run(args.name, check_device(args.device))
    print_report(report, args.name)
    out = run_dir(args.name)
    print(f"\nwrote {out / 'reliability.png'} and updated {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
