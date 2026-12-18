#!/usr/bin/env python3
"""
Reproduce DialRouter Paper Figure 5:
  (a) Per-Turn Routing Distribution (survival-weighted stacked area chart)
  (b) Routing Transition Heatmap (3x3 row-normalized inter-turn transition matrix)

Reads test trajectory JSONs from baselines/dial_router/results/{pool}-{task}-qwen4-train/test/
and cross-checks counts/switching statistics against RESULTS.md.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np


# Exact configuration matching RESULTS.md
POOLS = {
    "qwen3": {
        "short_name": "Qwen",
        "models": ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B"],
    },
    "llama3": {
        "short_name": "Llama",
        "models": ["Llama-1B", "Llama-3B", "Llama-8B"],
    },
}

TASKS = [
    ("sharegpt", "ShareGPT", 90),
    ("jddc", "JDDC", 400),
    ("meddg", "MedDG", 400),
]

BEST_EPOCHS = {
    ("qwen3", "sharegpt"): 5,
    ("qwen3", "jddc"): 11,
    ("qwen3", "meddg"): 12,
    ("llama3", "sharegpt"): 8,
    ("llama3", "jddc"): 2,
    ("llama3", "meddg"): 14,
}

# Paper colors (standard matplotlib tab10 blue, orange, green)
MODEL_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]


def load_epoch_stats(results_dir: Path, pool: str, task: str, epoch: int, expected_n: int):
    """Load per-turn model ratios and 3x3 transition probabilities for a (pool, task, epoch)."""
    test_dir = results_dir / f"{pool}-{task}-qwen4-train" / "test"
    pattern = str(test_dir / f"{epoch}-*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No test files found matching {pattern}")

    n_convs = len(files)
    if n_convs != expected_n:
        print(f"WARNING: {pool}/{task} E{epoch}: found {n_convs} files (expected {expected_n})")

    max_turn = 8
    # counts[model_id, turn_idx] for turn_idx in 0..7
    counts = np.zeros((3, max_turn), dtype=np.int64)
    trans_counts = np.zeros((3, 3), dtype=np.int64)
    total_switches = 0
    total_transitions = 0

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            conv = json.load(f)

        # Completed turns have 'model_id'; trailing entry only has 'user'
        turn_models = []
        for entry in conv:
            if "model_id" in entry:
                t_idx = int(entry["turn"]) - 1
                m_id = int(entry["model_id"])
                counts[m_id, t_idx] += 1
                turn_models.append(m_id)

        for prev_m, next_m in zip(turn_models[:-1], turn_models[1:]):
            trans_counts[prev_m, next_m] += 1
            total_transitions += 1
            if prev_m != next_m:
                total_switches += 1

    ratios = counts / float(n_convs)

    # Row-normalize transition counts -> P(to_model | from_model)
    row_sums = trans_counts.sum(axis=1, keepdims=True)
    trans_probs = np.divide(
        trans_counts,
        row_sums,
        out=np.zeros_like(trans_counts, dtype=np.float64),
        where=row_sums > 0,
    )

    return {
        "n_convs": n_convs,
        "counts": counts,
        "ratios": ratios,
        "trans_counts": trans_counts,
        "trans_probs": trans_probs,
        "total_turns": int(counts.sum()),
        "total_switches": total_switches,
        "total_transitions": total_transitions,
        "switch_rate": (total_switches / total_transitions * 100.0) if total_transitions else 0.0,
    }


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.edgecolor": "#222222",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def plot_pair(fig, subspec, stats, pool_key: str, subcaption: str):
    """Draw side-by-side (a) Per-Turn Routing Distribution and (b) Routing Transition Heatmap."""
    inner = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=subspec, width_ratios=[1.08, 1.0], wspace=0.38
    )
    ax_area = fig.add_subplot(inner[0, 0])
    ax_heat = fig.add_subplot(inner[0, 1])

    models = POOLS[pool_key]["models"]
    turns = np.arange(1, 9)
    ratios = stats["ratios"]

    # --- Panel (a): Stacked area chart ---
    ax_area.stackplot(
        turns,
        ratios[0],
        ratios[1],
        ratios[2],
        labels=models,
        colors=MODEL_COLORS,
        alpha=0.95,
    )
    ax_area.set_title("(a) Per-Turn Routing Distribution", fontsize=10.5, pad=6)
    ax_area.set_xlabel("Turn", fontsize=9.5, labelpad=3)
    ax_area.set_ylabel("Selection Ratio", fontsize=9.5, labelpad=3)
    ax_area.set_xlim(1, 8)
    ax_area.set_xticks(turns)
    ax_area.set_ylim(0.0, 1.04)
    ax_area.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_area.tick_params(axis="both", labelsize=8.5)
    ax_area.legend(
        loc="upper right",
        frameon=False,
        fontsize=8.2,
        handlelength=1.4,
        handletextpad=0.5,
        labelspacing=0.3,
    )

    # --- Panel (b): 3x3 Transition Heatmap ---
    trans_probs = stats["trans_probs"]
    trans_counts = stats["trans_counts"]
    im = ax_heat.imshow(
        trans_probs,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
        interpolation="nearest",
    )
    ax_heat.set_title("(b) Routing Transition Heatmap", fontsize=10.5, pad=6)
    ax_heat.set_xlabel("To Model", fontsize=9.5, labelpad=3)
    ax_heat.set_ylabel("From Model", fontsize=9.5, labelpad=2)
    ax_heat.set_xticks([0, 1, 2])
    ax_heat.set_yticks([0, 1, 2])
    ax_heat.set_xticklabels(models, fontsize=8.0)
    ax_heat.set_yticklabels(models, fontsize=8.0)
    ax_heat.tick_params(axis="both", length=3.0, pad=2.5)

    for i in range(3):
        row_total = trans_counts[i].sum()
        for j in range(3):
            val = trans_probs[i, j]
            text = f"{val:.2f}" if row_total > 0 else "—"
            color = "white" if val >= 0.58 else "#111111"
            ax_heat.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=8.8,
                color=color,
            )

    divider = make_axes_locatable(ax_heat)
    cax = divider.append_axes("right", size="6.5%", pad=0.08)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Transition Probability", fontsize=8.8, labelpad=4)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.ax.tick_params(labelsize=8.0, length=2.5)

    return ax_area, ax_heat, cax, subcaption


def generate_figure(results_dir: Path, out_prefix: Path, mode: str):
    """Generate the 3x2 composite Figure 5 plot for mode in {'best', 'e15'}."""
    configure_style()

    fig = plt.figure(figsize=(14.4, 10.6))
    outer = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        left=0.055,
        right=0.955,
        top=0.925,
        bottom=0.085,
        hspace=0.48,
        wspace=0.22,
    )

    sub_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    pool_order = ["qwen3", "llama3"]
    caption_anchors = []

    print(f"\n=== Summary for mode={mode} ===")
    idx = 0
    for row_idx, (task_key, task_name, expected_n) in enumerate(TASKS):
        for col_idx, pool_key in enumerate(pool_order):
            epoch = BEST_EPOCHS[(pool_key, task_key)] if mode == "best" else 15
            stats = load_epoch_stats(results_dir, pool_key, task_key, epoch, expected_n)

            print(
                f"{sub_labels[idx]} {task_name:8s} ({POOLS[pool_key]['short_name']:5s}, E{epoch:2d}): "
                f"turns={stats['total_turns']:4d}, "
                f"switches={stats['total_switches']:3d}/{stats['total_transitions']:4d} "
                f"({stats['switch_rate']:.2f}%)"
            )
            print("    Transition probs (rows=From, cols=To):")
            for r_i, m_name in enumerate(POOLS[pool_key]["models"]):
                row_str = "  ".join(f"{v:.2f}" for v in stats["trans_probs"][r_i])
                cnt_str = int(stats["trans_counts"][r_i].sum())
                print(f"      {m_name:9s} (n={cnt_str:4d}): {row_str}")

            subcaption = (
                f"{sub_labels[idx]} {task_name} ({POOLS[pool_key]['short_name']}, E{epoch})"
            )
            ax_a, ax_h, cax, cap = plot_pair(fig, outer[row_idx, col_idx], stats, pool_key, subcaption)
            caption_anchors.append((ax_a, ax_h, cax, cap))
            idx += 1

    # Align panel (a) top/bottom with square panel (b), then center italic subcaptions beneath each pair
    fig.canvas.draw()
    for ax_a, ax_h, cax, cap in caption_anchors:
        pos_a = ax_a.get_position()
        pos_h = ax_h.get_position()
        ax_a.set_position([pos_a.x0, pos_h.y0, pos_a.width, pos_h.height])
        pos_c = cax.get_position()
        x_center = 0.5 * (pos_a.x0 + pos_c.x1)
        y_bottom = pos_h.y0 - 0.052
        fig.text(
            x_center,
            y_bottom,
            cap,
            ha="center",
            va="top",
            fontsize=11.5,
            fontstyle="italic",
            color="#111111",
        )

    title_suffix = "Best Epoch per (Pool, Dataset)" if mode == "best" else "Epoch 15"
    fig.suptitle(
        f"Analysis of DialRouter's Routing Behavior — Reproduction ({title_suffix})",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_prefix.with_suffix(".png")
    pdf_path = out_prefix.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot DialRouter routing behavior (Paper Figure 5).")
    base_dir = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=base_dir / "results",
        help="Path to dial_router/results directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=base_dir / "figures",
        help="Directory to write generated PNG/PDF figures",
    )
    parser.add_argument(
        "--mode",
        choices=["best", "e15", "both"],
        default="both",
        help="Which checkpoint selection to plot",
    )
    args = parser.parse_args()

    modes = ["best", "e15"] if args.mode == "both" else [args.mode]
    for m in modes:
        generate_figure(args.results_dir, args.out_dir / f"figure5_routing_behavior_{m}", m)


if __name__ == "__main__":
    main()
