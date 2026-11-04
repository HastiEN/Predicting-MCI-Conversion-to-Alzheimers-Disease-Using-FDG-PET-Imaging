"""Create a slide-ready diagram of the model's depth-only attention."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PET_PATH = ROOT / "data" / "preprocessed" / "whole" / "027_S_4729.npy"
OUTPUT = ROOT / "outputs" / "figures" / "depth_attention_axis.png"

DEPTH = 96
CENTERS = np.asarray([16, 32, 48, 64, 80], dtype=np.float32)
SIGMA = 15.0
PEAK_FACTOR = 1.5
BACKGROUND = "#FBFFFE"
COLORS = ["#0066FF", "#00A878", "#8A2BE2", "#E63946", "#111827"]


def attention_profiles():
    depth = np.arange(DEPTH, dtype=np.float32)
    basis = np.exp(-0.5 * ((depth[None, :] - CENTERS[:, None]) / SIGMA) ** 2)
    mixture = basis.mean(axis=0)
    mixture = mixture / max(float(mixture.mean()), 1e-6)
    attention = 1.0 + (PEAK_FACTOR - 1.0) * (mixture - 1.0)
    return depth, basis, np.maximum(attention, 1e-3)


def main():
    volume = np.load(PET_PATH, mmap_mode="r")
    if tuple(volume.shape) != (96, 160, 160):
        raise ValueError(f"Expected (96, 160, 160), got {volume.shape}")
    depth, basis, attention = attention_profiles()

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "font.size": 12,
        }
    )
    fig = plt.figure(figsize=(16, 9), facecolor=BACKGROUND)
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[0.16, 0.84],
        left=0.055,
        right=0.965,
        top=0.95,
        bottom=0.19,
        wspace=0.24,
    )

    title = fig.add_subplot(grid[0, :])
    title.axis("off")
    title.text(
        0.5,
        0.72,
        "Depth-only attention in the V8 FDG-PET CNN",
        ha="center",
        va="center",
        fontsize=25,
        weight="bold",
    )
    title.text(
        0.5,
        0.20,
        "Input: (B, C, D, H, W) = (batch, 1, 96, 160, 160)  |  "
        "D: inferior-superior  |  H: anterior-posterior  |  W: left-right",
        ha="center",
        va="center",
        fontsize=14,
        color="#334155",
    )

    pet_grid = grid[1, 0].subgridspec(1, 3, wspace=0.08)
    sagittal = np.asarray(volume[:, :, volume.shape[2] // 2])  # D x H
    coronal = np.asarray(volume[:, volume.shape[1] // 2, :])   # D x W
    axial = np.asarray(volume[volume.shape[0] // 2, :, :])     # H x W
    pet_views = [
        (sagittal, "Sagittal  (D × H)", "H = 160", "D = 96"),
        (coronal, "Coronal  (D × W)", "W = 160", "D = 96"),
        (axial, "Axial  (H × W)", "W = 160", "H = 160"),
    ]
    pet_axes = []
    for view, view_name, x_label, y_label in pet_views:
        ax = fig.add_subplot(pet_grid[0, len(pet_axes)])
        ax.imshow(
            view,
            cmap="inferno",
            origin="lower",
            vmin=0.0,
            vmax=1.5885,
            interpolation="bilinear",
            aspect="auto",
        )
        ax.set_title(view_name, fontsize=11.5, pad=7, weight="bold")
        ax.set_xlabel(x_label, fontsize=10.5, weight="bold", labelpad=6)
        ax.set_ylabel(y_label, fontsize=10.5, weight="bold", labelpad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(1.2)
        pet_axes.append(ax)

    pet_axes[1].text(
        0.5,
        1.045,
        "A. PET tensor dimensions",
        transform=pet_axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=16,
    )

    profile_ax = fig.add_subplot(grid[1, 1])
    for center, profile, color in zip(CENTERS, basis, COLORS):
        profile_ax.plot(depth, profile, color=color, lw=1.5, alpha=0.72, label=f"Center {int(center)}")
    profile_ax.plot(depth, attention, color="#111827", lw=3.2, label="Initial combined factor a(d)")
    profile_ax.axhline(1.0, color="#64748B", lw=1.0, ls="--")
    profile_ax.set(
        title="B. Gaussian depth profiles",
        xlabel="Depth index d",
        ylabel="Relative weight",
        xlim=(0, DEPTH - 1),
    )
    profile_ax.grid(alpha=0.18)
    profile_ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    profile_ax.text(
        0.03,
        0.03,
        "The five mixture weights are learned.\nThey are initialized equally.",
        transform=profile_ax.transAxes,
        fontsize=11,
        va="bottom",
        bbox={"boxstyle": "round,pad=0.35", "fc": BACKGROUND, "ec": "#94A3B8"},
    )

    map_ax = fig.add_subplot(grid[1, 2])
    attention_map = np.repeat(attention[:, None], 160, axis=1)
    shown = map_ax.imshow(
        attention_map,
        cmap="viridis",
        origin="lower",
        aspect="auto",
        extent=(0, 159, 0, DEPTH - 1),
        interpolation="bilinear",
    )
    map_ax.set(
        title="C. Same factor across each axial slice",
        xlabel="Every location in the H × W plane receives the same a(d)",
        ylabel="Depth index d",
    )
    bar = fig.colorbar(shown, ax=map_ax, fraction=0.045, pad=0.03)
    bar.set_label("Attention multiplier a(d)")
    map_ax.text(
        0.5,
        0.035,
        "No separate H–W location is selected",
        transform=map_ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=11.5,
        weight="bold",
        color="#111827",
        bbox={"boxstyle": "round,pad=0.3", "fc": BACKGROUND, "ec": "#94A3B8", "alpha": 0.92},
    )

    fig.text(
        0.5,
        0.045,
        "Operation:  X′[b,c,d,h,w] = X[b,c,d,h,w] × a(d)    |    Applied before the first 3D convolution    |    Not Grad-CAM",
        ha="center",
        va="center",
        fontsize=13.5,
        weight="bold",
        color="#111827",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, facecolor=BACKGROUND)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
