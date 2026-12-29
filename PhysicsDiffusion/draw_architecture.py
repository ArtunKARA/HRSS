"""Generate the architectural diagram for DGOT-Phys and the cycle-grouped
HRSS anomaly detection pipeline.

Outputs under `PhysicsDiffusion/figures/`:
  - `dgot_phys_architecture.png` (300 DPI)
  - `dgot_phys_architecture.svg` (vector)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"

PALETTE = {
    "bg": "#FFFFFF",
    "navy": "#1E3A5F",
    "navy_dark": "#0F2744",
    "navy_soft": "#F4F7FB",
    "blue": "#2563EB",
    "blue_soft": "#EFF6FF",
    "blue_border": "#93C5FD",
    "teal": "#0F766E",
    "teal_dark": "#115E59",
    "teal_soft": "#F0FDFA",
    "teal_chip": "#CCFBF1",
    "emerald": "#059669",
    "emerald_soft": "#ECFDF5",
    "amber": "#B45309",
    "amber_soft": "#FFFBEB",
    "amber_tint": "#FFFBF5",
    "amber_pill": "#FEF3C7",
    "slate": "#334155",
    "slate_mid": "#475569",
    "slate_light": "#64748B",
    "slate_soft": "#F1F5F9",
    "slate_border": "#CBD5E1",
    "white": "#FFFFFF",
}

LABELS: Dict[str, object] = {
    "title": "Proposed DGOT-Phys Framework: Differentiable Physics-Informed Diffusion for HRSS Anomaly Detection",
    "subtitle": "Cycle-Grouped Data Isolation · In-Training PhysicsSensorLoss (Zero Post-Hoc Copying) · Multi-Seed Downstream Evaluation",
    "s1_hdr": "STAGE 1 · Cycle-Grouped Data Preparation",
    "b1a_title": "18-Channel HRSS Sensor Data",
    "b1a_l1": "6 Drives × [Position (Weg), Power, Voltage]",
    "b1a_l2": "BLO · BHL · BHR · BRU · HR · HL",
    "b1a_l3": "HR–HL form a coupled 6-channel vertical rail",
    "b1b_title": "Integer Sanitization & Isolation",
    "b1b_body": "• Round all 18 channels via np.rint\n• Exclude timestamps and future observations\n• No normal-file donor rows in training/generation",
    "b1c_title": "5-Fold Cycle-Grouped Split (GroupKFold)",
    "b1c_sub": "Standard (106 cycles) · Optimized (111 cycles) — Disjoint",
    "split_tr": "Train (3/5)  ·  Generators + PhysicsLoss + Classifiers",
    "split_va": "Val (1/5)  ·  Validation F1 Threshold Selection",
    "split_te": "Test (1/5)  ·  Held-Out Transport Cycle Evaluation",
    "s2_hdr": "STAGE 2 · Proposed Method: DGOT-Phys (Train Fold Only)",
    "b2a_title": "DGOT Backbone (4-Step Diffusion-GAN)",
    "b2a_body": "• Conditional U-Net Generator $G(x_t, t, y)$\n• Time-Conditioned Discriminator $D$\n• 4-step reverse rollout in unit space $[-1, 1]$\n• Adversarial loss $\\mathcal{L}_{\\mathrm{adv}}$ (1,280 updates)",
    "b2b_title": "Dual-View Positive Pass (phys_mode = \"both\")",
    "b2b_p1": "Single-Step Clean Estimate:  $\\hat{x}_0^{(1)}$",
    "b2b_p2": "4-Step Reverse Rollout:  $\\hat{x}_0^{(4)}$",
    "b2b_foot": "$0.5\\,\\mathcal{L}_{\\mathrm{phys}}(\\hat{x}_0^{(1)}) + 0.5\\,\\mathcal{L}_{\\mathrm{phys}}(\\hat{x}_0^{(4)})$",
    "inv_lbl": "inv. scale → physical space",
    "b2c_hdr": "Differentiable PhysicsSensorLoss ($\\mathcal{L}_{\\mathrm{phys}}$)  —  Fitted on Train Fold Only",
    "c1_t": "1. $\\mathcal{L}_{\\mathrm{corr}}$  ($w = 1.00$)",
    "c1_b": "18×18 Positive Corr.\n& Moment Regularizer",
    "c2_t": "2. $\\mathcal{L}_{\\mathrm{pv}}$  ($w = 0.50$)",
    "c2_b": "Per-Drive Poly-2 Ridge\n(Pos–Power–Voltage)",
    "c3_t": "3. $\\mathcal{L}_{\\mathrm{rail}}$  ($w = 0.50$)",
    "c3_b": "6-Ch HR–HL Coupling\n& Position Sync Penalty",
    "c4_t": "4. $\\mathcal{L}_{\\mathrm{pair}}$  ($w = 1.00,\\,\\tau = 0.025$)",
    "c4_b": "Gibbs Soft Nearest (P, V) Manifold Distance",
    "c5_t": "5. $\\mathcal{L}_{\\mathrm{bound}}$  ($w = 0.25$)",
    "c5_b": "Soft Training-Range Support Bounds [lo, hi]",
    "b2d_t": "Joint Generator Objective",
    "b2d_eq": "$\\mathcal{L}_G^{\\mathrm{Phys}} = \\mathcal{L}_G^{\\mathrm{DGOT}} + \\lambda_{\\mathrm{phys}}\\,\\mathcal{L}_{\\mathrm{phys}}$  ($\\lambda = 0.50$)",
    "b2d_sub": "3 Independent Seeds × 10 Group Folds · Direct $\\nabla_\\theta$ update to $G$",
    "b2e_t": "3-Seed Synthetic Fidelity (vs. Baseline DGOT)",
    "b2e_l1": "Corr MAE −71.3%  ·  HR–HL −79.0%  ·  P–V Res −69.1%",
    "b2e_l2": "100% Unique  ·  0% Exact Pos Copies  (SMOTE: 51.96% copies)",
    "b2f_txt": "Architecture Extension: Same train-fold PhysicsSensorLoss integrates with TabDDPM-Q-Phys (4,096 updates) via DifferentiableQuantileInverse,\nreducing 3-seed downstream F1 standard deviation (0.98 → 0.09 pp Standard; 1.15 → 0.46 pp Optimized).",
    "s3_hdr": "STAGE 3 · Downstream Evaluation",
    "b3a_title": "Equalized Train & Tree Classifiers",
    "b3a_l1": "Real Train + Integer Synthetic Positives (50/50)",
    "b3a_pills": ("RF (100)", "XGBoost", "LightGBM"),
    "b3a_l2": "360 downstream evaluations (4 models × 3 seeds × 10 folds × 3 clfs)",
    "b3b_title": "Validation-Only Thresholding",
    "b3b_badge": "Zero Test Access During Threshold Selection",
    "b3b_body": "• Select $\\tau_{\\mathrm{val}} = \\arg\\max_\\tau\\,\\mathrm{F1}(\\text{val})$\n• Preserve native imbalanced validation distribution\n• Freeze model weights and threshold before test\n• Consistent protocol across all augmentation baselines",
    "b3c_title": "Held-Out Test & Cycle Bootstrap",
    "b3c_eq": "Evaluation on Unseen Transport Cycles",
    "b3c_body": "• Optimized F1 exceeds SMOTE by +1.09 to +2.39 pp\n• 95% paired cycle bootstrap CIs > 0 (5,000 resamples)\n• Standard DGOT-Phys F1: 41.99 ± 0.17%\n• Synthetic quality audited on 10 folds × 3 seeds",
    "arrow_syn": "Synthetic\nPositives",
    "bus_tr": "Train Fold Only",
    "bus_va": "Validation Fold Bus  (excluded from generator and PhysicsSensorLoss fitting; used for threshold selection only)",
    "bus_te": "Held-Out Test Fold Bus  (unseen transport cycles evaluated once with frozen classifiers and thresholds)",
}


def add_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 1.2,
    ls: str = "-",
    pad: float = 0.0,
    rounding: float = 0.7,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_header_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    hdr_h: float,
    title: str,
    *,
    fc: str,
    ec: str,
    hdr_fc: str,
    hdr_tc: str = "#FFFFFF",
    lw: float = 1.3,
    ls: str = "-",
    title_fs: float = 9.2,
    zorder: int = 2,
) -> None:
    add_box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=ls, rounding=0.7, zorder=zorder)
    add_box(
        ax,
        x + 0.12,
        y + h - hdr_h,
        w - 0.24,
        hdr_h - 0.08,
        fc=hdr_fc,
        ec="none",
        lw=0.0,
        rounding=0.55,
        zorder=zorder + 1,
    )
    ax.text(
        x + w / 2.0,
        y + h - hdr_h / 2.0 - 0.02,
        title,
        ha="center",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=hdr_tc,
        zorder=zorder + 2,
    )


def add_arrow(
    ax,
    start: tuple,
    end: tuple,
    *,
    color: str = "#1E3A5F",
    lw: float = 1.6,
    ls: str = "-",
    rad: float = 0.0,
    mutation: float = 12.0,
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=mutation,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def render_diagram(out_files: Sequence[Path]) -> None:
    T = LABELS
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig, ax = plt.subplots(figsize=(17.0, 9.0), dpi=300)
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    ax.text(50.0, 56.2, str(T["title"]), ha="center", va="center", fontsize=13.3, fontweight="bold", color=PALETTE["navy_dark"])
    ax.text(50.0, 53.8, str(T["subtitle"]), ha="center", va="center", fontsize=8.85, color=PALETTE["slate_mid"])
    ax.plot([1.2, 98.8], [52.4, 52.4], color=PALETTE["slate_border"], linewidth=0.9)

    # Stage 1: Cycle-grouped data preparation
    add_header_box(ax, 1.2, 6.2, 22.8, 45.0, 3.2, str(T["s1_hdr"]), fc=PALETTE["navy_soft"], ec=PALETTE["navy"], hdr_fc=PALETTE["navy"], lw=1.4, title_fs=9.3)

    add_box(ax, 2.1, 36.8, 21.0, 10.2, fc=PALETTE["white"], ec=PALETTE["blue_border"], lw=1.1, rounding=0.6, zorder=3)
    ax.text(12.6, 45.35, str(T["b1a_title"]), ha="center", va="center", fontsize=8.6, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)
    ax.text(12.6, 42.8, str(T["b1a_l1"]), ha="center", va="center", fontsize=7.6, color=PALETTE["slate"], zorder=4)
    ax.text(12.6, 40.5, str(T["b1a_l2"]), ha="center", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["blue"], zorder=4)
    ax.text(12.6, 38.3, str(T["b1a_l3"]), ha="center", va="center", fontsize=7.25, style="italic", color=PALETTE["slate_mid"], zorder=4)
    add_arrow(ax, (12.6, 36.8), (12.6, 34.9), color=PALETTE["navy"], lw=1.5)

    add_box(ax, 2.1, 24.7, 21.0, 10.2, fc=PALETTE["white"], ec=PALETTE["blue_border"], lw=1.1, rounding=0.6, zorder=3)
    ax.text(12.6, 33.3, str(T["b1b_title"]), ha="center", va="center", fontsize=8.6, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)
    ax.text(2.9, 28.6, str(T["b1b_body"]), ha="left", va="center", fontsize=7.45, color=PALETTE["slate"], linespacing=1.42, zorder=4)
    add_arrow(ax, (12.6, 24.7), (12.6, 22.9), color=PALETTE["navy"], lw=1.5)

    add_box(ax, 2.1, 7.4, 21.0, 15.5, fc=PALETTE["white"], ec=PALETTE["navy"], lw=1.2, rounding=0.6, zorder=3)
    ax.text(12.6, 21.55, str(T["b1c_title"]), ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)
    ax.text(12.6, 19.85, str(T["b1c_sub"]), ha="center", va="center", fontsize=6.95, color=PALETTE["slate_mid"], zorder=4)

    add_box(ax, 2.9, 16.0, 19.4, 3.0, fc=PALETTE["emerald_soft"], ec=PALETTE["emerald"], lw=1.1, rounding=0.45, zorder=4)
    ax.text(12.6, 17.5, str(T["split_tr"]), ha="center", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["teal_dark"], zorder=5)

    add_box(ax, 2.9, 12.1, 19.4, 3.0, fc=PALETTE["amber_pill"], ec=PALETTE["amber"], lw=1.1, rounding=0.45, zorder=4)
    ax.text(12.6, 13.6, str(T["split_va"]), ha="center", va="center", fontsize=7.2, fontweight="bold", color="#78350F", zorder=5)

    add_box(ax, 2.9, 8.2, 19.4, 3.0, fc=PALETTE["slate_soft"], ec=PALETTE["slate_mid"], lw=1.1, rounding=0.45, zorder=4)
    ax.text(12.6, 9.7, str(T["split_te"]), ha="center", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["slate"], zorder=5)

    # Stage 2: DGOT-Phys generator and PhysicsSensorLoss
    add_header_box(ax, 27.4, 6.2, 43.8, 45.0, 3.2, str(T["s2_hdr"]), fc=PALETTE["teal_soft"], ec=PALETTE["teal"], hdr_fc=PALETTE["teal"], lw=1.7, title_fs=9.5)

    add_box(ax, 29.6, 36.2, 19.3, 10.8, fc=PALETTE["white"], ec=PALETTE["teal"], lw=1.2, rounding=0.6, zorder=3)
    ax.text(39.25, 45.4, str(T["b2a_title"]), ha="center", va="center", fontsize=8.45, fontweight="bold", color=PALETTE["teal_dark"], zorder=4)
    ax.text(30.4, 40.3, str(T["b2a_body"]), ha="left", va="center", fontsize=7.45, color=PALETTE["slate"], linespacing=1.42, zorder=4)

    add_arrow(ax, (48.9, 41.6), (51.1, 41.6), color=PALETTE["teal_dark"], lw=1.7)

    add_box(ax, 51.1, 36.2, 19.0, 10.8, fc=PALETTE["white"], ec=PALETTE["teal"], lw=1.2, rounding=0.6, zorder=3)
    ax.text(60.6, 45.4, str(T["b2b_title"]), ha="center", va="center", fontsize=8.35, fontweight="bold", color=PALETTE["teal_dark"], zorder=4)
    add_box(ax, 52.0, 41.5, 17.2, 2.55, fc=PALETTE["teal_chip"], ec=PALETTE["teal"], lw=0.8, rounding=0.4, zorder=4)
    ax.text(60.6, 42.78, str(T["b2b_p1"]), ha="center", va="center", fontsize=7.5, color=PALETTE["navy_dark"], zorder=5)
    add_box(ax, 52.0, 38.45, 17.2, 2.55, fc=PALETTE["teal_chip"], ec=PALETTE["teal"], lw=0.8, rounding=0.4, zorder=4)
    ax.text(60.6, 39.72, str(T["b2b_p2"]), ha="center", va="center", fontsize=7.5, color=PALETTE["navy_dark"], zorder=5)
    ax.text(60.6, 37.2, str(T["b2b_foot"]), ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["teal_dark"], zorder=5)

    add_arrow(ax, (60.6, 36.2), (60.6, 33.8), color=PALETTE["teal_dark"], lw=1.7)
    ax.text(61.3, 35.0, str(T["inv_lbl"]), ha="left", va="center", fontsize=7.1, style="italic", color=PALETTE["teal_dark"], zorder=6)

    add_box(ax, 29.6, 20.6, 40.5, 13.2, fc=PALETTE["white"], ec=PALETTE["teal_dark"], lw=1.5, rounding=0.6, zorder=3)
    add_box(ax, 29.75, 31.35, 40.2, 2.35, fc="#0D9488", ec="none", lw=0.0, rounding=0.45, zorder=4)
    ax.text(49.85, 32.52, str(T["b2c_hdr"]), ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["white"], zorder=5)

    top_chips = [
        (30.4, 26.2, 12.4, 4.5, str(T["c1_t"]), str(T["c1_b"])),
        (43.65, 26.2, 12.4, 4.5, str(T["c2_t"]), str(T["c2_b"])),
        (56.9, 26.2, 12.4, 4.5, str(T["c3_t"]), str(T["c3_b"])),
    ]
    bot_chips = [
        (30.4, 21.3, 19.0, 4.2, str(T["c4_t"]), str(T["c4_b"])),
        (50.3, 21.3, 19.0, 4.2, str(T["c5_t"]), str(T["c5_b"])),
    ]
    for cx, cy, cw, ch, ct, cb in top_chips:
        add_box(ax, cx, cy, cw, ch, fc=PALETTE["teal_soft"], ec=PALETTE["teal"], lw=0.95, rounding=0.45, zorder=4)
        ax.text(cx + cw / 2.0, cy + ch - 1.15, ct, ha="center", va="center", fontsize=7.55, fontweight="bold", color=PALETTE["teal_dark"], zorder=5)
        ax.text(cx + cw / 2.0, cy + 1.55, cb, ha="center", va="center", fontsize=6.95, color=PALETTE["slate"], linespacing=1.22, zorder=5)
    for cx, cy, cw, ch, ct, cb in bot_chips:
        add_box(ax, cx, cy, cw, ch, fc=PALETTE["teal_soft"], ec=PALETTE["teal"], lw=0.95, rounding=0.45, zorder=4)
        ax.text(cx + cw / 2.0, cy + ch - 1.1, ct, ha="center", va="center", fontsize=7.55, fontweight="bold", color=PALETTE["teal_dark"], zorder=5)
        ax.text(cx + cw / 2.0, cy + 1.45, cb, ha="center", va="center", fontsize=7.0, color=PALETTE["slate"], zorder=5)

    add_arrow(ax, (41.2, 20.6), (41.2, 18.8), color=PALETTE["teal_dark"], lw=1.7)
    ax.text(42.0, 19.7, "$\\mathcal{L}_{\\mathrm{phys}}$", ha="left", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["teal_dark"], zorder=6)

    ax.plot([29.6, 28.55, 28.55], [41.6, 41.6, 15.2], color=PALETTE["navy"], linewidth=1.35, linestyle="--", zorder=5)
    add_arrow(ax, (28.55, 15.2), (29.6, 15.2), color=PALETTE["navy"], lw=1.35, ls="--", mutation=10.0)
    ax.text(
        28.55, 27.6, "$\\mathcal{L}_G^{\\mathrm{DGOT}}$", ha="center", va="center", fontsize=7.1, fontweight="bold", color=PALETTE["navy"], rotation=90,
        bbox=dict(boxstyle="round,pad=0.15", facecolor=PALETTE["teal_soft"], edgecolor="none"),
        zorder=6,
    )

    add_box(ax, 29.6, 11.7, 19.8, 7.1, fc=PALETTE["blue_soft"], ec=PALETTE["blue"], lw=1.35, rounding=0.55, zorder=3)
    ax.text(39.5, 17.55, str(T["b2d_t"]), ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)
    ax.text(39.5, 15.1, str(T["b2d_eq"]), ha="center", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["blue"], zorder=4)
    ax.text(39.5, 12.85, str(T["b2d_sub"]), ha="center", va="center", fontsize=6.9, color=PALETTE["slate"], zorder=4)

    add_box(ax, 50.5, 11.7, 19.6, 7.1, fc=PALETTE["emerald_soft"], ec=PALETTE["emerald"], lw=1.35, rounding=0.55, zorder=3)
    ax.text(60.3, 17.55, str(T["b2e_t"]), ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["teal_dark"], zorder=4)
    ax.text(60.3, 15.15, str(T["b2e_l1"]), ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)
    ax.text(60.3, 12.95, str(T["b2e_l2"]), ha="center", va="center", fontsize=7.1, color=PALETTE["slate"], zorder=4)

    add_box(ax, 29.6, 7.2, 40.5, 3.65, fc=PALETTE["white"], ec=PALETTE["teal"], lw=1.0, ls="--", rounding=0.45, zorder=3)
    ax.text(49.85, 9.02, str(T["b2f_txt"]), ha="center", va="center", fontsize=6.9, color=PALETTE["slate"], linespacing=1.32, zorder=4)

    # Stage 3: Downstream evaluation
    add_header_box(ax, 75.8, 6.2, 23.0, 45.0, 3.2, str(T["s3_hdr"]), fc=PALETTE["amber_tint"], ec=PALETTE["amber"], hdr_fc=PALETTE["amber"], lw=1.4, title_fs=9.3)

    add_box(ax, 76.7, 36.2, 21.2, 10.8, fc=PALETTE["white"], ec=PALETTE["amber"], lw=1.1, rounding=0.6, zorder=3)
    ax.text(87.3, 45.45, str(T["b3a_title"]), ha="center", va="center", fontsize=8.45, fontweight="bold", color="#78350F", zorder=4)
    ax.text(87.3, 43.1, str(T["b3a_l1"]), ha="center", va="center", fontsize=7.35, color=PALETTE["slate"], zorder=4)
    pills = T["b3a_pills"]
    for idx, p_lbl in enumerate(pills):  # type: ignore[arg-type]
        px = 77.5 + idx * 6.65
        add_box(ax, px, 39.55, 6.1, 2.25, fc=PALETTE["blue_soft"], ec=PALETTE["blue"], lw=0.9, rounding=0.35, zorder=4)
        ax.text(px + 3.05, 40.68, p_lbl, ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["navy_dark"], zorder=5)
    ax.text(87.3, 37.65, str(T["b3a_l2"]), ha="center", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["teal_dark"], zorder=4)
    add_arrow(ax, (87.3, 36.2), (87.3, 34.4), color=PALETTE["amber"], lw=1.5)

    add_box(ax, 76.7, 21.0, 21.2, 13.4, fc=PALETTE["white"], ec=PALETTE["amber"], lw=1.25, rounding=0.6, zorder=3)
    ax.text(87.3, 32.95, str(T["b3b_title"]), ha="center", va="center", fontsize=8.45, fontweight="bold", color="#78350F", zorder=4)
    add_box(ax, 77.5, 29.85, 19.6, 2.0, fc=PALETTE["amber_pill"], ec=PALETTE["amber"], lw=0.85, rounding=0.35, zorder=4)
    ax.text(87.3, 30.85, str(T["b3b_badge"]), ha="center", va="center", fontsize=7.05, fontweight="bold", color="#78350F", zorder=5)
    ax.text(77.4, 25.3, str(T["b3b_body"]), ha="left", va="center", fontsize=7.15, color=PALETTE["slate"], linespacing=1.42, zorder=4)
    add_arrow(ax, (87.3, 21.0), (87.3, 19.2), color=PALETTE["amber"], lw=1.5)

    add_box(ax, 76.7, 7.4, 21.2, 11.8, fc=PALETTE["emerald_soft"], ec=PALETTE["emerald"], lw=1.35, rounding=0.6, zorder=3)
    ax.text(87.3, 17.75, str(T["b3c_title"]), ha="center", va="center", fontsize=8.45, fontweight="bold", color=PALETTE["teal_dark"], zorder=4)
    add_box(ax, 77.6, 14.95, 19.4, 1.95, fc=PALETTE["white"], ec=PALETTE["emerald"], lw=0.85, rounding=0.35, zorder=4)
    ax.text(87.3, 15.92, str(T["b3c_eq"]), ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["navy_dark"], zorder=5)
    ax.text(77.4, 11.0, str(T["b3c_body"]), ha="left", va="center", fontsize=7.05, color=PALETTE["slate"], linespacing=1.40, zorder=4)

    # Inter-stage routing buses
    ax.plot([22.3, 25.7, 25.7], [17.5, 17.5, 41.6], color=PALETTE["emerald"], linewidth=1.9, zorder=5)
    add_arrow(ax, (25.7, 41.6), (29.6, 41.6), color=PALETTE["emerald"], lw=1.9)
    ax.text(
        25.7, 29.6, str(T["bus_tr"]), ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["teal_dark"], rotation=90,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["emerald_soft"], edgecolor=PALETTE["emerald"], linewidth=0.9),
        zorder=7,
    )

    add_arrow(ax, (70.1, 41.6), (76.7, 41.6), color=PALETTE["teal_dark"], lw=2.0)
    ax.text(
        73.45, 44.3, str(T["arrow_syn"]), ha="center", va="center", fontsize=7.4, fontweight="bold", color=PALETTE["teal_dark"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PALETTE["teal_chip"], edgecolor=PALETTE["teal"], linewidth=0.9),
        zorder=7,
    )

    ax.plot([22.3, 25.7, 25.7, 73.5, 73.5], [13.6, 13.6, 4.1, 4.1, 27.6], color=PALETTE["amber"], linewidth=1.6, linestyle="--", zorder=5)
    add_arrow(ax, (73.5, 27.6), (76.7, 27.6), color=PALETTE["amber"], lw=1.6, ls="--")
    ax.text(
        49.6, 4.1, f"  {T['bus_va']}  ", ha="center", va="center", fontsize=7.25, fontweight="bold", color="#78350F",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["amber_pill"], edgecolor=PALETTE["amber"], linewidth=0.9),
        zorder=7,
    )

    ax.plot([12.6, 12.6, 87.3], [8.2, 1.5, 1.5], color=PALETTE["slate_mid"], linewidth=1.6, linestyle=":", zorder=5)
    add_arrow(ax, (87.3, 1.5), (87.3, 7.4), color=PALETTE["slate_mid"], lw=1.6, ls=":")
    ax.text(
        49.6, 1.5, f"  {T['bus_te']}  ", ha="center", va="center", fontsize=7.25, fontweight="bold", color=PALETTE["slate"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["slate_soft"], edgecolor=PALETTE["slate_mid"], linewidth=0.9),
        zorder=7,
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    for out_path in out_files:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dpi = 300 if out_path.suffix.lower() == ".png" else None
        fig.savefig(out_path, dpi=dpi, facecolor=PALETTE["bg"], bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the DGOT-Phys architecture diagram.")
    parser.add_argument("--out-dir", type=Path, default=FIG_DIR, help="Output directory for figures.")
    parser.add_argument("--include-pdf", action="store_true", help="Also write a vector PDF copy.")
    args = parser.parse_args()

    out_files = [
        args.out_dir / "dgot_phys_architecture.png",
        args.out_dir / "dgot_phys_architecture.svg",
    ]
    if args.include_pdf:
        out_files.append(args.out_dir / "dgot_phys_architecture.pdf")

    render_diagram(out_files)
    for p in out_files:
        assert p.exists() and p.stat().st_size > 1000, f"Missing or empty output: {p}"
        print(f"OK {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
