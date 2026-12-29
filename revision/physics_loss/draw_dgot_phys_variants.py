"""Generate 4 clean, low-text, publication-grade (IEEE/Elsevier) architectural
diagram variants for DGOT-Phys and the leakage-free HRSS pipeline.

Designed specifically to replace dense "graphical abstract" layouts with
immediately scannable visual architecture diagrams:
  - V1: DGOT-Phys Core Architecture (Horizontal, pure proposed method)
  - V2: DGOT-Phys Core Modular (Minimalist white cards + TabDDPM-Q-Phys plug-in)
  - V3: Full 3-Stage Pipeline (Minimal horizontal redesign)
  - V4: Full Leakage-Free Pipeline (3-Swimlane Train / Val / Test separation)

Outputs:
  revision/physics_loss/figures/variants/V{1..4}_*.{png,pdf,svg}
  C:\\Users\\CODEIDENT1\\Downloads\\DGOT_Phys_Varyantlar\\V{1..4}_*.{png,pdf}
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
VAR_DIR = HERE / "figures" / "variants"
DL_DIR = Path(r"C:\Users\CODEIDENT1\Downloads\DGOT_Phys_Varyantlar")

# Refined, restrained academic color palette (IEEE / Elsevier / Nature style)
C = {
    "bg": "#FFFFFF",
    "ink": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "light_gray": "#F8FAFC",
    "soft_gray": "#F1F5F9",
    "navy": "#1B365D",
    "navy_soft": "#EEF2F7",
    "blue": "#2563EB",
    "blue_soft": "#EFF6FF",
    "blue_line": "#93C5FD",
    "teal": "#0D7377",
    "teal_dark": "#0A5255",
    "teal_soft": "#F0FDFA",
    "teal_chip": "#CCFBF1",
    "emerald": "#059669",
    "emerald_soft": "#ECFDF5",
    "amber": "#B45309",
    "amber_soft": "#FFFBEB",
    "amber_line": "#FCD34D",
    "coral": "#C0392B",
    "coral_soft": "#FEF2F2",
    "white": "#FFFFFF",
}


def setup_rc() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"


def rbox(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = C["white"],
    ec: str = C["border"],
    lw: float = 1.25,
    ls: str = "-",
    r: float = 0.8,
    zorder: int = 2,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def accent_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    accent: str,
    fc: str = C["white"],
    ec: str | None = None,
    lw: float = 1.2,
    r: float = 0.75,
    bar_w: float = 0.55,
    zorder: int = 2,
) -> None:
    """Clean white card with a crisp left accent bar (modern Nature/Elsevier style)."""
    rbox(ax, x, y, w, h, fc=fc, ec=ec or accent, lw=lw, r=r, zorder=zorder)
    rbox(ax, x + 0.12, y + 0.18, bar_w, h - 0.36, fc=accent, ec="none", lw=0, r=0.25, zorder=zorder + 1)


def arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = C["navy"],
    lw: float = 1.6,
    ls: str = "-",
    rad: float = 0.0,
    ms: float = 12.5,
    zorder: int = 6,
) -> None:
    a = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(a)


def draw_unet_icon(ax, cx: float, cy: float, w: float = 7.2, h: float = 3.2, color: str = C["navy"], zorder: int = 5) -> None:
    """Minimalist 5-bar U-Net silhouette icon."""
    heights = [1.0, 0.68, 0.42, 0.68, 1.0]
    n = len(heights)
    bar_w = w / (n * 1.55)
    gap = (w - n * bar_w) / (n - 1)
    x0 = cx - w / 2.0
    for i, frac in enumerate(heights):
        bh = h * frac
        bx = x0 + i * (bar_w + gap)
        by = cy - bh / 2.0
        fc = C["blue_soft"] if i == 2 else C["navy_soft"]
        rbox(ax, bx, by, bar_w, bh, fc=fc, ec=color, lw=0.95, r=0.18, zorder=zorder)
    # Skip connection arc at top
    ax.annotate(
        "",
        xy=(x0 + (n - 1) * (bar_w + gap) + bar_w / 2, cy + h / 2 + 0.12),
        xytext=(x0 + bar_w / 2, cy + h / 2 + 0.12),
        arrowprops=dict(arrowstyle="-|>", lw=0.85, color=C["blue"], connectionstyle="arc3,rad=-0.28", mutation_scale=7),
        zorder=zorder + 1,
    )


def save_fig(fig, stem: str) -> list[Path]:
    VAR_DIR.mkdir(parents=True, exist_ok=True)
    DL_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in (".png", ".pdf", ".svg"):
        p = VAR_DIR / f"{stem}{ext}"
        dpi = 300 if ext == ".png" else None
        fig.savefig(p, dpi=dpi, facecolor=C["bg"], bbox_inches="tight", pad_inches=0.14)
        saved.append(p)
    shutil.copy2(VAR_DIR / f"{stem}.png", DL_DIR / f"{stem}.png")
    shutil.copy2(VAR_DIR / f"{stem}.pdf", DL_DIR / f"{stem}.pdf")
    plt.close(fig)
    return saved


# =============================================================================
# VARIANT 1: DGOT-Phys Core Architecture (Horizontal, Pure Proposed Method)
# =============================================================================
def draw_v1_core_horizontal() -> list[Path]:
    setup_rc()
    fig, ax = plt.subplots(figsize=(13.6, 5.8), dpi=300)
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    # Clean single-line title
    ax.text(
        50, 42.3,
        "DGOT-Phys: Differentiable Physics-Informed Diffusion Architecture",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color=C["ink"],
    )

    # --- Left Inputs ---
    rbox(ax, 1.5, 25.0, 12.2, 7.6, fc=C["blue_soft"], ec=C["blue"], lw=1.4, r=0.8, zorder=3)
    ax.text(7.6, 29.9, "Train Fold", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C["navy"], zorder=4)
    ax.text(7.6, 27.2, "$(x,\\, y)$ · 18-ch", ha="center", va="center", fontsize=8.3, color=C["slate"], zorder=4)

    rbox(ax, 16.4, 26.2, 8.8, 5.2, fc=C["light_gray"], ec=C["slate"], lw=1.2, r=0.7, zorder=3)
    ax.text(20.8, 29.7, "Forward $q$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(20.8, 27.6, "$x_t,\\, t$", ha="center", va="center", fontsize=8.2, color=C["slate"], zorder=4)

    arrow(ax, (13.7, 28.8), (16.4, 28.8), color=C["navy"], lw=1.5)
    arrow(ax, (25.2, 28.8), (28.2, 28.8), color=C["navy"], lw=1.6)

    rbox(ax, 16.4, 17.8, 8.8, 5.2, fc=C["light_gray"], ec=C["slate"], lw=1.2, r=0.7, zorder=3)
    ax.text(20.8, 21.3, "Prior Noise", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(20.8, 19.2, "$z \\sim \\mathcal{N}(0,I),\\, y{=}1$", ha="center", va="center", fontsize=7.5, color=C["slate"], zorder=4)
    arrow(ax, (25.2, 20.4), (28.2, 20.4), color=C["navy"], lw=1.6)

    # --- Generator G (with mini U-Net icon) ---
    rbox(ax, 28.2, 16.5, 13.8, 15.6, fc=C["navy_soft"], ec=C["navy"], lw=1.8, r=0.95, zorder=3)
    ax.text(35.1, 29.8, "Generator $G$", ha="center", va="center", fontsize=10.2, fontweight="bold", color=C["navy"], zorder=4)
    ax.text(35.1, 27.3, "Conditional U-Net", ha="center", va="center", fontsize=8.0, color=C["slate"], zorder=4)
    draw_unet_icon(ax, 35.1, 22.3, w=8.2, h=3.6, color=C["navy"], zorder=5)
    ax.text(35.1, 18.2, "Unit Space $[-1, 1]$", ha="center", va="center", fontsize=7.6, color=C["muted"], zorder=4)

    # --- Top Adversarial Branch: Discriminator D -> L_adv ---
    ax.plot([7.6, 7.6, 48.0], [32.6, 37.6, 37.6], color=C["blue"], lw=1.25, ls="--", zorder=4)
    arrow(ax, (47.2, 37.6), (48.8, 37.6), color=C["blue"], lw=1.25, ls="--", ms=10)
    ax.text(22.0, 38.6, "Real $(x, y)$", ha="center", va="center", fontsize=7.7, color=C["blue"], fontweight="bold")

    ax.plot([35.1, 35.1], [32.1, 35.3], color=C["navy"], lw=1.5, zorder=4)
    arrow(ax, (35.1, 35.3), (48.8, 35.3), color=C["navy"], lw=1.5)

    rbox(ax, 48.8, 33.6, 14.5, 5.6, fc=C["white"], ec=C["navy"], lw=1.4, r=0.8, zorder=3)
    ax.text(56.05, 37.2, "Discriminator $D$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C["navy"], zorder=4)
    ax.text(56.05, 35.0, "Time-Conditioned", ha="center", va="center", fontsize=7.8, color=C["muted"], zorder=4)

    arrow(ax, (63.3, 36.4), (68.0, 36.4), color=C["navy"], lw=1.6)

    rbox(ax, 68.0, 34.2, 9.5, 4.4, fc=C["navy_soft"], ec=C["navy"], lw=1.4, r=0.7, zorder=3)
    ax.text(72.75, 36.4, "$\\mathcal{L}_{\\mathrm{adv}}$", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C["navy"], zorder=4)

    # --- Proposed Physics Branch (Teal Dashed Enclosure) ---
    rbox(ax, 45.2, 8.6, 37.2, 22.8, fc=C["teal_soft"], ec=C["teal"], lw=1.7, ls="--", r=1.0, zorder=1)
    ax.text(
        46.5, 30.1,
        "Proposed Physics Branch  (Train Fold Only)",
        ha="left", va="center", fontsize=8.5, fontweight="bold", color=C["teal_dark"], zorder=4,
    )

    # Dual-View Positive Pass
    rbox(ax, 46.6, 21.8, 12.4, 6.0, fc=C["white"], ec=C["blue"], lw=1.35, r=0.7, zorder=3)
    ax.text(52.8, 25.8, "1-Step Recon", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["navy"], zorder=4)
    ax.text(52.8, 23.4, "$\\hat{x}_0^{(+)}$", ha="center", va="center", fontsize=10.0, fontweight="bold", color=C["blue"], zorder=4)

    rbox(ax, 46.6, 12.2, 12.4, 6.0, fc=C["white"], ec=C["blue"], lw=1.35, r=0.7, zorder=3)
    ax.text(52.8, 16.2, "4-Step Rollout", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["navy"], zorder=4)
    ax.text(52.8, 13.8, "$\\tilde{z}_0^{(+)}$", ha="center", va="center", fontsize=10.0, fontweight="bold", color=C["blue"], zorder=4)
    rbox(ax, 56.1, 16.7, 2.7, 1.8, fc=C["blue"], ec="none", lw=0, r=0.45, zorder=5)
    ax.text(57.45, 17.6, "×4", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C["white"], zorder=6)

    ax.text(52.8, 20.0, "Dual-View  (0.5 / 0.5)", ha="center", va="center", fontsize=7.4, style="italic", color=C["teal_dark"], zorder=4)

    # Arrows G -> Dual-View
    ax.plot([42.0, 43.8, 43.8], [24.8, 24.8, 15.2], color=C["blue"], lw=1.6, zorder=5)
    arrow(ax, (43.8, 24.8), (46.6, 24.8), color=C["blue"], lw=1.6)
    arrow(ax, (43.8, 15.2), (46.6, 15.2), color=C["blue"], lw=1.6)

    # Inv. Scale vertical pill
    rbox(ax, 60.8, 12.2, 3.2, 15.6, fc=C["white"], ec=C["teal"], lw=1.2, r=0.6, zorder=3)
    ax.text(62.4, 20.0, "Inv. Scale  →  Physical", ha="center", va="center", rotation=90, fontsize=7.7, fontweight="bold", color=C["teal_dark"], zorder=4)
    arrow(ax, (59.0, 24.8), (60.8, 24.8), color=C["teal"], lw=1.4, ms=10)
    arrow(ax, (59.0, 15.2), (60.8, 15.2), color=C["teal"], lw=1.4, ms=10)

    # PhysicsSensorLoss container (5 compact crisp pills)
    rbox(ax, 65.8, 10.0, 15.4, 18.8, fc=C["white"], ec=C["teal"], lw=1.5, r=0.75, zorder=3)
    ax.text(73.5, 27.3, "PhysicsSensorLoss", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["teal_dark"], zorder=4)
    arrow(ax, (64.0, 20.0), (65.8, 20.0), color=C["teal"], lw=1.5, ms=10)

    terms = [
        ("$\\mathcal{L}_{\\mathrm{corr}}$", "18×18 Corr."),
        ("$\\mathcal{L}_{\\mathrm{pv}}$", "P–V Ridge"),
        ("$\\mathcal{L}_{\\mathrm{rail}}$", "HR–HL Rail"),
        ("$\\mathcal{L}_{\\mathrm{pair}}$", "Soft (P, V)"),
        ("$\\mathcal{L}_{\\mathrm{bound}}$", "Range Bound"),
    ]
    for i, (sym, desc) in enumerate(terms):
        ty = 23.4 - i * 2.95
        rbox(ax, 66.7, ty, 13.6, 2.45, fc=C["teal_soft"], ec=C["teal"], lw=0.85, r=0.45, zorder=4)
        ax.text(69.4, ty + 1.22, sym, ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["teal_dark"], zorder=5)
        ax.text(75.5, ty + 1.22, desc, ha="center", va="center", fontsize=7.6, color=C["slate"], zorder=5)

    ax.text(73.5, 10.8, "Frozen · Train-Fitted", ha="center", va="center", fontsize=7.0, style="italic", color=C["muted"], zorder=5)

    # --- Right: Joint Objective L_G ---
    rbox(ax, 87.2, 16.0, 11.8, 8.2, fc=C["navy"], ec=C["ink"], lw=1.5, r=0.85, zorder=4)
    ax.text(93.1, 21.8, "Joint Loss", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#BFDBFE", zorder=5)
    ax.text(93.1, 18.7, "$\\mathcal{L}_G = \\mathcal{L}_{\\mathrm{adv}} + \\lambda\\,\\mathcal{L}_{\\mathrm{phys}}$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C["white"], zorder=5)

    ax.plot([77.5, 93.1], [36.4, 36.4], color=C["navy"], lw=1.6, zorder=5)
    arrow(ax, (93.1, 36.4), (93.1, 24.2), color=C["navy"], lw=1.6)

    arrow(ax, (81.2, 20.1), (87.2, 20.1), color=C["teal"], lw=1.8)
    ax.text(
        84.8, 22.3, "$\\lambda\\,\\mathcal{L}_{\\mathrm{phys}}$",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["teal_dark"],
        bbox=dict(boxstyle="round,pad=0.14", fc=C["white"], ec="none"),
        zorder=7,
    )

    # --- Backpropagation Gradient Loop (Crimson dashed, zero crossings) ---
    ax.plot([93.1, 93.1, 35.1], [16.0, 3.6, 3.6], color=C["coral"], lw=1.85, ls="--", zorder=5)
    arrow(ax, (35.1, 3.6), (35.1, 16.5), color=C["coral"], lw=1.85, ls="--", ms=13)
    ax.text(
        63.7, 3.6,
        "  Backpropagation  $\\nabla_\\theta \\mathcal{L}_G$  (Updates $G$ Directly)  ",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=C["coral"],
        bbox=dict(boxstyle="round,pad=0.28", fc=C["coral_soft"], ec=C["coral"], lw=1.0),
        zorder=7,
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    return save_fig(fig, "V1_DGOT_Phys_Core_Horizontal")


# =============================================================================
# VARIANT 2: Core Modular (Minimalist White Cards + TabDDPM-Q-Phys Plug-in)
# =============================================================================
def draw_v2_core_modular() -> list[Path]:
    setup_rc()
    fig, ax = plt.subplots(figsize=(13.2, 6.4), dpi=300)
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 51)
    ax.axis("off")

    ax.text(
        50, 49.3,
        "Modular Physics-Informed Training: DGOT-Phys & TabDDPM-Q-Phys",
        ha="center", va="center", fontsize=12.2, fontweight="bold", color=C["ink"],
    )

    # --- TOP TIER: Primary DGOT-Phys Path (y: 25.4..47.4) ---
    rbox(ax, 1.5, 25.4, 97.0, 22.0, fc=C["light_gray"], ec=C["border"], lw=1.1, r=0.9, zorder=1)
    ax.text(3.0, 45.8, "Primary: DGOT-Phys  (4-Step Unit-Space Diffusion-GAN)", ha="left", va="center", fontsize=9.0, fontweight="bold", color=C["navy"], zorder=3)

    accent_card(ax, 3.0, 29.5, 12.0, 7.6, accent=C["blue"], zorder=3)
    ax.text(9.3, 34.5, "Train Fold", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(9.3, 31.8, "$(x, y),\\, z$", ha="center", va="center", fontsize=8.2, color=C["muted"], zorder=4)

    arrow(ax, (15.0, 33.3), (18.2, 33.3), color=C["navy"], lw=1.6)

    accent_card(ax, 18.2, 27.3, 14.5, 12.0, accent=C["navy"], zorder=3)
    ax.text(25.7, 37.3, "Generator $G$", ha="center", va="center", fontsize=9.5, fontweight="bold", color=C["navy"], zorder=4)
    draw_unet_icon(ax, 25.7, 32.2, w=7.6, h=3.2, color=C["navy"], zorder=5)
    ax.text(25.7, 28.7, "$[-1, 1]$ Unit", ha="center", va="center", fontsize=7.6, color=C["muted"], zorder=4)

    # Upper mini branch inside top tier: D -> L_adv
    ax.plot([32.7, 35.5, 35.5], [36.5, 36.5, 39.2], color=C["navy"], lw=1.4, zorder=4)
    arrow(ax, (35.5, 39.2), (38.8, 39.2), color=C["navy"], lw=1.4)
    rbox(ax, 38.8, 36.9, 15.0, 4.6, fc=C["white"], ec=C["navy"], lw=1.2, r=0.65, zorder=3)
    ax.text(46.3, 39.2, "Discriminator $D$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C["navy"], zorder=4)
    arrow(ax, (53.8, 39.2), (62.5, 39.2), color=C["navy"], lw=1.4)
    rbox(ax, 62.5, 37.1, 8.8, 4.2, fc=C["navy_soft"], ec=C["navy"], lw=1.2, r=0.6, zorder=3)
    ax.text(66.9, 39.2, "$\\mathcal{L}_{\\mathrm{adv}}$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C["navy"], zorder=4)

    # Dual-View Positive Pass
    arrow(ax, (32.7, 31.2), (38.8, 31.2), color=C["blue"], lw=1.6)
    accent_card(ax, 38.8, 27.2, 19.5, 8.0, accent=C["blue"], zorder=3)
    ax.text(48.8, 33.6, "Dual-View Positives", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C["navy"], zorder=4)
    rbox(ax, 40.2, 28.4, 7.8, 3.6, fc=C["blue_soft"], ec=C["blue_line"], lw=0.9, r=0.45, zorder=4)
    ax.text(44.1, 30.2, "1-Step $\\hat{x}_0^{(+)}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C["blue"], zorder=5)
    rbox(ax, 49.4, 28.4, 7.8, 3.6, fc=C["blue_soft"], ec=C["blue_line"], lw=0.9, r=0.45, zorder=4)
    ax.text(53.3, 30.2, "4-Step $\\tilde{z}_0^{(+)}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C["blue"], zorder=5)

    # Inv. Scale pill
    arrow(ax, (58.3, 31.2), (61.8, 31.2), color=C["teal"], lw=1.6)
    rbox(ax, 61.8, 28.8, 10.4, 4.8, fc=C["white"], ec=C["teal"], lw=1.25, r=0.6, zorder=3)
    ax.text(67.0, 31.2, "Inv. Scale", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["teal_dark"], zorder=4)

    # Joint Loss L_G (right of top tier)
    rbox(ax, 81.2, 31.4, 15.0, 8.8, fc=C["navy"], ec=C["ink"], lw=1.4, r=0.8, zorder=4)
    ax.text(88.7, 37.5, "Joint Objective", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#BFDBFE", zorder=5)
    ax.text(88.7, 34.2, "$\\mathcal{L}_G = \\mathcal{L}_{\\mathrm{adv}} + \\lambda\\,\\mathcal{L}_{\\mathrm{phys}}$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["white"], zorder=5)

    ax.plot([71.3, 76.2, 76.2], [39.2, 39.2, 37.2], color=C["navy"], lw=1.5, zorder=4)
    arrow(ax, (76.2, 37.2), (81.2, 37.2), color=C["navy"], lw=1.5)

    # Backprop arrow cleanly along TOP of Primary tier (ZERO crossings!)
    ax.plot([88.7, 88.7, 25.7], [40.2, 43.7, 43.7], color=C["coral"], lw=1.65, ls="--", zorder=5)
    arrow(ax, (25.7, 43.7), (25.7, 39.3), color=C["coral"], lw=1.65, ls="--", ms=12)
    ax.text(
        57.5, 43.7, "  $\\nabla_\\theta \\mathcal{L}_G$ (Backprop to $G$)  ",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color=C["coral"],
        bbox=dict(boxstyle="round,pad=0.22", fc=C["coral_soft"], ec=C["coral"], lw=0.85),
        zorder=7,
    )

    # --- BOTTOM-LEFT TIER: TabDDPM-Q-Phys Plug-in ---
    rbox(ax, 1.5, 3.0, 27.5, 18.8, fc=C["white"], ec=C["blue"], lw=1.3, ls="--", r=0.9, zorder=1)
    ax.text(3.0, 20.1, "Extension: TabDDPM-Q-Phys", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C["blue"], zorder=3)

    accent_card(ax, 3.0, 11.4, 24.5, 6.8, accent=C["blue"], fc=C["blue_soft"], zorder=3)
    ax.text(15.5, 16.0, "Quantile Denoiser ($\\hat{x}_0$)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C["navy"], zorder=4)
    ax.text(15.5, 13.3, "64-Step Diffusion · $\\mathcal{L}_{\\mathrm{mse}}$", ha="center", va="center", fontsize=7.6, color=C["slate"], zorder=4)

    arrow(ax, (15.5, 11.4), (15.5, 9.0), color=C["teal"], lw=1.5, ms=11)

    rbox(ax, 3.0, 4.3, 24.5, 4.7, fc=C["white"], ec=C["teal"], lw=1.25, r=0.65, zorder=3)
    ax.text(15.25, 6.65, "Diff. Quantile Inverse  ($\\bar{\\alpha}_t$-weighted)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=C["teal_dark"], zorder=4)

    # --- BOTTOM-RIGHT TIER: Shared Frozen PhysicsSensorLoss Engine ---
    rbox(ax, 33.0, 3.0, 65.5, 18.8, fc=C["teal_soft"], ec=C["teal"], lw=1.8, r=0.95, zorder=2)
    ax.text(
        65.75, 19.6,
        "Shared Differentiable PhysicsSensorLoss ($\\mathcal{L}_{\\mathrm{phys}}$)  —  Frozen · Train Fold Only",
        ha="center", va="center", fontsize=9.0, fontweight="bold", color=C["teal_dark"], zorder=4,
    )

    tiles = [
        ("$\\mathcal{L}_{\\mathrm{corr}}$", "18×18\nCorrelation", "w = 1.0"),
        ("$\\mathcal{L}_{\\mathrm{pv}}$", "Per-Drive\nP–V Ridge", "w = 0.5"),
        ("$\\mathcal{L}_{\\mathrm{rail}}$", "HR–HL\nRail Sync", "w = 0.5"),
        ("$\\mathcal{L}_{\\mathrm{pair}}$", "Gibbs Soft\n(P, V) Dist.", "w = 1.0"),
        ("$\\mathcal{L}_{\\mathrm{bound}}$", "Soft Range\nBounds", "w = 0.25"),
    ]
    tw = 11.4
    gap = 1.35
    x_start = 34.8
    for i, (sym, desc, wt) in enumerate(tiles):
        tx = x_start + i * (tw + gap)
        rbox(ax, tx, 5.2, tw, 12.2, fc=C["white"], ec=C["teal"], lw=1.15, r=0.7, zorder=3)
        ax.text(tx + tw / 2, 15.1, sym, ha="center", va="center", fontsize=10.2, fontweight="bold", color=C["teal_dark"], zorder=4)
        ax.text(tx + tw / 2, 10.6, desc, ha="center", va="center", fontsize=7.8, linespacing=1.28, color=C["slate"], zorder=4)
        rbox(ax, tx + 1.8, 6.0, tw - 3.6, 2.2, fc=C["teal_chip"], ec="none", lw=0, r=0.4, zorder=4)
        ax.text(tx + tw / 2, 7.1, wt, ha="center", va="center", fontsize=7.2, fontweight="bold", color=C["teal_dark"], zorder=5)

    # Arrows into Shared PhysicsSensorLoss
    arrow(ax, (67.0, 28.8), (67.0, 21.8), color=C["teal"], lw=1.8)
    ax.text(68.2, 23.6, "Physical Space", ha="left", va="center", fontsize=7.4, style="italic", color=C["teal_dark"], zorder=5)

    arrow(ax, (27.5, 6.65), (33.0, 6.65), color=C["teal"], lw=1.6, ls="--")

    # Output lambda L_phys from PhysicsSensorLoss UP into L_G
    ax.plot([88.7, 88.7], [21.8, 31.4], color=C["teal"], lw=1.8, zorder=5)
    arrow(ax, (88.7, 29.0), (88.7, 31.4), color=C["teal"], lw=1.8)
    ax.text(
        88.7, 26.8, " $\\lambda\\,\\mathcal{L}_{\\mathrm{phys}}$ ",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["teal_dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc=C["white"], ec=C["teal"], lw=0.9),
        zorder=7,
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    return save_fig(fig, "V2_DGOT_Phys_Core_Modular")


# =============================================================================
# VARIANT 3: Full 3-Stage Pipeline (Minimal Horizontal Redesign)
# =============================================================================
def draw_v3_pipeline_minimal() -> list[Path]:
    setup_rc()
    fig, ax = plt.subplots(figsize=(15.0, 6.0), dpi=300)
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    ax.text(
        50, 42.3,
        "Leakage-Free HRSS Anomaly Detection Pipeline with DGOT-Phys",
        ha="center", va="center", fontsize=12.6, fontweight="bold", color=C["ink"],
    )

    # STAGE 1: Data & Cycle Split
    rbox(ax, 1.5, 8.5, 22.0, 31.0, fc=C["light_gray"], ec=C["amber"], lw=1.35, r=0.9, zorder=1)
    ax.text(12.5, 37.6, "1. Leakage-Free Split", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C["amber"], zorder=3)

    accent_card(ax, 3.0, 29.6, 19.0, 5.8, accent=C["navy"], zorder=3)
    ax.text(12.8, 33.4, "18-Ch HRSS Sensors", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(12.8, 31.2, "6 Drives × [Pos, P, V]", ha="center", va="center", fontsize=7.8, color=C["muted"], zorder=4)

    arrow(ax, (12.5, 29.6), (12.5, 27.6), color=C["navy"], lw=1.5, ms=11)

    accent_card(ax, 3.0, 22.8, 19.0, 4.8, accent=C["amber"], zorder=3)
    ax.text(12.8, 25.9, "Integer Sanitization", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(12.8, 24.0, "Round · No Meta Leaks", ha="center", va="center", fontsize=7.6, color=C["muted"], zorder=4)

    arrow(ax, (12.5, 22.8), (12.5, 20.8), color=C["navy"], lw=1.5, ms=11)

    rbox(ax, 3.0, 9.8, 19.0, 11.0, fc=C["white"], ec=C["navy"], lw=1.2, r=0.7, zorder=2)
    ax.text(12.5, 19.4, "5-Fold GroupKFold", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["navy"], zorder=4)

    rbox(ax, 4.1, 15.8, 16.8, 2.5, fc=C["blue_soft"], ec=C["blue"], lw=1.0, r=0.45, zorder=3)
    ax.text(12.5, 17.05, "Train (3/5)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["navy"], zorder=4)

    rbox(ax, 4.1, 13.0, 16.8, 2.5, fc=C["amber_soft"], ec=C["amber"], lw=1.0, r=0.45, zorder=3)
    ax.text(12.5, 14.25, "Val (1/5)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["amber"], zorder=4)

    rbox(ax, 4.1, 10.2, 16.8, 2.5, fc=C["soft_gray"], ec=C["slate"], lw=1.0, r=0.45, zorder=3)
    ax.text(12.5, 11.45, "Test (1/5)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["slate"], zorder=4)

    # STAGE 2: Proposed DGOT-Phys
    rbox(ax, 27.5, 8.5, 42.5, 31.0, fc=C["teal_soft"], ec=C["teal"], lw=1.9, ls="--", r=1.0, zorder=1)
    ax.text(48.75, 37.6, "2. Proposed DGOT-Phys  (Train Fold Only)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C["teal_dark"], zorder=3)

    rbox(ax, 29.4, 27.2, 17.0, 8.2, fc=C["white"], ec=C["navy"], lw=1.35, r=0.75, zorder=3)
    ax.text(37.9, 33.7, "DGOT ($G$ + $D$)", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C["navy"], zorder=4)
    draw_unet_icon(ax, 34.4, 30.2, w=5.6, h=2.3, color=C["navy"], zorder=5)
    rbox(ax, 38.6, 28.6, 6.8, 3.2, fc=C["navy_soft"], ec=C["navy"], lw=0.9, r=0.45, zorder=4)
    ax.text(42.0, 30.2, "$\\mathcal{L}_{\\mathrm{adv}}$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C["navy"], zorder=5)

    arrow(ax, (46.4, 31.3), (49.6, 31.3), color=C["blue"], lw=1.6)

    rbox(ax, 49.6, 27.2, 18.6, 8.2, fc=C["white"], ec=C["blue"], lw=1.35, r=0.75, zorder=3)
    ax.text(58.9, 33.7, "Dual-View Positives", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C["blue"], zorder=4)
    rbox(ax, 50.8, 28.6, 7.6, 3.3, fc=C["blue_soft"], ec=C["blue_line"], lw=0.9, r=0.45, zorder=4)
    ax.text(54.6, 30.25, "1-Step $\\hat{x}_0^{(+)}$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C["navy"], zorder=5)
    rbox(ax, 59.4, 28.6, 7.6, 3.3, fc=C["blue_soft"], ec=C["blue_line"], lw=0.9, r=0.45, zorder=4)
    ax.text(63.2, 30.25, "4-Step $\\tilde{z}_0^{(+)}$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C["navy"], zorder=5)

    arrow(ax, (58.9, 27.2), (58.9, 24.4), color=C["teal"], lw=1.6, ms=11)
    ax.text(60.0, 25.8, "Inv. Scale", ha="left", va="center", fontsize=7.5, style="italic", color=C["teal_dark"], zorder=5)

    rbox(ax, 29.4, 16.5, 38.8, 7.9, fc=C["white"], ec=C["teal"], lw=1.5, r=0.75, zorder=3)
    ax.text(48.8, 22.9, "Differentiable PhysicsSensorLoss ($\\mathcal{L}_{\\mathrm{phys}}$)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C["teal_dark"], zorder=4)

    p_chips = [
        ("$\\mathcal{L}_{\\mathrm{corr}}$", "Corr."),
        ("$\\mathcal{L}_{\\mathrm{pv}}$", "P–V"),
        ("$\\mathcal{L}_{\\mathrm{rail}}$", "HR–HL"),
        ("$\\mathcal{L}_{\\mathrm{pair}}$", "(P, V)"),
        ("$\\mathcal{L}_{\\mathrm{bound}}$", "Range"),
    ]
    cw = 6.9
    cg = 0.65
    cx0 = 30.5
    for i, (sym, sub) in enumerate(p_chips):
        cx = cx0 + i * (cw + cg)
        rbox(ax, cx, 17.5, cw, 4.1, fc=C["teal_soft"], ec=C["teal"], lw=0.9, r=0.45, zorder=4)
        ax.text(cx + cw / 2, 20.3, sym, ha="center", va="center", fontsize=8.5, fontweight="bold", color=C["teal_dark"], zorder=5)
        ax.text(cx + cw / 2, 18.4, sub, ha="center", va="center", fontsize=7.2, color=C["slate"], zorder=5)

    arrow(ax, (48.8, 16.5), (48.8, 14.3), color=C["teal"], lw=1.6, ms=11)
    rbox(ax, 36.2, 9.8, 25.2, 4.5, fc=C["navy"], ec=C["ink"], lw=1.2, r=0.65, zorder=3)
    ax.text(48.8, 12.05, "$\\mathcal{L}_G = \\mathcal{L}_{\\mathrm{adv}} + \\lambda\\,\\mathcal{L}_{\\mathrm{phys}}$", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C["white"], zorder=4)

    # Crimson backprop arrow inside Stage 2 left margin (enters lower part of DGOT cleanly)
    ax.plot([36.2, 28.4, 28.4], [12.05, 12.05, 29.3], color=C["coral"], lw=1.5, ls="--", zorder=5)
    arrow(ax, (28.4, 29.3), (29.4, 29.3), color=C["coral"], lw=1.5, ls="--", ms=10)
    ax.text(
        28.4, 20.5, "$\\nabla_\\theta$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C["coral"],
        bbox=dict(boxstyle="round,pad=0.16", fc=C["coral_soft"], ec=C["coral"], lw=0.8),
        zorder=7,
    )

    rbox(ax, 62.6, 10.1, 6.4, 3.9, fc=C["blue_soft"], ec=C["blue_line"], lw=0.9, r=0.5, zorder=3)
    ax.text(65.8, 12.05, "+ TabDDPM\nQ-Phys", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C["blue"], zorder=4)

    # STAGE 3: Classifiers & Val-Only Cascade
    rbox(ax, 74.5, 8.5, 24.0, 31.0, fc=C["navy_soft"], ec=C["navy"], lw=1.35, r=0.9, zorder=1)
    ax.text(86.5, 37.6, "3. Detection & Cascade", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C["navy"], zorder=3)

    accent_card(ax, 76.0, 27.6, 21.0, 7.8, accent=C["navy"], zorder=3)
    ax.text(86.8, 33.7, "Balanced Train (50/50)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C["ink"], zorder=4)
    for px, nm in zip([77.4, 83.8, 90.2], ["RF", "XGB", "LGBM"]):
        rbox(ax, px, 29.0, 5.6, 2.8, fc=C["blue_soft"], ec=C["blue"], lw=0.9, r=0.45, zorder=4)
        ax.text(px + 2.8, 30.4, nm, ha="center", va="center", fontsize=7.9, fontweight="bold", color=C["navy"], zorder=5)

    arrow(ax, (86.5, 27.6), (86.5, 25.4), color=C["navy"], lw=1.5, ms=11)

    accent_card(ax, 76.0, 18.6, 21.0, 6.8, accent=C["amber"], fc=C["amber_soft"], zorder=3)
    ax.text(86.8, 23.4, "Val-Only Calibration", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C["amber"], zorder=4)
    ax.text(86.8, 20.6, "LOCO · Lock $\\tau_{\\mathrm{val}}$", ha="center", va="center", fontsize=8.1, color=C["slate"], zorder=4)

    arrow(ax, (86.5, 18.6), (86.5, 16.4), color=C["teal"], lw=1.5, ms=11)

    accent_card(ax, 76.0, 9.8, 21.0, 6.6, accent=C["emerald"], fc=C["emerald_soft"], zorder=3)
    ax.text(86.8, 14.5, "Held-Out Cascade", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#065F46", zorder=4)
    ax.text(86.8, 11.7, "guard0.8 $\\vee$ $(s > \\tau_{\\mathrm{val}})$", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C["ink"], zorder=4)

    # INTER-STAGE ROUTING
    ax.plot([20.9, 25.8, 25.8], [17.05, 17.05, 33.2], color=C["blue"], lw=1.7, zorder=5)
    arrow(ax, (25.8, 33.2), (29.4, 33.2), color=C["blue"], lw=1.7)
    ax.text(
        25.8, 25.0, "Train", ha="center", va="center", rotation=90, fontsize=7.6, fontweight="bold", color=C["blue"],
        bbox=dict(boxstyle="round,pad=0.18", fc=C["white"], ec=C["blue"], lw=0.8),
        zorder=7,
    )

    arrow(ax, (68.2, 31.3), (76.0, 31.3), color=C["navy"], lw=1.8)
    ax.text(
        72.2, 33.8, "Synth.\nPos.", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C["navy"],
        bbox=dict(boxstyle="round,pad=0.16", fc=C["white"], ec=C["navy"], lw=0.8),
        zorder=7,
    )

    ax.plot([20.9, 24.4, 24.4, 72.2, 72.2], [14.25, 14.25, 5.4, 5.4, 22.0], color=C["amber"], lw=1.6, ls="--", zorder=5)
    arrow(ax, (72.2, 22.0), (76.0, 22.0), color=C["amber"], lw=1.6, ls="--")
    ax.text(
        48.8, 5.4, "  Val Fold  (Calibration Only)  ", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["amber"],
        bbox=dict(boxstyle="round,pad=0.22", fc=C["amber_soft"], ec=C["amber"], lw=0.9),
        zorder=7,
    )

    ax.plot([12.5, 12.5, 86.5], [10.2, 2.0, 2.0], color=C["slate"], lw=1.6, ls=":", zorder=5)
    arrow(ax, (86.5, 2.0), (86.5, 9.8), color=C["slate"], lw=1.6, ls=":")
    ax.text(
        48.8, 2.0, "  Test Fold  (Strictly Held-Out)  ", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["slate"],
        bbox=dict(boxstyle="round,pad=0.22", fc=C["soft_gray"], ec=C["slate"], lw=0.9),
        zorder=7,
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    return save_fig(fig, "V3_Pipeline_Minimal_Horizontal")


# =============================================================================
# VARIANT 4: Full Leakage-Free Pipeline (3-Swimlane Train / Val / Test)
# =============================================================================
def draw_v4_pipeline_swimlane() -> list[Path]:
    setup_rc()
    fig, ax = plt.subplots(figsize=(14.8, 6.6), dpi=300)
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 47)
    ax.axis("off")

    ax.text(
        50, 45.2,
        "Three-Lane Leakage-Free Architecture: Train, Validation & Held-Out Test Isolation",
        ha="center", va="center", fontsize=12.4, fontweight="bold", color=C["ink"],
    )

    # --- Left Data Intake Column ---
    rbox(ax, 1.5, 25.5, 13.8, 12.5, fc=C["light_gray"], ec=C["navy"], lw=1.35, r=0.85, zorder=3)
    ax.text(8.4, 35.3, "HRSS Data", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C["navy"], zorder=4)
    ax.text(8.4, 32.3, "18-Ch Sensors", ha="center", va="center", fontsize=8.0, color=C["slate"], zorder=4)
    rbox(ax, 2.8, 27.0, 11.2, 3.2, fc=C["white"], ec=C["amber"], lw=1.0, r=0.45, zorder=4)
    ax.text(8.4, 28.6, "Integer Round", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C["amber"], zorder=5)

    arrow(ax, (8.4, 25.5), (8.4, 22.8), color=C["navy"], lw=1.6, ms=11)

    rbox(ax, 1.5, 13.2, 13.8, 9.6, fc=C["navy_soft"], ec=C["navy"], lw=1.45, r=0.85, zorder=3)
    ax.text(8.4, 19.8, "5-Fold\nGroupKFold", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C["navy"], linespacing=1.25, zorder=4)
    ax.text(8.4, 15.2, "Disjoint Cycles", ha="center", va="center", fontsize=7.7, style="italic", color=C["slate"], zorder=4)

    # --- SWIMLANE 1 (TOP): TRAIN FOLD ---
    rbox(ax, 20.0, 28.8, 78.5, 13.7, fc=C["teal_soft"], ec=C["teal"], lw=1.5, r=0.9, zorder=1)
    rbox(ax, 20.0, 28.8, 4.2, 13.7, fc=C["blue"], ec=C["blue"], lw=0, r=0.65, zorder=2)
    ax.text(22.1, 35.65, "TRAIN (3/5)", ha="center", va="center", rotation=90, fontsize=8.4, fontweight="bold", color=C["white"], zorder=3)

    rbox(ax, 26.2, 29.8, 33.8, 11.4, fc=C["white"], ec=C["teal"], lw=1.55, ls="--", r=0.75, zorder=3)
    ax.text(43.1, 39.9, "Proposed DGOT-Phys  (Train-Fitted)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C["teal_dark"], zorder=4)

    rbox(ax, 27.4, 32.5, 10.2, 6.0, fc=C["navy_soft"], ec=C["navy"], lw=1.1, r=0.55, zorder=4)
    ax.text(32.5, 36.9, "$G$ + $D$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C["navy"], zorder=5)
    draw_unet_icon(ax, 32.5, 34.2, w=4.6, h=1.8, color=C["navy"], zorder=5)

    arrow(ax, (37.6, 35.5), (39.7, 35.5), color=C["blue"], lw=1.4, ms=9)

    rbox(ax, 39.7, 32.5, 8.2, 6.0, fc=C["blue_soft"], ec=C["blue"], lw=1.1, r=0.55, zorder=4)
    ax.text(43.8, 36.6, "Dual-View", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C["blue"], zorder=5)
    ax.text(43.8, 34.0, "$\\hat{x}_0^{(+)},\\, \\tilde{z}_0^{(+)}$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C["navy"], zorder=5)

    arrow(ax, (47.9, 35.5), (50.0, 35.5), color=C["teal"], lw=1.4, ms=9)

    rbox(ax, 50.0, 32.5, 8.8, 6.0, fc=C["teal_chip"], ec=C["teal"], lw=1.15, r=0.55, zorder=4)
    ax.text(54.4, 36.7, "$\\mathcal{L}_{\\mathrm{phys}}$", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C["teal_dark"], zorder=5)
    ax.text(54.4, 34.0, "5 Terms", ha="center", va="center", fontsize=7.6, color=C["teal_dark"], zorder=5)

    # Clean orthogonal crimson backprop line underneath the 3 mini boxes (zero overlap!)
    ax.plot([54.4, 54.4, 32.5], [32.5, 30.8, 30.8], color=C["coral"], lw=1.35, ls="--", zorder=5)
    arrow(ax, (32.5, 30.8), (32.5, 32.5), color=C["coral"], lw=1.35, ls="--", ms=9.5)
    ax.text(
        43.8, 30.8, " $\\nabla_\\theta$ ", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C["coral"],
        bbox=dict(boxstyle="round,pad=0.14", fc=C["coral_soft"], ec=C["coral"], lw=0.7),
        zorder=7,
    )

    arrow(ax, (60.0, 35.65), (63.4, 35.65), color=C["navy"], lw=1.6)
    rbox(ax, 63.4, 32.0, 14.0, 7.3, fc=C["white"], ec=C["navy"], lw=1.25, r=0.7, zorder=3)
    ax.text(70.4, 37.0, "Balanced Train", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(70.4, 34.1, "Real + Synth (50/50)", ha="center", va="center", fontsize=7.5, color=C["muted"], zorder=4)

    arrow(ax, (77.4, 35.65), (80.6, 35.65), color=C["navy"], lw=1.6)
    rbox(ax, 80.6, 32.0, 15.8, 7.3, fc=C["navy"], ec=C["ink"], lw=1.35, r=0.75, zorder=3)
    ax.text(88.5, 37.0, "Tree Ensemble", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["white"], zorder=4)
    ax.text(88.5, 34.1, "RF · XGB · LGBM", ha="center", va="center", fontsize=8.0, color="#BFDBFE", zorder=4)

    # --- SWIMLANE 2 (MIDDLE): VAL FOLD ---
    rbox(ax, 20.0, 15.2, 78.5, 11.0, fc=C["amber_soft"], ec=C["amber"], lw=1.4, r=0.9, zorder=1)
    rbox(ax, 20.0, 15.2, 4.2, 11.0, fc=C["amber"], ec=C["amber"], lw=0, r=0.65, zorder=2)
    ax.text(22.1, 20.7, "VAL (1/5)", ha="center", va="center", rotation=90, fontsize=8.4, fontweight="bold", color=C["white"], zorder=3)

    accent_card(ax, 28.4, 17.4, 20.4, 6.6, accent=C["amber"], zorder=3)
    ax.text(38.9, 21.9, "Val Scoring", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(38.9, 19.3, "guard0.8 + Tree Probs", ha="center", va="center", fontsize=7.8, color=C["muted"], zorder=4)

    arrow(ax, (48.8, 20.7), (53.2, 20.7), color=C["amber"], lw=1.6)

    accent_card(ax, 53.2, 17.4, 21.5, 6.6, accent=C["amber"], zorder=3)
    ax.text(64.2, 21.9, "LOCO Policy Search", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(64.2, 19.3, "Dual-Shift Neg. Margin", ha="center", va="center", fontsize=7.8, color=C["muted"], zorder=4)

    arrow(ax, (74.7, 20.7), (79.2, 20.7), color=C["amber"], lw=1.6)

    rbox(ax, 79.2, 17.4, 17.2, 6.6, fc=C["white"], ec=C["amber"], lw=1.5, r=0.75, zorder=3)
    ax.text(87.8, 21.9, "Locked Policy", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["amber"], zorder=4)
    ax.text(87.8, 19.2, "Threshold $\\tau_{\\mathrm{val}}$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["ink"], zorder=4)

    # --- SWIMLANE 3 (BOTTOM): HELD-OUT TEST FOLD ---
    rbox(ax, 20.0, 1.6, 78.5, 11.0, fc=C["light_gray"], ec=C["slate"], lw=1.4, r=0.9, zorder=1)
    rbox(ax, 20.0, 1.6, 4.2, 11.0, fc=C["slate"], ec=C["slate"], lw=0, r=0.65, zorder=2)
    ax.text(22.1, 7.1, "TEST (1/5)", ha="center", va="center", rotation=90, fontsize=8.4, fontweight="bold", color=C["white"], zorder=3)

    accent_card(ax, 28.4, 3.8, 20.4, 6.6, accent=C["slate"], zorder=3)
    ax.text(38.9, 8.3, "One-Shot Inference", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(38.9, 5.7, "Unseen Test Cycles", ha="center", va="center", fontsize=7.8, color=C["muted"], zorder=4)

    arrow(ax, (48.8, 7.1), (53.2, 7.1), color=C["slate"], lw=1.6)

    accent_card(ax, 53.2, 3.8, 21.5, 6.6, accent=C["teal"], zorder=3)
    ax.text(64.2, 8.3, "Cascade Gate", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["teal_dark"], zorder=4)
    ax.text(64.2, 5.6, "guard0.8 $\\vee$ $(s > \\tau_{\\mathrm{val}})$", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C["ink"], zorder=4)

    arrow(ax, (74.7, 7.1), (79.2, 7.1), color=C["emerald"], lw=1.7)

    rbox(ax, 79.2, 3.8, 17.2, 6.6, fc=C["emerald_soft"], ec=C["emerald"], lw=1.6, r=0.75, zorder=3)
    ax.text(87.8, 8.4, "Final Alarm", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#065F46", zorder=4)
    ax.text(87.8, 5.6, "Max FPR < 1.0%", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C["emerald"], zorder=4)

    # --- Clean Split Arrows from GroupKFold -> 3 Swimlanes ---
    ax.plot([15.3, 17.6, 17.6], [20.0, 20.0, 35.65], color=C["blue"], lw=1.6, zorder=5)
    arrow(ax, (17.6, 35.65), (20.0, 35.65), color=C["blue"], lw=1.6)
    arrow(ax, (15.3, 18.0), (20.0, 18.0), color=C["amber"], lw=1.6)
    ax.plot([15.3, 17.6, 17.6], [16.0, 16.0, 7.1], color=C["slate"], lw=1.6, zorder=5)
    arrow(ax, (17.6, 7.1), (20.0, 7.1), color=C["slate"], lw=1.6)

    # --- Strictly One-Way Downward Transfers ---
    ax.plot([88.5, 88.5, 38.9], [32.0, 27.5, 27.5], color=C["navy"], lw=1.35, ls="--", zorder=5)
    arrow(ax, (38.9, 27.5), (38.9, 24.0), color=C["navy"], lw=1.35, ls="--", ms=10)
    ax.text(
        63.0, 27.5, " Trained Models (Frozen) ", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C["navy"],
        bbox=dict(boxstyle="round,pad=0.18", fc=C["white"], ec=C["navy"], lw=0.75),
        zorder=7,
    )

    ax.plot([38.9, 26.2, 26.2, 38.9], [27.5, 27.5, 13.9, 13.9], color=C["navy"], lw=1.25, ls="--", zorder=5)
    arrow(ax, (38.9, 13.9), (38.9, 10.4), color=C["navy"], lw=1.25, ls="--", ms=10)

    ax.plot([87.8, 87.8, 64.0], [17.4, 13.9, 13.9], color=C["amber"], lw=1.5, ls="--", zorder=5)
    arrow(ax, (64.0, 13.9), (64.0, 10.4), color=C["amber"], lw=1.5, ls="--", ms=11)
    ax.text(
        76.0, 13.9, " Locked $\\tau_{\\mathrm{val}}$ ", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C["amber"],
        bbox=dict(boxstyle="round,pad=0.18", fc=C["white"], ec=C["amber"], lw=0.8),
        zorder=7,
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    return save_fig(fig, "V4_Pipeline_Swimlane_LeakFree")


def main() -> None:
    all_files = []
    all_files.extend(draw_v1_core_horizontal())
    all_files.extend(draw_v2_core_modular())
    all_files.extend(draw_v3_pipeline_minimal())
    all_files.extend(draw_v4_pipeline_swimlane())
    for p in all_files:
        assert p.exists() and p.stat().st_size > 1000, f"Invalid output: {p}"
    print(f"Generated {len(all_files)} files in {VAR_DIR} and copied PNG/PDF to {DL_DIR}")


if __name__ == "__main__":
    main()
