"""Generate publication-grade (IEEE/Elsevier quality) architectural diagrams
for the proposed DGOT-Phys method and leakage-free HRSS anomaly detection pipeline.

Outputs (strictly inside revision/physics_loss/figures/ plus Downloads copies):
  - fig_dgot_phys_architecture.{pdf,svg,png}       (English, 300 DPI PNG + vector PDF/SVG)
  - fig_dgot_phys_architecture_tr.{pdf,png}        (Turkish, 300 DPI PNG + vector PDF)
  - Downloads copies:
      C:\\Users\\CODEIDENT1\\Downloads\\DGOT_Phys_Architecture_EN.{png,pdf}
      C:\\Users\\CODEIDENT1\\Downloads\\DGOT_Phys_Mimari_Sema_TR.png
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
DOWNLOADS = Path(r"C:\Users\CODEIDENT1\Downloads")

# Harmonious modern academic palette (IEEE / Elsevier)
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

TEXTS: Dict[str, Dict[str, str]] = {
    "en": {
        "title": "Proposed DGOT-Phys Framework: Differentiable Physics-Informed Diffusion for Leakage-Free HRSS Anomaly Detection",
        "subtitle": "3-Stage Leakage-Free Pipeline — Integer-Sanitized Cycle Splits · In-Training Physical Sensor Loss (Zero Post-Hoc Copying) · Validation-Only guard0.8 Cascade",
        "s1_hdr": "STAGE 1 · Leakage-Free Data Preparation",
        "b1a_title": "18-Channel HRSS Sensor Data",
        "b1a_l1": "6 Drives × [Position (Weg), Power, Voltage]",
        "b1a_l2": "BLO · BHL · BHR · BRU · HR · HL",
        "b1a_l3": "HR–HL form a coupled 6-channel vertical rail",
        "b1b_title": "Integer Sanitization & Isolation",
        "b1b_body": "• Round all 18 channels via np.rint (0 decimal leak)\n• Exclude timestamps, future rows & subtype IDs\n• Zero normal-file donor rows in train/gen",
        "b1c_title": "5-Fold Cycle-Grouped Split (GroupKFold)",
        "b1c_sub": "Standard (106 cycles) · Optimized (111 cycles) — Disjoint",
        "split_tr": "Train (3/5)  ·  Generators + PhysicsLoss + Trees",
        "split_va": "Val (1/5)  ·  F1 Cutoff + LOCO Guard Calibration",
        "split_te": "Test (1/5)  ·  Strictly Held-Out One-Shot Eval",
        "s2_hdr": "STAGE 2 · Proposed Novel Contribution: DGOT-Phys (Train Fold ONLY)",
        "b2a_title": "DGOT Backbone (4-Step Diffusion-GAN)",
        "b2a_body": "• Conditional U-Net Generator $G(x_t, t, y)$\n• Time-Conditioned Discriminator $D$\n• 4-step reverse rollout in unit space $[-1, 1]$\n• Adversarial loss $\\mathcal{L}_{\\mathrm{adv}}$ (1,280 GPU updates)",
        "b2b_title": "Dual-View Positive Pass (phys_mode = \"both\")",
        "b2b_p1": "Single-Step Positive Recon:  $\\hat{x}_0^{(+)}$",
        "b2b_p2": "4-Step Reverse Positive Rollout:  $\\tilde{z}_0^{(+)}$",
        "b2b_foot": "$0.5\\,\\mathcal{L}_{\\mathrm{phys}}(\\hat{x}_0^{(+)}) + 0.5\\,\\mathcal{L}_{\\mathrm{phys}}(\\tilde{z}_0^{(+)})$",
        "inv_lbl": "inv. scale → physical space",
        "b2c_hdr": "Differentiable PhysicsSensorLoss ($\\mathcal{L}_{\\mathrm{phys}}$)  —  Fitted STRICTLY on Train Fold",
        "c1_t": "1. $\\mathcal{L}_{\\mathrm{corr}}$  ($w = 1.0$)",
        "c1_b": "18×18 Positive Corr.\n& Moment Regularizer",
        "c2_t": "2. $\\mathcal{L}_{\\mathrm{pv}}$  ($w = 0.5$)",
        "c2_b": "Per-Drive Poly-2 Ridge\n(Pos–Power–Voltage)",
        "c3_t": "3. $\\mathcal{L}_{\\mathrm{rail}}$  ($w = 0.5$)",
        "c3_b": "6-Ch HR–HL Coupling\n& Position Sync Penalty",
        "c4_t": "4. $\\mathcal{L}_{\\mathrm{pair}}$  ($w = 1.0,\\,\\tau = 0.025$)",
        "c4_b": "Gibbs Soft Nearest (P, V) Manifold Distance",
        "c5_t": "5. $\\mathcal{L}_{\\mathrm{bound}}$  ($w = 0.25$)",
        "c5_b": "Soft Training-Range Support Bounds [lo, hi]",
        "b2d_t": "Joint Generator Objective",
        "b2d_eq": "$\\mathcal{L}_G = \\mathcal{L}_{\\mathrm{adv}} + \\lambda\\,\\mathcal{L}_{\\mathrm{phys}}$   ($\\lambda = 0.5$)",
        "b2d_sub": "3 Seeds × 10 Folds · RTX 5070 · $\\nabla_\\theta$ updates $G$ directly",
        "b2e_t": "Verified 3-Seed Fidelity (Zero Post-Hoc Copy)",
        "b2e_l1": "Corr MAE −71.3%  ·  HR–HL −79.0%  ·  P–V Res −69.1%",
        "b2e_l2": "100% Unique  ·  0% Pos Copy  (vs. SMOTE 52.5% copy)",
        "b2f_txt": "Extension: Same train-only PhysicsSensorLoss trains TabDDPM-Q-Phys (4,096 upd) via DifferentiableQuantileInverse ($7.8\\times 10^{-5}$ parity),\nhalving training $\\hat{x}_0$ physics loss (1.951 → 0.460) and tightening 3-seed F1 SD (0.98 → 0.09 pp Std; 1.15 → 0.46 pp Opt).",
        "s3_hdr": "STAGE 3 · Downstream & Val-Only Cascade",
        "b3a_title": "Equalized Train & Tree Classifiers",
        "b3a_l1": "Real Train + Integer Synthetic Positives (50/50)",
        "b3a_pills": ("RF (100)", "XGBoost", "LightGBM"),
        "b3a_l2": "Opt 3-seed F1 beats SMOTE (+1.09 to +2.39 pp)",
        "b3b_title": "Validation-Only Calibration (LOCO)",
        "b3b_badge": "ZERO TEST PEEKING · Policy Locked Pre-Test",
        "b3b_body": "• Reconstruct guard0.8 on Val (train normal ref)\n• Calibrate on dual-shift negs: $y[t]=0 \\vee y[t+1]=0$\n• Cap: Val Max FPR ≤ 0.90% (+0.15% extra)\n• Unified lock: TabDDPM-Q-Phys min + 0.08",
        "b3c_title": "Held-Out Test + guard0.8 Cascade",
        "b3c_eq": "Final Alarm = guard0.8 $\\vee$ ($s_{\\mathrm{test}} > \\tau_{\\mathrm{val}}$)",
        "b3c_body": "• Max Fold FPR < 1.0% in ALL 4 mode × shift regimes\n• Standard (s=0 / s=1):  0.466% / 0.605%  (PASS)\n• Optimized (s=0 / s=1): 0.811% / 0.908%  (PASS)\n• 5,000-resample paired cycle bootstrap CIs",
        "arrow_syn": "Synthetic\nPositives",
        "bus_tr": "Train Fold Only",
        "bus_va": "Val Fold Bus  (never enters Generator or PhysicsSensorLoss — enters Validation Calibration ONLY)",
        "bus_te": "Held-Out Test Fold Bus  (strictly zero access during training, physics fitting, and policy/threshold selection)",
    },
    "tr": {
        "title": "Önerilen DGOT-Phys Çerçevesi: Sızıntısız HRSS Anomali Tespiti için Türevlenebilir Fizik Kayıplı Difüzyon",
        "subtitle": "3 Aşamalı Sızıntısız Mimari — Tam Sayılı Çevrim Ayrımı · Eğitim İçi Fiziksel Sensör Kaybı (Kopyasız Üretim) · Yalnızca Doğrulama Verisiyle guard0.8 Kaskadı",
        "s1_hdr": "AŞAMA 1 · Sızıntısız Veri Hazırlığı",
        "b1a_title": "18 Kanallı HRSS Sensör Verisi",
        "b1a_l1": "6 Sürücü × [Konum (Weg), Güç, Gerilim]",
        "b1a_l2": "BLO · BHL · BHR · BRU · HR · HL",
        "b1a_l3": "HR–HL birbirine bağlı 6 kanallı dikey raydır",
        "b1b_title": "Tam Sayı Temizliği ve İzolasyon",
        "b1b_body": "• 18 kanalın tamamı np.rint ile tam sayı (sıfır kesir)\n• Zaman damgası, gelecek satır ve alt-tür yok\n• Eğitim/üretimde normal dosya donörü yok",
        "b1c_title": "5-Katlı Çevrim Ayrımı (GroupKFold)",
        "b1c_sub": "Standart (106 çevrim) · Optimize (111 çevrim) — Ayrık",
        "split_tr": "Eğitim (3/5) · Üreticiler + Fizik Kaybı + Ağaçlar",
        "split_va": "Doğrulama (1/5) · Eşik + LOCO Guard Kalibrasyonu",
        "split_te": "Test (1/5) · Kesinlikle Ayrık Tek Seferlik Ölçüm",
        "s2_hdr": "AŞAMA 2 · Önerilen Katkı: DGOT-Phys (Yalnızca Eğitim Katı)",
        "b2a_title": "DGOT Omurgası (4 Adımlı Difüzyon-GAN)",
        "b2a_body": "• Koşullu U-Net Üretici $G(x_t, t, y)$\n• Zaman-Koşullu Ayırt Edici Ağ $D$\n• Birim uzayda $[-1, 1]$ 4 adımlı geri örnekleme\n• Çekişmeli kayıp $\\mathcal{L}_{\\mathrm{adv}}$ (1.280 GPU güncellemesi)",
        "b2b_title": "Çift Görünümlü Pozitif Geçiş (phys_mode = \"both\")",
        "b2b_p1": "Tek Adımlı Pozitif Geri Çatım:  $\\hat{x}_0^{(+)}$",
        "b2b_p2": "4 Adımlı Geri Pozitif Üretim:  $\\tilde{z}_0^{(+)}$",
        "b2b_foot": "$0,5\\,\\mathcal{L}_{\\mathrm{phys}}(\\hat{x}_0^{(+)}) + 0,5\\,\\mathcal{L}_{\\mathrm{phys}}(\\tilde{z}_0^{(+)})$",
        "inv_lbl": "ters ölçekleme → fiziksel uzay",
        "b2c_hdr": "Türevlenebilir PhysicsSensorLoss ($\\mathcal{L}_{\\mathrm{phys}}$)  —  YALNIZCA Eğitim Katında Kurulur",
        "c1_t": "1. $\\mathcal{L}_{\\mathrm{corr}}$  ($w = 1,0$)",
        "c1_b": "18×18 Pozitif Korelasyon\nve Moment Düzenlileştirme",
        "c2_t": "2. $\\mathcal{L}_{\\mathrm{pv}}$  ($w = 0,5$)",
        "c2_b": "Sürücü Bazlı Poly-2 Ridge\n(Konum–Güç–Gerilim)",
        "c3_t": "3. $\\mathcal{L}_{\\mathrm{rail}}$  ($w = 0,5$)",
        "c3_b": "6 Kanallı HR–HL Ray\nve Konum Senkron Cezası",
        "c4_t": "4. $\\mathcal{L}_{\\mathrm{pair}}$  ($w = 1,0,\\,\\tau = 0,025$)",
        "c4_b": "Gibbs Yumuşak En Yakın (P, V) Manifold Uzaklığı",
        "c5_t": "5. $\\mathcal{L}_{\\mathrm{bound}}$  ($w = 0,25$)",
        "c5_b": "Yumuşak Eğitim Aralığı Sınırı [lo, hi]",
        "b2d_t": "Birleşik Üretici Amaç Fonksiyonu",
        "b2d_eq": "$\\mathcal{L}_G = \\mathcal{L}_{\\mathrm{adv}} + \\lambda\\,\\mathcal{L}_{\\mathrm{phys}}$   ($\\lambda = 0,5$)",
        "b2d_sub": "3 Tohum × 10 Kat · RTX 5070 · $\\nabla_\\theta$ doğrudan $G$’yi günceller",
        "b2e_t": "Doğrulanmış 3 Tohumlu Kalite (Post-Hoc Kopyasız)",
        "b2e_l1": "Kor. MAE −%71,3 · HR–HL −%79,0 · P–V Artık −%69,1",
        "b2e_l2": "%100 Benzersiz · %0 Kopya  (SMOTE: %52,5 kopya)",
        "b2f_txt": "Genişletme: Aynı eğitim-içi PhysicsSensorLoss, DifferentiableQuantileInverse ($7,8\\times 10^{-5}$ uyum) ile TabDDPM-Q-Phys’i (4.096 adım) de eğitir;\neğitim $\\hat{x}_0$ fizik kaybını yarıya indirir (1,951 → 0,460) ve 3 tohumlu F1 standart sapmasını daraltır (0,98 → 0,09 puan Std; 1,15 → 0,46 puan Opt).",
        "s3_hdr": "AŞAMA 3 · Sınıflandırıcı & Doğrulama Kaskadı",
        "b3a_title": "Dengelenmiş Eğitim & Ağaç Modelleri",
        "b3a_l1": "Gerçek Eğitim + Tam Sayılı Sentetik Pozitif (%50/%50)",
        "b3a_pills": ("RF (100)", "XGBoost", "LightGBM"),
        "b3a_l2": "Optimize 3-tohum F1, SMOTE’u geçer (+1,09–2,39 puan)",
        "b3b_title": "Yalnızca Doğrulama Kalibrasyonu (LOCO)",
        "b3b_badge": "SIFIR TEST SIZINTISI · Test Öncesi Kilitli Politika",
        "b3b_body": "• Doğrulama katında guard0.8 kurulumu (eğitim ref.)\n• Çift etiket negatifleri: $y[t]=0 \\vee y[t+1]=0$\n• Sınır: Doğr. Max FPR ≤ %0,90 (+%0,15 ek)\n• Birleşik seçim: TabDDPM-Q-Phys min + 0,08",
        "b3c_title": "Ayrık Test + guard0.8 Kaskadı",
        "b3c_eq": "Nihai Alarm  =  guard0.8  ∨  ($s_{\\mathrm{test}} > \\tau_{\\mathrm{va}}$)",
        "b3c_body": "• 4 mod × etiket rejiminde de En Yüksek FPR < %1,0\n• Standart (s=0 / s=1): %0,466 / %0,605 (GEÇTİ)\n• Optimize (s=0 / s=1): %0,811 / %0,908 (GEÇTİ)\n• 5.000 tekrarlı eşleştirilmiş çevrim bootstrap CI",
        "arrow_syn": "Sentetik\nPozitifler",
        "bus_tr": "Yalnızca Eğitim",
        "bus_va": "Doğrulama Katı Hattı  (Üreticiye veya PhysicsSensorLoss’a HİÇ girmez — yalnızca Doğrulama Kalibrasyonuna girer)",
        "bus_te": "Ayrık Test Katı Hattı  (eğitim, fizik kaybı kurulumu ve politika/eşik seçimi boyunca kesinlikle sıfır erişim)",
    },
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
    p0: tuple,
    p1: tuple,
    *,
    color: str = "#1E3A5F",
    lw: float = 1.6,
    ls: str = "-",
    rad: float = 0.0,
    mutation: float = 12.0,
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=mutation,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def render_diagram(lang: str, out_files: list[Path]) -> None:
    T = TEXTS[lang]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig, ax = plt.subplots(figsize=(17.0, 9.0), dpi=300)
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    # --- TOP TITLE BANNER ---
    ax.text(
        50.0,
        56.2,
        T["title"],
        ha="center",
        va="center",
        fontsize=13.3,
        fontweight="bold",
        color=PALETTE["navy_dark"],
    )
    ax.text(
        50.0,
        53.8,
        T["subtitle"],
        ha="center",
        va="center",
        fontsize=8.85,
        color=PALETTE["slate_mid"],
    )
    ax.plot([1.2, 98.8], [52.4, 52.4], color=PALETTE["slate_border"], linewidth=0.9)

    # =========================================================================
    # STAGE 1: LEAKAGE-FREE DATA PREPARATION (x: 1.2 .. 24.0, y: 6.2 .. 51.2)
    # =========================================================================
    add_header_box(
        ax, 1.2, 6.2, 22.8, 45.0, 3.2, T["s1_hdr"],
        fc=PALETTE["amber_tint"], ec=PALETTE["amber"], hdr_fc=PALETTE["amber"],
        lw=1.4, title_fs=9.2, zorder=1,
    )

    # Box 1A: 18-Channel HRSS
    add_header_box(
        ax, 2.1, 37.8, 21.0, 9.1, 2.4, T["b1a_title"],
        fc=PALETTE["white"], ec=PALETTE["navy"], hdr_fc=PALETTE["navy"],
        lw=1.1, title_fs=8.5, zorder=2,
    )
    ax.text(12.6, 43.3, T["b1a_l1"], ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)
    add_box(ax, 3.0, 40.3, 19.2, 2.0, fc=PALETTE["blue_soft"], ec=PALETTE["blue_border"], lw=0.8, rounding=0.4, zorder=3)
    ax.text(12.6, 41.3, T["b1a_l2"], ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["blue"], zorder=4)
    ax.text(12.6, 39.0, T["b1a_l3"], ha="center", va="center", fontsize=7.3, style="italic", color=PALETTE["slate_mid"], zorder=4)

    add_arrow(ax, (12.6, 37.8), (12.6, 35.6), color=PALETTE["navy"], lw=1.5)

    # Box 1B: Integer Sanitization
    add_header_box(
        ax, 2.1, 26.8, 21.0, 8.7, 2.4, T["b1b_title"],
        fc=PALETTE["white"], ec=PALETTE["amber"], hdr_fc="#D97706",
        lw=1.1, title_fs=8.5, zorder=2,
    )
    ax.text(2.9, 30.0, T["b1b_body"], ha="left", va="center", fontsize=7.45, linespacing=1.45, color=PALETTE["slate"], zorder=4)

    add_arrow(ax, (12.6, 26.8), (12.6, 24.6), color=PALETTE["navy"], lw=1.5)

    # Box 1C: 5-Fold Cycle-Grouped Split
    add_header_box(
        ax, 2.1, 7.4, 21.0, 17.1, 2.4, T["b1c_title"],
        fc=PALETTE["white"], ec=PALETTE["navy"], hdr_fc=PALETTE["navy"],
        lw=1.1, title_fs=8.3, zorder=2,
    )
    ax.text(12.6, 20.8, T["b1c_sub"], ha="center", va="center", fontsize=7.15, color=PALETTE["slate_mid"], zorder=4)

    add_box(ax, 2.9, 16.0, 19.4, 3.2, fc=PALETTE["blue_soft"], ec=PALETTE["blue"], lw=1.0, rounding=0.45, zorder=3)
    ax.text(12.6, 17.6, T["split_tr"], ha="center", va="center", fontsize=7.15, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)

    add_box(ax, 2.9, 12.1, 19.4, 3.2, fc=PALETTE["amber_pill"], ec=PALETTE["amber"], lw=1.0, rounding=0.45, zorder=3)
    ax.text(12.6, 13.7, T["split_va"], ha="center", va="center", fontsize=7.15, fontweight="bold", color="#78350F", zorder=4)

    add_box(ax, 2.9, 8.2, 19.4, 3.2, fc=PALETTE["slate_soft"], ec=PALETTE["slate_mid"], lw=1.0, rounding=0.45, zorder=3)
    ax.text(12.6, 9.8, T["split_te"], ha="center", va="center", fontsize=7.15, fontweight="bold", color=PALETTE["slate"], zorder=4)

    # =========================================================================
    # STAGE 2: PROPOSED DGOT-PHYS (x: 27.4 .. 71.2, y: 6.2 .. 51.2)
    # =========================================================================
    add_header_box(
        ax, 27.4, 6.2, 43.8, 45.0, 3.2, T["s2_hdr"],
        fc=PALETTE["teal_soft"], ec=PALETTE["teal"], hdr_fc=PALETTE["teal"],
        lw=2.0, ls="--", title_fs=9.5, zorder=1,
    )

    # Box 2A: DGOT Backbone (top-left inside Stage 2)
    add_header_box(
        ax, 29.7, 36.1, 19.1, 10.8, 2.4, T["b2a_title"],
        fc=PALETTE["white"], ec=PALETTE["navy"], hdr_fc=PALETTE["navy"],
        lw=1.15, title_fs=8.1, zorder=2,
    )
    ax.text(30.4, 40.3, T["b2a_body"], ha="left", va="center", fontsize=7.4, linespacing=1.45, color=PALETTE["slate"], zorder=4)

    # Arrow 2A -> 2B
    add_arrow(ax, (48.8, 41.5), (50.8, 41.5), color=PALETTE["blue"], lw=1.7)

    # Box 2B: Dual-View Positive Pass (top-right inside Stage 2)
    add_header_box(
        ax, 50.8, 36.1, 19.4, 10.8, 2.4, T["b2b_title"],
        fc=PALETTE["white"], ec=PALETTE["blue"], hdr_fc=PALETTE["blue"],
        lw=1.15, title_fs=7.95, zorder=2,
    )
    add_box(ax, 51.7, 41.6, 17.6, 2.3, fc=PALETTE["blue_soft"], ec=PALETTE["blue_border"], lw=0.85, rounding=0.4, zorder=3)
    ax.text(60.5, 42.75, T["b2b_p1"], ha="center", va="center", fontsize=7.55, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)

    add_box(ax, 51.7, 38.8, 17.6, 2.3, fc=PALETTE["blue_soft"], ec=PALETTE["blue_border"], lw=0.85, rounding=0.4, zorder=3)
    ax.text(60.5, 39.95, T["b2b_p2"], ha="center", va="center", fontsize=7.55, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)

    ax.text(60.5, 37.3, T["b2b_foot"], ha="center", va="center", fontsize=7.55, color=PALETTE["teal_dark"], zorder=4)

    # Arrow 2B -> 2C
    add_arrow(ax, (60.5, 36.1), (60.5, 33.4), color=PALETTE["teal"], lw=1.7)
    ax.text(61.2, 34.75, T["inv_lbl"], ha="left", va="center", fontsize=7.05, style="italic", color=PALETTE["teal_dark"], zorder=6)

    # Box 2C: Differentiable PhysicsSensorLoss (middle full-width inside Stage 2)
    add_header_box(
        ax, 29.7, 19.4, 40.5, 13.9, 2.5, T["b2c_hdr"],
        fc=PALETTE["white"], ec=PALETTE["teal"], hdr_fc=PALETTE["teal_chip"], hdr_tc=PALETTE["teal_dark"],
        lw=1.4, title_fs=8.3, zorder=2,
    )

    # 5 Physics Loss Sub-Chips (3 top, 2 bottom)
    chips_top = [
        (30.45, 25.4, 12.55, 4.7, T["c1_t"], T["c1_b"]),
        (43.65, 25.4, 12.55, 4.7, T["c2_t"], T["c2_b"]),
        (56.85, 25.4, 12.55, 4.7, T["c3_t"], T["c3_b"]),
    ]
    for cx, cy, cw, ch, ct, cb in chips_top:
        add_box(ax, cx, cy, cw, ch, fc=PALETTE["teal_soft"], ec=PALETTE["teal"], lw=0.95, rounding=0.45, zorder=3)
        ax.text(cx + cw / 2.0, cy + ch - 1.15, ct, ha="center", va="center", fontsize=7.55, fontweight="bold", color=PALETTE["teal_dark"], zorder=4)
        ax.text(cx + cw / 2.0, cy + 1.55, cb, ha="center", va="center", fontsize=7.1, linespacing=1.25, color=PALETTE["slate"], zorder=4)

    chips_bot = [
        (30.45, 20.3, 19.05, 4.2, T["c4_t"], T["c4_b"]),
        (50.35, 20.3, 19.05, 4.2, T["c5_t"], T["c5_b"]),
    ]
    for cx, cy, cw, ch, ct, cb in chips_bot:
        add_box(ax, cx, cy, cw, ch, fc=PALETTE["teal_soft"], ec=PALETTE["teal"], lw=0.95, rounding=0.45, zorder=3)
        ax.text(cx + cw / 2.0, cy + ch - 1.15, ct, ha="center", va="center", fontsize=7.55, fontweight="bold", color=PALETTE["teal_dark"], zorder=4)
        ax.text(cx + cw / 2.0, cy + 1.25, cb, ha="center", va="center", fontsize=7.1, color=PALETTE["slate"], zorder=4)

    # Arrow 2C -> 2D (L_phys)
    add_arrow(ax, (39.5, 19.4), (39.5, 17.3), color=PALETTE["teal"], lw=1.7)
    ax.text(40.2, 18.35, "$\\mathcal{L}_{\\mathrm{phys}}$", ha="left", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["teal_dark"], zorder=6)

    # Route L_adv cleanly inside Stage 2 left inner lane (x = 28.55, well inside Stage 2 border at 27.4)
    ax.plot([29.7, 28.55, 28.55], [38.0, 38.0, 14.4], color=PALETTE["navy"], linewidth=1.35, linestyle="--", zorder=5)
    add_arrow(ax, (28.55, 14.4), (29.7, 14.4), color=PALETTE["navy"], lw=1.35, ls="--", mutation=10.0, zorder=6)
    ax.text(
        28.55, 34.4, "$\\mathcal{L}_{\\mathrm{adv}}$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor=PALETTE["white"], edgecolor=PALETTE["navy"], linewidth=0.7),
        zorder=7,
    )

    # Box 2D: Joint Generator Objective (bottom-left inside Stage 2)
    add_box(ax, 29.7, 11.4, 19.8, 5.8, fc=PALETTE["navy"], ec=PALETTE["navy_dark"], lw=1.2, rounding=0.55, zorder=3)
    ax.text(39.6, 15.85, T["b2d_t"], ha="center", va="center", fontsize=7.55, fontweight="bold", color="#BFDBFE", zorder=4)
    ax.text(39.6, 14.05, T["b2d_eq"], ha="center", va="center", fontsize=8.85, fontweight="bold", color=PALETTE["white"], zorder=4)
    ax.text(39.6, 12.32, T["b2d_sub"], ha="center", va="center", fontsize=6.7, color="#E2E8F0", zorder=4)

    # Box 2E: Verified 3-Seed Fidelity Badge (bottom-right inside Stage 2)
    add_box(ax, 50.4, 11.4, 19.8, 5.8, fc=PALETTE["emerald_soft"], ec=PALETTE["emerald"], lw=1.2, rounding=0.55, zorder=3)
    ax.text(60.3, 15.85, T["b2e_t"], ha="center", va="center", fontsize=7.45, fontweight="bold", color="#065F46", zorder=4)
    ax.text(60.3, 14.05, T["b2e_l1"], ha="center", va="center", fontsize=7.15, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)
    ax.text(60.3, 12.35, T["b2e_l2"], ha="center", va="center", fontsize=7.0, color="#065F46", zorder=4)

    # Box 2F: TabDDPM-Q-Phys extension strip (bottom full-width inside Stage 2)
    add_box(ax, 29.7, 7.2, 40.5, 3.4, fc=PALETTE["blue_soft"], ec=PALETTE["blue_border"], lw=0.95, rounding=0.45, zorder=3)
    ax.text(49.95, 8.9, T["b2f_txt"], ha="center", va="center", fontsize=6.65, linespacing=1.35, color=PALETTE["navy_dark"], zorder=4)

    # =========================================================================
    # STAGE 3: DOWNSTREAM & VALIDATION-ONLY CASCADE (x: 75.8 .. 98.8, y: 6.2 .. 51.2)
    # =========================================================================
    add_header_box(
        ax, 75.8, 6.2, 23.0, 45.0, 3.2, T["s3_hdr"],
        fc=PALETTE["navy_soft"], ec=PALETTE["navy"], hdr_fc=PALETTE["navy"],
        lw=1.4, title_fs=9.0, zorder=1,
    )

    # Box 3A: Equalized Train & Tree Classifiers
    add_header_box(
        ax, 76.7, 36.2, 21.2, 10.7, 2.4, T["b3a_title"],
        fc=PALETTE["white"], ec=PALETTE["navy"], hdr_fc=PALETTE["navy"],
        lw=1.1, title_fs=8.25, zorder=2,
    )
    ax.text(87.3, 43.1, T["b3a_l1"], ha="center", va="center", fontsize=7.25, fontweight="bold", color=PALETTE["slate"], zorder=4)
    pxs = [77.6, 84.3, 91.0]
    for px, plbl in zip(pxs, T["b3a_pills"]):
        add_box(ax, px, 39.8, 6.0, 2.2, fc=PALETTE["blue_soft"], ec=PALETTE["blue"], lw=0.9, rounding=0.4, zorder=3)
        ax.text(px + 3.0, 40.9, plbl, ha="center", va="center", fontsize=7.25, fontweight="bold", color=PALETTE["navy_dark"], zorder=4)
    ax.text(87.3, 37.8, T["b3a_l2"], ha="center", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["teal_dark"], zorder=4)

    add_arrow(ax, (87.3, 36.2), (87.3, 34.0), color=PALETTE["navy"], lw=1.5)

    # Box 3B: Validation-Only Calibration
    add_header_box(
        ax, 76.7, 21.3, 21.2, 12.6, 2.4, T["b3b_title"],
        fc=PALETTE["amber_soft"], ec=PALETTE["amber"], hdr_fc=PALETTE["amber"],
        lw=1.25, title_fs=8.25, zorder=2,
    )
    add_box(ax, 77.6, 28.9, 19.4, 2.0, fc=PALETTE["amber_pill"], ec=PALETTE["amber"], lw=0.8, rounding=0.35, zorder=3)
    ax.text(87.3, 29.9, T["b3b_badge"], ha="center", va="center", fontsize=6.8, fontweight="bold", color="#78350F", zorder=4)
    ax.text(77.5, 25.1, T["b3b_body"], ha="left", va="center", fontsize=7.0, linespacing=1.42, color=PALETTE["slate"], zorder=4)

    add_arrow(ax, (87.3, 21.3), (87.3, 19.1), color=PALETTE["teal"], lw=1.6)

    # Box 3C: Held-Out Test + guard0.8 Cascade
    add_header_box(
        ax, 76.7, 7.4, 21.2, 11.6, 2.4, T["b3c_title"],
        fc=PALETTE["white"], ec=PALETTE["teal"], hdr_fc=PALETTE["teal"],
        lw=1.25, title_fs=8.25, zorder=2,
    )
    add_box(ax, 77.6, 14.0, 19.4, 2.0, fc=PALETTE["emerald_soft"], ec=PALETTE["emerald"], lw=0.85, rounding=0.35, zorder=3)
    ax.text(87.3, 15.0, T["b3c_eq"], ha="center", va="center", fontsize=7.25, fontweight="bold", color="#065F46", zorder=4)
    ax.text(77.5, 10.6, T["b3c_body"], ha="left", va="center", fontsize=6.9, linespacing=1.42, color=PALETTE["slate"], zorder=4)

    # =========================================================================
    # CLEAN INTER-STAGE ROUTING & ZERO-CROSSING ANTI-LEAKAGE BUSES
    # =========================================================================

    # 1. Train Fold -> Stage 2 (goes right at y=17.6, then UP in gap x=25.7)
    ax.plot([22.3, 25.7, 25.7], [17.6, 17.6, 41.5], color=PALETTE["blue"], linewidth=1.75, zorder=5)
    add_arrow(ax, (25.7, 41.5), (29.7, 41.5), color=PALETTE["blue"], lw=1.75)
    add_arrow(ax, (25.7, 26.3), (29.7, 26.3), color=PALETTE["teal"], lw=1.75)
    ax.text(
        25.7, 33.8, T["bus_tr"], ha="center", va="center", fontsize=6.85, fontweight="bold", color=PALETTE["blue"],
        rotation=90,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PALETTE["white"], edgecolor=PALETTE["blue"], linewidth=0.8),
        zorder=7,
    )

    # 2. Stage 2 -> Stage 3 (Synthetic Positives; wide 4.6-unit gap 71.2..75.8, centered at 73.5)
    add_arrow(ax, (70.2, 41.5), (76.7, 41.5), color=PALETTE["navy"], lw=1.9)
    ax.text(
        73.5, 44.3, T["arrow_syn"], ha="center", va="center", fontsize=6.75, fontweight="bold", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PALETTE["white"], edgecolor=PALETTE["navy"], linewidth=0.8),
        zorder=7,
    )

    # 3. Val Fold Bus (exits RIGHT of Val pill at y=13.7, drops cleanly in gap x=25.7 -> y=4.1 -> x=73.5 -> Box 3B; ZERO crossing!)
    ax.plot([22.3, 25.7, 25.7, 73.5, 73.5], [13.7, 13.7, 4.1, 4.1, 27.6], color=PALETTE["amber"], linewidth=1.6, linestyle="--", zorder=5)
    add_arrow(ax, (73.5, 27.6), (76.7, 27.6), color=PALETTE["amber"], lw=1.6, ls="--")
    ax.text(
        49.6, 4.1, f"  {T['bus_va']}  ", ha="center", va="center", fontsize=7.25, fontweight="bold", color="#78350F",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["amber_pill"], edgecolor=PALETTE["amber"], linewidth=0.9),
        zorder=7,
    )

    # 4. Held-Out Test Fold Bus (exits BOTTOM center of Test pill x=12.6 -> y=1.5 -> x=87.3 -> Box 3C; ZERO crossing!)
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
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    en_pdf = FIG_DIR / "fig_dgot_phys_architecture.pdf"
    en_svg = FIG_DIR / "fig_dgot_phys_architecture.svg"
    en_png = FIG_DIR / "fig_dgot_phys_architecture.png"
    render_diagram("en", [en_pdf, en_svg, en_png])

    tr_pdf = FIG_DIR / "fig_dgot_phys_architecture_tr.pdf"
    tr_png = FIG_DIR / "fig_dgot_phys_architecture_tr.png"
    render_diagram("tr", [tr_pdf, tr_png])

    # Copy requested deliverables to Downloads
    shutil.copy2(en_png, DOWNLOADS / "DGOT_Phys_Architecture_EN.png")
    shutil.copy2(en_pdf, DOWNLOADS / "DGOT_Phys_Architecture_EN.pdf")
    shutil.copy2(tr_png, DOWNLOADS / "DGOT_Phys_Mimari_Sema_TR.png")

    for p in (
        en_pdf, en_svg, en_png, tr_pdf, tr_png,
        DOWNLOADS / "DGOT_Phys_Architecture_EN.png",
        DOWNLOADS / "DGOT_Phys_Architecture_EN.pdf",
        DOWNLOADS / "DGOT_Phys_Mimari_Sema_TR.png",
    ):
        assert p.exists() and p.stat().st_size > 1000, f"Missing/tiny output: {p}"
        print(f"OK {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
