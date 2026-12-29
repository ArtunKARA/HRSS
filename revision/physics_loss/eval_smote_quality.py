"""Multi-seed SMOTE synthetic quality evaluation and 5-method comparison table generator.

Evaluates SMOTE synthetic positive samples under the exact HRSS cycle-grouped
protocol used for DGOT and TabDDPM-Q (10 preserved group folds x 3 independent
seeds, 18 integer-rounded sensor channels, equalized training balance, and the
canonical `quality.py:evaluate_quality` evaluator).

Outputs:
  - revision/physics_loss/reports/smote_quality_multiseed.csv
  - revision/physics_loss/reports/smote_quality_multiseed.json
  - revision/physics_loss/tables/table_physics_quality_5methods.{csv,md,tex}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import (  # noqa: E402
    DRIVE_TRIPLETS,
    FOLDS,
    MODES,
    REPORTS_DIR,
    SEED_IDS,
    SENSOR_BLOCKS,
    TABLES_DIR,
    FoldCase,
    fold_seed,
    iter_cases,
)
from physics_loss import PhysicsSensorLoss  # noqa: E402
from quality import _corr_matrix, _unseen_rate, evaluate_quality  # noqa: E402

QUALITY_METRICS: Tuple[str, ...] = (
    "corr_mae",
    "hr_hl_corr_mae",
    "pv_residual_mae",
    "pv_manifold_dist",
    "wasserstein_pos",
    "unseen_pair_pos",
    "unseen_pair_all",
    "unseen_rail_pairs_pos",
    "worst_block_pos",
    "unseen_rails_pos",
    "zero_activity_mismatch",
    "rail_gap_gt10",
    "unique_ratio",
    "copy_positive",
    "copy_train",
    "median_nearest_pos",
    "pv_residual_mae_real",
)

TABLE_METRICS_CORE: Tuple[Tuple[str, str, str], ...] = (
    ("corr_mae", "Correlation MAE", "float4"),
    ("hr_hl_corr_mae", "HR--HL correlation MAE", "float4"),
    ("pv_residual_mae", "Power--voltage residual MAE", "float4"),
    ("unique_ratio", "Unique samples", "pct2"),
    ("copy_positive", "Exact positive-sample copies", "pct2"),
)

TABLE_METRICS_EXTENDED: Tuple[Tuple[str, str, str], ...] = (
    ("pv_manifold_dist", "Power--voltage manifold distance", "float4"),
    ("wasserstein_pos", "Marginal Wasserstein distance", "float4"),
    ("unseen_pair_pos", "Unseen P--V pairs (pos.)", "pct2"),
    ("unseen_rails_pos", "Unseen HR--HL rail blocks (pos.)", "pct2"),
)

METHOD_ORDER: Tuple[Tuple[str, str], ...] = (
    ("smote", "SMOTE"),
    ("dgot_base", "DGOT"),
    ("dgot_phys", "DGOT-Phys"),
    ("tabddpm_base", "TabDDPM-Q"),
    ("tabddpm_phys", "TabDDPM-Q-Phys"),
)


def generate_smote_samples(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_gen: int,
    seed: int,
    *,
    k_neighbors: int = 5,
    round_int: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Generate synthetic positive samples via k-NN linear segment interpolation.

    Matches `revision/experiment.py:augment(..., "smote")` and
    `revision/diffusion/compare.py:tabular` with configurable RNG seed.
    """
    pos = x_train[y_train == 1]
    assert len(pos) > k_neighbors, f"Insufficient positive rows ({len(pos)}) for k={k_neighbors}."

    rng = np.random.default_rng(int(seed))
    neighbors = NearestNeighbors(n_neighbors=k_neighbors).fit(pos).kneighbors(return_distance=False)
    i = rng.integers(len(pos), size=n_gen)
    j = neighbors[i, rng.integers(k_neighbors, size=n_gen)]
    alpha = rng.random((n_gen, 1))
    raw = pos[i] + alpha * (pos[j] - pos[i])

    diag = {
        "train_pos_duplicate_rate": float(1.0 - len(set(map(tuple, pos))) / len(pos)),
        "identical_neighbor_pair_rate": float(np.mean(np.all(pos[i] == pos[j], axis=1))),
        "raw_fractional_row_rate": float(np.mean(np.any(np.abs(raw - np.rint(raw)) > 1e-8, axis=1))),
    }
    samples = np.rint(raw) if round_int else raw.astype(np.float64)
    return samples, diag


def generate_imblearn_smote_samples(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_gen: int,
    seed: int,
    *,
    k_neighbors: int = 5,
    round_int: bool = True,
) -> np.ndarray:
    """Generate synthetic positives with `imblearn.over_sampling.SMOTE` for cross-validation."""
    from imblearn.over_sampling import SMOTE

    smote = SMOTE(k_neighbors=k_neighbors, random_state=int(seed))
    x_res, y_res = smote.fit_resample(x_train, y_train)
    raw = np.asarray(x_res[len(x_train) :], dtype=np.float64)
    assert raw.shape == (n_gen, 18) and np.all(y_res[len(x_train) :] == 1)
    return np.rint(raw) if round_int else raw


def evaluate_quality_continuous(
    x_train: np.ndarray,
    y_train: np.ndarray,
    z_syn: np.ndarray,
    *,
    physics_module: PhysicsSensorLoss | None = None,
) -> Dict[str, float]:
    """Identical metric formulas to `quality.py:evaluate_quality` without the integer assertion.

    Used exclusively to quantify the sensitivity of unrounded float64 SMOTE rows
    relative to the integer-rounded benchmark protocol.
    """
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=int)
    z = np.asarray(z_syn, dtype=np.float64)
    assert x_tr.ndim == 2 and x_tr.shape[1] == 18
    assert z.ndim == 2 and z.shape[1] == 18 and np.isfinite(z).all()

    pos = x_tr[y_tr == 1]
    std_tr = np.maximum(x_tr.std(axis=0), 1.0)
    std_pos = np.maximum(pos.std(axis=0), 1.0)
    scales_tr = np.maximum(np.ptp(x_tr, axis=0), 1.0)

    unseen_pv_pos = float(np.mean([
        _unseen_rate(pos[:, [pw, v]], z[:, [pw, v]]) for _, pw, v in DRIVE_TRIPLETS
    ]))
    unseen_pv_all = float(np.mean([
        _unseen_rate(x_tr[:, [pw, v]], z[:, [pw, v]]) for _, pw, v in DRIVE_TRIPLETS
    ]))
    unseen_rail_pairs_pos = float(np.mean([
        _unseen_rate(pos[:, [pw, v]], z[:, [pw, v]]) for _, pw, v in DRIVE_TRIPLETS[4:]
    ]))
    worst_block_pos = float(max(_unseen_rate(pos[:, b], z[:, b]) for b in SENSOR_BLOCKS))
    unseen_rails_pos = _unseen_rate(pos[:, 12:18], z[:, 12:18])

    c_pos = _corr_matrix(pos)
    c_syn = _corr_matrix(z)
    corr_mae = float(np.abs(c_pos - c_syn).mean())
    hr_hl_corr_mae = float(np.abs(c_pos[12:18, 12:18] - c_syn[12:18, 12:18]).mean())

    if physics_module is None:
        physics_module = PhysicsSensorLoss.from_train_fold(x_tr, y_tr, device="cpu")
    pv_residual_mae, _ = physics_module.predict_pv_residuals_np(z)
    pv_residual_mae_real, _ = physics_module.predict_pv_residuals_np(pos)

    pv_dists = []
    zero_mismatches = []
    for _, pw, v in DRIVE_TRIPLETS:
        uniq_pos = np.unique(pos[:, [pw, v]], axis=0)
        s_pv = std_pos[[pw, v]]
        tree = cKDTree(uniq_pos / s_pv)
        d_nn, _ = tree.query(z[:, [pw, v]] / s_pv, k=1)
        pv_dists.append(float(np.mean(d_nn)))
        zero_mismatches.append(float(np.mean((z[:, pw] == 0) != (z[:, v] == 0))))
    pv_manifold_dist = float(np.mean(pv_dists))
    zero_activity_mismatch = float(np.mean(zero_mismatches))

    rail_gap_gt10 = float(np.mean(np.abs(z[:, 12] - z[:, 15]) > 10.0))
    rail_gap_gt10_real = float(np.mean(np.abs(pos[:, 12] - pos[:, 15]) > 10.0))

    keys = list(map(tuple, z))
    pos_rows = set(map(tuple, pos))
    tr_rows = set(map(tuple, x_tr))
    unique_ratio = float(len(set(keys)) / len(keys))
    copy_positive = float(np.mean([row in pos_rows for row in keys]))
    copy_train = float(np.mean([row in tr_rows for row in keys]))

    pos_tree = cKDTree(pos / std_tr)
    median_nearest_pos = float(np.median(pos_tree.query(z / std_tr, k=1)[0]))
    wasserstein_pos = float(np.mean([
        wasserstein_distance(u, v) / s for u, v, s in zip(pos.T, z.T, scales_tr)
    ]))

    return dict(
        n_samples=int(len(z)),
        unseen_pair_pos=unseen_pv_pos,
        unseen_pair_all=unseen_pv_all,
        unseen_rail_pairs_pos=unseen_rail_pairs_pos,
        worst_block_pos=worst_block_pos,
        unseen_rails_pos=unseen_rails_pos,
        corr_mae=corr_mae,
        hr_hl_corr_mae=hr_hl_corr_mae,
        pv_residual_mae=float(pv_residual_mae),
        pv_residual_mae_real=float(pv_residual_mae_real),
        pv_manifold_dist=pv_manifold_dist,
        zero_activity_mismatch=zero_activity_mismatch,
        rail_gap_gt10=rail_gap_gt10,
        rail_gap_gt10_real=rail_gap_gt10_real,
        unique_ratio=unique_ratio,
        copy_positive=copy_positive,
        copy_train=copy_train,
        median_nearest_pos=median_nearest_pos,
        wasserstein_pos=wasserstein_pos,
    )


def aggregate_multiseed(df: pd.DataFrame, metrics: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Compute across-seed mean, SD (ddof=1), min, max of 10-fold seed means."""
    per_seed = df.groupby("seed_id", as_index=False)[list(metrics)].mean()
    out: Dict[str, Dict[str, float]] = {}
    for m in metrics:
        vals = per_seed[m].to_numpy(dtype=np.float64)
        all_vals = df[m].to_numpy(dtype=np.float64)
        out[m] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "sd_all_runs": float(np.std(all_vals, ddof=1)) if len(all_vals) > 1 else 0.0,
            "per_seed": {str(int(s)): float(v) for s, v in zip(per_seed["seed_id"], vals)},
        }
    return out


def run_smote_evaluation(
    cases: Sequence[FoldCase],
    seeds: Sequence[int],
    k_neighbors: int = 5,
    run_sensitivity: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Evaluate SMOTE across all (seed_id, mode, fold) combinations and optional sensitivity arms."""
    physics_cache: Dict[Tuple[str, int], PhysicsSensorLoss] = {}
    for case in cases:
        physics_cache[(case.mode, case.fold)] = PhysicsSensorLoss.from_train_fold(
            case.x_train, case.y_train, device="cpu"
        )

    rows: List[Dict[str, object]] = []
    unrounded_rows: List[Dict[str, object]] = []
    imblearn_rows: List[Dict[str, object]] = []

    has_imblearn = False
    if run_sensitivity:
        try:
            import imblearn  # noqa: F401
            has_imblearn = True
        except ImportError:
            has_imblearn = False

    for seed_id in seeds:
        for case in cases:
            seed = fold_seed(case.mode, case.fold, seed_id)
            phys_mod = physics_cache[(case.mode, case.fold)]
            t0 = time.monotonic()

            z_raw, diag = generate_smote_samples(
                case.x_train,
                case.y_train,
                case.n_gen,
                seed,
                k_neighbors=k_neighbors,
                round_int=False,
            )
            z_rnd = np.rint(z_raw)
            lo = case.x_train.min(axis=0)
            hi = case.x_train.max(axis=0)
            assert np.all((z_rnd >= lo) & (z_rnd <= hi)), "SMOTE convex interpolation exceeded training bounds."

            q_rnd = evaluate_quality(case.x_train, case.y_train, z_rnd, physics_module=phys_mod)
            elapsed = time.monotonic() - t0
            rows.append({
                "mode": case.mode,
                "fold": int(case.fold),
                "variant": "smote",
                "seed_id": int(seed_id),
                "seed": int(seed),
                "k_neighbors": int(k_neighbors),
                "seconds": float(elapsed),
                **diag,
                **q_rnd,
            })

            if run_sensitivity:
                q_raw = evaluate_quality_continuous(case.x_train, case.y_train, z_raw, physics_module=phys_mod)
                unrounded_rows.append({
                    "mode": case.mode,
                    "fold": int(case.fold),
                    "variant": "smote_unrounded",
                    "seed_id": int(seed_id),
                    "seed": int(seed),
                    **diag,
                    **q_raw,
                })
                if has_imblearn:
                    z_imb = generate_imblearn_smote_samples(
                        case.x_train,
                        case.y_train,
                        case.n_gen,
                        seed,
                        k_neighbors=k_neighbors,
                        round_int=True,
                    )
                    q_imb = evaluate_quality(case.x_train, case.y_train, z_imb, physics_module=phys_mod)
                    imblearn_rows.append({
                        "mode": case.mode,
                        "fold": int(case.fold),
                        "variant": "smote_imblearn_rounded",
                        "seed_id": int(seed_id),
                        "seed": int(seed),
                        **q_imb,
                    })

    df_smote = pd.DataFrame(rows)
    diag_cols = ("train_pos_duplicate_rate", "identical_neighbor_pair_rate", "raw_fractional_row_rate")

    payload: Dict[str, object] = {
        "protocol": {
            "k_neighbors": int(k_neighbors),
            "round_int": True,
            "seed_ids": [int(s) for s in seeds],
            "modes": list(MODES),
            "folds": list(FOLDS),
            "seed_formula": "1200 + fold + 100 * MODES.index(mode) + 1000 * seed_id",
            "n_runs": int(len(df_smote)),
        },
        "all_10_folds": aggregate_multiseed(df_smote, QUALITY_METRICS),
        "by_mode": {
            mode: aggregate_multiseed(df_smote[df_smote["mode"] == mode], QUALITY_METRICS)
            for mode in MODES
            if not df_smote[df_smote["mode"] == mode].empty
        },
        "diagnostics": {
            col: float(df_smote[col].mean()) for col in diag_cols
        },
    }

    if run_sensitivity:
        df_unrounded = pd.DataFrame(unrounded_rows)
        sensitivity: Dict[str, object] = {
            "smote_unrounded_float64": aggregate_multiseed(df_unrounded, QUALITY_METRICS),
        }
        if imblearn_rows:
            df_imb = pd.DataFrame(imblearn_rows)
            sensitivity["smote_imblearn_rounded"] = aggregate_multiseed(df_imb, QUALITY_METRICS)

        # Single-seed parity check against revision/diffusion/quality/means.csv (seed=42)
        pilot_rows = []
        for case in cases:
            z_p, _ = generate_smote_samples(
                case.x_train, case.y_train, case.n_gen, seed=42, k_neighbors=k_neighbors, round_int=True
            )
            q_p = evaluate_quality(
                case.x_train, case.y_train, z_p, physics_module=physics_cache[(case.mode, case.fold)]
            )
            pilot_rows.append(q_p)
        df_pilot = pd.DataFrame(pilot_rows)
        sensitivity["pilot_seed42_10fold_mean"] = {
            m: float(df_pilot[m].mean()) for m in QUALITY_METRICS
        }
        payload["sensitivity"] = sensitivity

    return df_smote, payload


def load_diffusion_multiseed_stats(
    quality_folds_path: Path,
    quality_summary_path: Path,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Load and cross-check 3-seed x 10-fold quality metrics for DGOT and TabDDPM-Q variants."""
    df_folds = pd.read_csv(quality_folds_path)
    df_summary = pd.read_csv(quality_summary_path)
    df_summary_all = df_summary[df_summary["scope"] == "all_10_folds"].set_index("variant")

    df_folds = df_folds.rename(columns={"seed": "seed_id"})
    stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    for variant in ("dgot_base", "dgot_phys", "tabddpm_base", "tabddpm_phys"):
        sub = df_folds[df_folds["variant"] == variant]
        assert len(sub) == 30, f"Expected 30 rows for {variant}, got {len(sub)}"
        agg = aggregate_multiseed(sub, QUALITY_METRICS)
        ref = df_summary_all.loc[variant]
        for m in ("corr_mae", "hr_hl_corr_mae", "pv_residual_mae", "pv_manifold_dist", "wasserstein_pos", "unseen_pair_pos", "unseen_rails_pos", "unique_ratio", "copy_positive"):
            assert abs(agg[m]["mean"] - float(ref[f"{m}_mean"])) < 1e-12, f"Mean mismatch for {variant}.{m}"
            assert abs(agg[m]["sd"] - float(ref[f"{m}_std"])) < 1e-12, f"SD mismatch for {variant}.{m}"
        stats[variant] = agg
    return stats


def _fmt_point(val: float, kind: str) -> str:
    if kind == "pct2":
        return f"{100.0 * val:.2f}%"
    return f"{val:.4f}"


def _fmt_pm(mean: float, sd: float, kind: str, latex: bool = False) -> str:
    pm = r" $\pm$ " if latex else " ± "
    if kind == "pct2":
        suffix = r"\%" if latex else "%"
        return f"{100.0 * mean:.2f}{pm}{100.0 * sd:.2f}{suffix}"
    return f"{mean:.4f}{pm}{sd:.4f}"


def _fmt_delta(base_val: float, phys_val: float, kind: str, latex: bool = False) -> str:
    if kind == "pct2":
        diff_pp = 100.0 * (phys_val - base_val)
        if abs(diff_pp) < 0.005:
            return "--"
        sign = "+" if diff_pp > 0 else "-"
        if latex:
            return f"${sign}{abs(diff_pp):.2f}$ pp"
        return f"{sign}{abs(diff_pp):.2f} pp"
    if abs(base_val) < 1e-12:
        return "--"
    rel_pct = 100.0 * (phys_val - base_val) / base_val
    if abs(rel_pct) < 0.05:
        return "--"
    sign = "+" if rel_pct > 0 else "-"
    if latex:
        return f"${sign}{abs(rel_pct):.1f}\\%$"
    return f"{sign}{abs(rel_pct):.1f}%"


def _fmt_latex_point(val: float, kind: str) -> str:
    if kind == "pct2":
        return f"{100.0 * val:.2f}\\%"
    return f"{val:.4f}"


def build_five_method_outputs(
    all_stats: Dict[str, Dict[str, Dict[str, float]]],
    smote_payload: Dict[str, object],
    tables_dir: Path,
) -> pd.DataFrame:
    """Write CSV, Markdown, and LaTeX 5-method synthetic quality tables."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = list(TABLE_METRICS_CORE) + list(TABLE_METRICS_EXTENDED)

    csv_rows: List[Dict[str, object]] = []
    for idx, (key, label, kind) in enumerate(all_metrics):
        section = "core_table13" if idx < len(TABLE_METRICS_CORE) else "extended"
        row: Dict[str, object] = {
            "section": section,
            "metric_key": key,
            "metric_label": label.replace("--", "-"),
            "unit": "proportion" if kind == "pct2" else "scalar",
        }
        for var_key, display in METHOD_ORDER:
            col_prefix = display.lower().replace("-", "_")
            row[f"{col_prefix}_mean"] = all_stats[var_key][key]["mean"]
            row[f"{col_prefix}_sd"] = all_stats[var_key][key]["sd"]

        d_base = all_stats["dgot_base"][key]["mean"]
        d_phys = all_stats["dgot_phys"][key]["mean"]
        t_base = all_stats["tabddpm_base"][key]["mean"]
        t_phys = all_stats["tabddpm_phys"][key]["mean"]

        if kind == "pct2":
            row["dgot_delta"] = 100.0 * (d_phys - d_base)
            row["tabddpm_delta"] = 100.0 * (t_phys - t_base)
            row["delta_unit"] = "percentage_points"
        else:
            row["dgot_delta"] = 100.0 * (d_phys - d_base) / d_base
            row["tabddpm_delta"] = 100.0 * (t_phys - t_base) / t_base
            row["delta_unit"] = "relative_percent"
        csv_rows.append(row)

    df_csv = pd.DataFrame(csv_rows)
    df_csv.to_csv(tables_dir / "table_physics_quality_5methods.csv", index=False)

    pv_real_ref = all_stats["smote"]["pv_residual_mae_real"]["mean"]
    sm_s = all_stats["smote"]
    dg_b = all_stats["dgot_base"]
    dg_p = all_stats["dgot_phys"]
    tb_b = all_stats["tabddpm_base"]
    tb_p = all_stats["tabddpm_phys"]

    md_lines: List[str] = [
        "# Synthetic Positive Sample Quality Across Five Augmentation Methods (Table 13 Expansion)",
        "",
        f"All five methods are evaluated on the exact same 10 cycle-grouped HRSS folds (5 standard + 5 optimized) across 3 independent random seeds (`seed_id in {{0, 1, 2}}`) with integer-rounded 18-channel inputs (`np.rint`), equalized training class balance (`n_gen = len(y_train) - 2 * sum(y_train)`), and the canonical `quality.py:evaluate_quality` evaluator fitted strictly on each fold's training split. Reported standard deviations are sample SDs (`ddof=1`) across the 3 seed-level 10-fold means. Real training-positive `pv_residual_mae` reference across the 10 folds is `{pv_real_ref:.4f}`.",
        "",
        "## 1. Compact Point-Estimate Table (Table 13 Layout)",
        "",
        "| Metric | SMOTE | DGOT | DGOT-Phys | DGOT Δ | TabDDPM-Q | TabDDPM-Q-Phys | TabDDPM-Q Δ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label, kind in TABLE_METRICS_CORE:
        lbl = label.replace("--", "–")
        vals = [_fmt_point(all_stats[v][key]["mean"], kind) for v, _ in METHOD_ORDER]
        d_delta = _fmt_delta(all_stats["dgot_base"][key]["mean"], all_stats["dgot_phys"][key]["mean"], kind)
        t_delta = _fmt_delta(all_stats["tabddpm_base"][key]["mean"], all_stats["tabddpm_phys"][key]["mean"], kind)
        md_lines.append(
            f"| {lbl} | {vals[0]} | {vals[1]} | {vals[2]} | {d_delta} | {vals[3]} | {vals[4]} | {t_delta} |"
        )

    md_lines.extend([
        "",
        "## 2. Full Multi-Seed Mean ± SD Table (3 Seeds × 10 Group Folds)",
        "",
        "| Metric | SMOTE | DGOT | DGOT-Phys | DGOT Δ | TabDDPM-Q | TabDDPM-Q-Phys | TabDDPM-Q Δ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, label, kind in all_metrics:
        lbl = label.replace("--", "–")
        vals = [_fmt_pm(all_stats[v][key]["mean"], all_stats[v][key]["sd"], kind) for v, _ in METHOD_ORDER]
        d_delta = _fmt_delta(all_stats["dgot_base"][key]["mean"], all_stats["dgot_phys"][key]["mean"], kind)
        t_delta = _fmt_delta(all_stats["tabddpm_base"][key]["mean"], all_stats["tabddpm_phys"][key]["mean"], kind)
        md_lines.append(
            f"| {lbl} | {vals[0]} | {vals[1]} | {vals[2]} | {d_delta} | {vals[3]} | {vals[4]} | {t_delta} |"
        )

    diag = smote_payload["diagnostics"]
    sens = smote_payload.get("sensitivity", {})
    unrnd = sens.get("smote_unrounded_float64")
    if unrnd is not None:
        rounding_note = (
            f"Consequently, exact positive-sample copying (`{100.0 * sm_s['copy_positive']['mean']:.2f}%` rounded vs. "
            f"`{100.0 * unrnd['copy_positive']['mean']:.2f}%` unrounded) and reduced uniqueness "
            f"(`{100.0 * sm_s['unique_ratio']['mean']:.2f}%` rounded vs. `{100.0 * unrnd['unique_ratio']['mean']:.2f}%` unrounded) "
            f"are structural properties of local k-NN interpolation on discrete sensor states rather than artifacts of "
            f"`np.rint` integer rounding. Rounding eliminates `{100.0 * diag['raw_fractional_row_rate']:.2f}%` fractional rows "
            f"(preventing decimal-feature leakage) while leaving correlation and residual metrics virtually unchanged."
        )
    else:
        rounding_note = (
            f"Rounding eliminates `{100.0 * diag['raw_fractional_row_rate']:.2f}%` fractional rows "
            f"(preventing decimal-feature leakage)."
        )

    md_lines.extend([
        "",
        "## 3. SMOTE Rounding and Implementation Sensitivity Check",
        "",
        f"In the integer-rounded HRSS training folds, `{100.0 * diag['train_pos_duplicate_rate']:.2f}%` of positive rows are repeated sensor states, so `{100.0 * diag['identical_neighbor_pair_rate']:.2f}%` of SMOTE's `k={smote_payload['protocol']['k_neighbors']}` nearest-neighbor pairs satisfy `pos[i] == pos[j]`. {rounding_note}",
        "",
        "| SMOTE Variant | Corr MAE | HR–HL Corr MAE | P–V Res MAE | P–V Dist | Wasserstein | Unseen P–V (Pos) | Unique | Exact Pos Copy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    def _sens_row(name: str, d: Dict[str, Dict[str, float]], is_scalar: bool = False) -> str:
        if is_scalar:
            return (
                f"| {name} | {d['corr_mae']:.4f} | {d['hr_hl_corr_mae']:.4f} | "
                f"{d['pv_residual_mae']:.4f} | {d['pv_manifold_dist']:.4f} | {d['wasserstein_pos']:.4f} | "
                f"{100.0 * d['unseen_pair_pos']:.2f}% | {100.0 * d['unique_ratio']:.2f}% | {100.0 * d['copy_positive']:.2f}% |"
            )
        return (
            f"| {name} | {_fmt_pm(d['corr_mae']['mean'], d['corr_mae']['sd'], 'float4')} | "
            f"{_fmt_pm(d['hr_hl_corr_mae']['mean'], d['hr_hl_corr_mae']['sd'], 'float4')} | "
            f"{_fmt_pm(d['pv_residual_mae']['mean'], d['pv_residual_mae']['sd'], 'float4')} | "
            f"{_fmt_pm(d['pv_manifold_dist']['mean'], d['pv_manifold_dist']['sd'], 'float4')} | "
            f"{_fmt_pm(d['wasserstein_pos']['mean'], d['wasserstein_pos']['sd'], 'float4')} | "
            f"{_fmt_pm(d['unseen_pair_pos']['mean'], d['unseen_pair_pos']['sd'], 'pct2')} | "
            f"{_fmt_pm(d['unique_ratio']['mean'], d['unique_ratio']['sd'], 'pct2')} | "
            f"{_fmt_pm(d['copy_positive']['mean'], d['copy_positive']['sd'], 'pct2')} |"
        )

    md_lines.append(_sens_row("Benchmark SMOTE (k=5, np.rint, 3 seeds)", smote_payload["all_10_folds"]))
    if "smote_unrounded_float64" in sens:
        md_lines.append(_sens_row("Benchmark SMOTE (k=5, unrounded float64, 3 seeds)", sens["smote_unrounded_float64"]))
    if "smote_imblearn_rounded" in sens:
        md_lines.append(_sens_row("imblearn SMOTE (k=5, np.rint, 3 seeds)", sens["smote_imblearn_rounded"]))
    if "pilot_seed42_10fold_mean" in sens:
        md_lines.append(_sens_row("Benchmark SMOTE (k=5, np.rint, seed=42 pilot)", sens["pilot_seed42_10fold_mean"], is_scalar=True))

    md_lines.extend([
        "",
        "## 4. Technical Interpretation",
        "",
        f"- **SMOTE vs. generative models:** SMOTE achieves low empirical correlation MAE (`{_fmt_pm(sm_s['corr_mae']['mean'], sm_s['corr_mae']['sd'], 'float4')}`), HR–HL correlation MAE (`{_fmt_pm(sm_s['hr_hl_corr_mae']['mean'], sm_s['hr_hl_corr_mae']['sd'], 'float4')}`), power–voltage residual MAE (`{_fmt_pm(sm_s['pv_residual_mae']['mean'], sm_s['pv_residual_mae']['sd'], 'float4')}`, closely tracking the real positive residual `{pv_real_ref:.4f}`), and marginal Wasserstein distance (`{_fmt_pm(sm_s['wasserstein_pos']['mean'], sm_s['wasserstein_pos']['sd'], 'float4')}`) by interpolating linearly along short Euclidean segments between observed training positives. However, this local interpolation incurs substantial memorization and diversity loss: `{_fmt_pm(sm_s['copy_positive']['mean'], sm_s['copy_positive']['sd'], 'pct2')}` of generated rows are exact copies of training positives and only `{_fmt_pm(sm_s['unique_ratio']['mean'], sm_s['unique_ratio']['sd'], 'pct2')}` are unique, while non-duplicate interpolations still produce `{_fmt_pm(sm_s['unseen_pair_pos']['mean'], sm_s['unseen_pair_pos']['sd'], 'pct2')}` unseen positive power–voltage pairs and `{_fmt_pm(sm_s['unseen_rails_pos']['mean'], sm_s['unseen_rails_pos']['sd'], 'pct2')}` unseen 6-channel HR–HL rail blocks.",
        f"- **DGOT vs. DGOT-Phys:** Incorporating `PhysicsSensorLoss` during DGOT training reduces 18×18 correlation MAE by `{abs(100.0 * (dg_p['corr_mae']['mean'] - dg_b['corr_mae']['mean']) / dg_b['corr_mae']['mean']):.1f}%` (`{dg_b['corr_mae']['mean']:.4f} -> {dg_p['corr_mae']['mean']:.4f}`), HR–HL rail correlation MAE by `{abs(100.0 * (dg_p['hr_hl_corr_mae']['mean'] - dg_b['hr_hl_corr_mae']['mean']) / dg_b['hr_hl_corr_mae']['mean']):.1f}%` (`{dg_b['hr_hl_corr_mae']['mean']:.4f} -> {dg_p['hr_hl_corr_mae']['mean']:.4f}`), power–voltage residual MAE by `{abs(100.0 * (dg_p['pv_residual_mae']['mean'] - dg_b['pv_residual_mae']['mean']) / dg_b['pv_residual_mae']['mean']):.1f}%` (`{dg_b['pv_residual_mae']['mean']:.4f} -> {dg_p['pv_residual_mae']['mean']:.4f}`, comparable to the real positive residual `{pv_real_ref:.4f}`), continuous P–V manifold distance by `{abs(100.0 * (dg_p['pv_manifold_dist']['mean'] - dg_b['pv_manifold_dist']['mean']) / dg_b['pv_manifold_dist']['mean']):.1f}%` (`{dg_b['pv_manifold_dist']['mean']:.4f} -> {dg_p['pv_manifold_dist']['mean']:.4f}`), and Wasserstein distance by `{abs(100.0 * (dg_p['wasserstein_pos']['mean'] - dg_b['wasserstein_pos']['mean']) / dg_b['wasserstein_pos']['mean']):.1f}%` (`{dg_b['wasserstein_pos']['mean']:.4f} -> {dg_p['wasserstein_pos']['mean']:.4f}`), while maintaining `{100.0 * dg_p['unique_ratio']['mean']:.2f}%` unique samples and `{100.0 * dg_p['copy_positive']['mean']:.2f}%` exact positive copying.",
        f"- **TabDDPM-Q vs. TabDDPM-Q-Phys:** Although physics regularization reduces training-time `x0_hat` physics loss and lowers discrete unseen P–V pairs (`{100.0 * tb_b['unseen_pair_pos']['mean']:.2f}% -> {100.0 * tb_p['unseen_pair_pos']['mean']:.2f}%`, `{_fmt_delta(tb_b['unseen_pair_pos']['mean'], tb_p['unseen_pair_pos']['mean'], 'pct2')}`) and unseen HR–HL rail blocks (`{100.0 * tb_b['unseen_rails_pos']['mean']:.2f}% -> {100.0 * tb_p['unseen_rails_pos']['mean']:.2f}%`, `{_fmt_delta(tb_b['unseen_rails_pos']['mean'], tb_p['unseen_rails_pos']['mean'], 'pct2')}`), unclipped 64-step stochastic reverse sampling in quantile-normal space accumulates tail drift, yielding modest post-sampling increases in continuous correlation MAE (`{_fmt_delta(tb_b['corr_mae']['mean'], tb_p['corr_mae']['mean'], 'float4')}`), HR–HL correlation MAE (`{_fmt_delta(tb_b['hr_hl_corr_mae']['mean'], tb_p['hr_hl_corr_mae']['mean'], 'float4')}`), and power–voltage residual MAE (`{_fmt_delta(tb_b['pv_residual_mae']['mean'], tb_p['pv_residual_mae']['mean'], 'float4')}`), alongside a minor drop in uniqueness (`{100.0 * tb_b['unique_ratio']['mean']:.2f}% -> {100.0 * tb_p['unique_ratio']['mean']:.2f}%`, `{_fmt_delta(tb_b['unique_ratio']['mean'], tb_p['unique_ratio']['mean'], 'pct2')}`) while preserving `{100.0 * tb_p['copy_positive']['mean']:.2f}%` exact positive copies.",
        "",
    ])
    (tables_dir / "table_physics_quality_5methods.md").write_text("\n".join(md_lines), encoding="utf-8")

    tex_lines: List[str] = [
        "% Compact 5-method expansion of Table 13 (point estimates across 3 seeds x 10 group folds)",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{Synthetic positive-sample quality across five augmentation methods (mean over 3 independent seeds and 10 cycle-grouped folds; $\\Delta$ denotes relative change for continuous errors and percentage-point change for rates relative to each unconstrained baseline).}",
        "\\label{tab:physics_quality}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Metric & SMOTE & DGOT & DGOT-Phys & DGOT $\\Delta$ & TabDDPM-Q & TabDDPM-Q-Phys & TabDDPM-Q $\\Delta$ \\\\",
        "\\midrule",
    ]
    for key, label, kind in TABLE_METRICS_CORE:
        vals = [_fmt_latex_point(all_stats[v][key]["mean"], kind) for v, _ in METHOD_ORDER]
        d_delta = _fmt_delta(all_stats["dgot_base"][key]["mean"], all_stats["dgot_phys"][key]["mean"], kind, latex=True)
        t_delta = _fmt_delta(all_stats["tabddpm_base"][key]["mean"], all_stats["tabddpm_phys"][key]["mean"], kind, latex=True)
        tex_lines.append(
            f"{label} & {vals[0]} & {vals[1]} & {vals[2]} & {d_delta} & {vals[3]} & {vals[4]} & {t_delta} \\\\"
        )
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "% Full multi-seed Mean +/- SD table across all 9 quality metrics (3 seeds x 10 group folds)",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        f"\\caption{{Multi-seed synthetic positive-sample quality across five augmentation methods (mean $\\pm$ SD across 3 independent random seeds of 10-fold averages; real training-positive power--voltage residual MAE is ${pv_real_ref:.4f}$).}}",
        "\\label{tab:physics_quality_full}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Metric & SMOTE & DGOT & DGOT-Phys & DGOT $\\Delta$ & TabDDPM-Q & TabDDPM-Q-Phys & TabDDPM-Q $\\Delta$ \\\\",
        "\\midrule",
    ])
    for idx, (key, label, kind) in enumerate(all_metrics):
        if idx == len(TABLE_METRICS_CORE):
            tex_lines.append("\\midrule")
        vals = [_fmt_pm(all_stats[v][key]["mean"], all_stats[v][key]["sd"], kind, latex=True) for v, _ in METHOD_ORDER]
        d_delta = _fmt_delta(all_stats["dgot_base"][key]["mean"], all_stats["dgot_phys"][key]["mean"], kind, latex=True)
        t_delta = _fmt_delta(all_stats["tabddpm_base"][key]["mean"], all_stats["tabddpm_phys"][key]["mean"], kind, latex=True)
        tex_lines.append(
            f"{label} & {vals[0]} & {vals[1]} & {vals[2]} & {d_delta} & {vals[3]} & {vals[4]} & {t_delta} \\\\"
        )
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    (tables_dir / "table_physics_quality_5methods.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    return df_csv


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate multi-seed SMOTE synthetic quality and generate 5-method comparison tables."
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEED_IDS))
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    parser.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    parser.add_argument("--k-neighbors", type=int, default=5)
    parser.add_argument("--no-sensitivity", action="store_true")
    parser.add_argument("--skip-tables", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.monotonic()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    cases = list(iter_cases(modes=args.modes, folds=args.folds, verify_preserved=True))
    df_smote, smote_payload = run_smote_evaluation(
        cases,
        seeds=args.seeds,
        k_neighbors=args.k_neighbors,
        run_sensitivity=not args.no_sensitivity,
    )

    csv_out = REPORTS_DIR / "smote_quality_multiseed.csv"
    json_out = REPORTS_DIR / "smote_quality_multiseed.json"
    df_smote.to_csv(csv_out, index=False)

    if not args.skip_tables:
        diff_stats = load_diffusion_multiseed_stats(
            REPORTS_DIR / "quality_folds.csv",
            REPORTS_DIR / "quality_summary.csv",
        )
        all_stats = {"smote": smote_payload["all_10_folds"], **diff_stats}
        smote_payload["five_method_summary"] = {
            var_key: {
                m: {
                    "mean": all_stats[var_key][m]["mean"],
                    "sd": all_stats[var_key][m]["sd"],
                }
                for m, _, _ in (list(TABLE_METRICS_CORE) + list(TABLE_METRICS_EXTENDED))
            }
            for var_key, _ in METHOD_ORDER
        }
        build_five_method_outputs(all_stats, smote_payload, TABLES_DIR)

    json_out.write_text(json.dumps(smote_payload, indent=2), encoding="utf-8")

    s_all = smote_payload["all_10_folds"]
    elapsed = time.monotonic() - t0
    print(
        f"[eval_smote_quality] Completed {len(df_smote)} SMOTE evaluations in {elapsed:.2f}s | "
        f"corr={s_all['corr_mae']['mean']:.4f}+/-{s_all['corr_mae']['sd']:.4f} "
        f"hr_hl={s_all['hr_hl_corr_mae']['mean']:.4f}+/-{s_all['hr_hl_corr_mae']['sd']:.4f} "
        f"pv_res={s_all['pv_residual_mae']['mean']:.4f}+/-{s_all['pv_residual_mae']['sd']:.4f} "
        f"uniq={100.0 * s_all['unique_ratio']['mean']:.2f}% "
        f"copy={100.0 * s_all['copy_positive']['mean']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
