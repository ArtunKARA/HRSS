"""Multi-seed aggregation, 5,000-resample paired cycle bootstrap, quality comparison,
and publication-ready Reviewer 3 table generator (CSV + Markdown + LaTeX).

Reads outputs strictly from `revision/physics_loss/outputs/` (plus read-only historical
baselines from `revision/diffusion/` and `revision/physics/`) and writes reports to
`revision/physics_loss/reports/` and tables to `revision/physics_loss/tables/`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVISION_DIR = HERE.parent
REPO_ROOT = REVISION_DIR.parent

if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))
if str(REVISION_DIR) not in sys.path:
    sys.path.append(str(REVISION_DIR))

from experiment import MODES, cutoff, metrics, partitions, read  # noqa: E402
from quality import evaluate_quality as canonical_evaluate_quality  # noqa: E402
from select_and_integrate import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    DEFAULT_SEEDS,
    DEFAULT_VARIANTS,
    MODELS,
    _extract_model_probs,
    _find_eval_npz,
    get_seeds_and_output_root,
    load_hrss_mode,
    run_pipeline as run_cascade_pipeline,
)

BLOCKS = [slice(j, j + 3) for j in range(0, 12, 3)] + [slice(12, 18)]
VARIANTS: Tuple[str, ...] = ("dgot_base", "dgot_phys", "tabddpm_base", "tabddpm_phys")


def _find_gen_npz(outputs_root: Path, variant: str, seed: int, mode: str, fold: int) -> Optional[Path]:
    family = DEFAULT_VARIANTS.get(variant, variant.split("_")[0])
    candidates = [
        outputs_root / family / variant / f"seed_{seed}" / f"{mode}_{fold}.npz",
        outputs_root / family / f"{variant}_seed{seed}" / f"{mode}_{fold}.npz",
        outputs_root / variant / f"seed_{seed}" / f"{mode}_{fold}.npz",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _unsupported_rate(ref: np.ndarray, synth: np.ndarray) -> float:
    valid = set(map(tuple, ref))
    return float(np.mean([tuple(row) not in valid for row in synth]))


def _corr_matrix(x: np.ndarray) -> np.ndarray:
    u = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)
    return (u.T @ u) / max(len(x), 1)


def _fallback_quality(x_train: np.ndarray, y_train: np.ndarray, z: np.ndarray) -> dict:
    """Fallback quality evaluator matching revision/physics + extended metrics if quality.py unavailable."""
    pos = x_train[y_train == 1]
    unseen_pair_pos = float(np.mean([_unsupported_rate(pos[:, j : j + 2], z[:, j : j + 2]) for j in range(1, 18, 3)]))
    unseen_pair_all = float(np.mean([_unsupported_rate(x_train[:, j : j + 2], z[:, j : j + 2]) for j in range(1, 18, 3)]))
    worst_block = float(max(_unsupported_rate(pos[:, b], z[:, b]) for b in BLOCKS))
    unseen_rails = float(_unsupported_rate(pos[:, 12:], z[:, 12:]))
    copy_positive = float(1.0 - _unsupported_rate(pos, z))
    c_pos = _corr_matrix(pos)
    c_z = _corr_matrix(z)
    corr_mae = float(np.abs(c_pos - c_z).mean())
    hr_hl_corr_mae = float(np.abs(c_pos[12:, 12:] - c_z[12:, 12:]).mean())
    unique_ratio = float(len(np.unique(z, axis=0)) / max(len(z), 1))

    # Train-only ridge predictor of Power from (Position, Voltage) per drive
    pv_errs = []
    for d in range(6):
        pos_col, pwr_col, vlt_col = 3 * d, 3 * d + 1, 3 * d + 2
        X_tr = np.column_stack([pos[:, pos_col], pos[:, vlt_col], np.ones(len(pos))])
        y_tr = pos[:, pwr_col]
        w = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]
        X_z = np.column_stack([z[:, pos_col], z[:, vlt_col], np.ones(len(z))])
        pred_z = X_z @ w
        std_pwr = max(float(pos[:, pwr_col].std()), 1.0)
        pv_errs.append(float(np.mean(np.abs(z[:, pwr_col] - pred_z)) / std_pwr))

    return {
        "unseen_pair_pos": unseen_pair_pos,
        "unseen_pair_all": unseen_pair_all,
        "worst_block": worst_block,
        "unseen_rails": unseen_rails,
        "copy_positive": copy_positive,
        "corr_mae": corr_mae,
        "hr_hl_corr_mae": hr_hl_corr_mae,
        "pv_residual_mae": float(np.mean(pv_errs)),
        "unique_ratio": unique_ratio,
    }


def evaluate_quality_metrics(x_train: np.ndarray, y_train: np.ndarray, z: np.ndarray) -> dict:
    """Call canonical revision/physics_loss/quality.py evaluator directly."""
    res = canonical_evaluate_quality(x_train, y_train, z)
    return {k: float(v) for k, v in res.items() if isinstance(v, (int, float, np.number))}


def collect_standalone_and_quality(
    outputs_root: Path,
    seeds: Sequence[int],
    reports_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute standalone classifier metrics, cycle stats, and synthetic quality across all seeds."""
    standalone_rows: List[dict] = []
    cycle_rows: List[dict] = []
    quality_rows: List[dict] = []

    for mode in MODES:
        a = load_hrss_mode(mode)
        splits = list(partitions(a, False))
        for fold, (tr, va, te) in enumerate(splits):
            x_tr = a["x"][tr]
            y_tr = a["y"][tr]
            y_va = a["y"][va]
            y_te = a["y"][te]
            e_te = a["e"][te]
            g_te = a["g"][te]

            # Preserved controls (none, smote) from revision/diffusion/tables
            hist = np.load(REVISION_DIR / f"diffusion/tables/{mode}_{fold}.npz")
            np.testing.assert_array_equal(hist["train"], tr)
            np.testing.assert_array_equal(hist["val"], va)
            np.testing.assert_array_equal(hist["test"], te)

            for ctrl in ("none", "smote"):
                for model in MODELS:
                    arr = np.asarray(hist[f"{model}_{ctrl}"], dtype=np.float64)
                    v, t = np.split(arr, [len(va)])
                    thr = cutoff(y_va, v)
                    r = metrics(y_te, t, thr, e_te)
                    standalone_rows.append({
                        "mode": mode,
                        "fold": fold,
                        "variant": f"ctrl_{ctrl}",
                        "seed": -1,
                        "model": model,
                        **r,
                    })
                    pred = t >= thr
                    yb = y_te.astype(bool)
                    for cyc in np.unique(g_te):
                        mask = g_te == cyc
                        cycle_rows.append({
                            "mode": mode,
                            "variant": f"ctrl_{ctrl}",
                            "seed": -1,
                            "model": model,
                            "cycle": int(cyc),
                            "tp": int((mask & yb & pred).sum()),
                            "pos": int((mask & yb).sum()),
                            "pred": int((mask & pred).sum()),
                        })

            # Preserved post-hoc constrained long_linked from revision/physics/cuda
            for prev_name, var_alias in (("DGOT", "prior_dgot_linked"), ("TabQuantile", "prior_tabddpm_linked")):
                prev_eval_path = REVISION_DIR / f"physics/cuda/{prev_name}_eval/{mode}_{fold}.npz"
                if prev_eval_path.exists():
                    pd_prev = np.load(prev_eval_path)
                    for model in MODELS:
                        arr = np.asarray(pd_prev[f"{model}_long_linked"], dtype=np.float64)
                        v, t = np.split(arr, [len(va)])
                        thr = cutoff(y_va, v)
                        r = metrics(y_te, t, thr, e_te)
                        standalone_rows.append({
                            "mode": mode,
                            "fold": fold,
                            "variant": var_alias,
                            "seed": -1,
                            "model": model,
                            **r,
                        })
                        pred = t >= thr
                        yb = y_te.astype(bool)
                        for cyc in np.unique(g_te):
                            mask = g_te == cyc
                            cycle_rows.append({
                                "mode": mode,
                                "variant": var_alias,
                                "seed": -1,
                                "model": model,
                                "cycle": int(cyc),
                                "tp": int((mask & yb & pred).sum()),
                                "pos": int((mask & yb).sum()),
                                "pred": int((mask & pred).sum()),
                            })

            # Multi-seed physics_loss variants
            for variant in VARIANTS:
                for seed in seeds:
                    eval_path = _find_eval_npz(outputs_root, variant, seed, mode, fold)
                    if eval_path is None:
                        raise FileNotFoundError(
                            f"Missing eval npz for {variant} seed={seed} {mode} fold={fold} under {outputs_root}"
                        )
                    ev = np.load(eval_path, allow_pickle=False)
                    for k_idx, expected in (("train", tr), ("val", va), ("test", te)):
                        np.testing.assert_array_equal(ev[k_idx], expected)
                    v_list, t_list = _extract_model_probs(ev, len(va), len(te))
                    for model, v, t in zip(MODELS, v_list, t_list):
                        thr = cutoff(y_va, v)
                        r = metrics(y_te, t, thr, e_te)
                        standalone_rows.append({
                            "mode": mode,
                            "fold": fold,
                            "variant": variant,
                            "seed": int(seed),
                            "model": model,
                            **r,
                        })
                        pred = t >= thr
                        yb = y_te.astype(bool)
                        for cyc in np.unique(g_te):
                            mask = g_te == cyc
                            cycle_rows.append({
                                "mode": mode,
                                "variant": variant,
                                "seed": int(seed),
                                "model": model,
                                "cycle": int(cyc),
                                "tp": int((mask & yb & pred).sum()),
                                "pos": int((mask & yb).sum()),
                                "pred": int((mask & pred).sum()),
                            })

                    # Synthetic quality directly from generated samples
                    gen_path = _find_gen_npz(outputs_root, variant, seed, mode, fold)
                    if gen_path is None:
                        raise FileNotFoundError(
                            f"Missing gen npz for {variant} seed={seed} {mode} fold={fold} under {outputs_root}"
                        )
                    gd = np.load(gen_path, allow_pickle=False)
                    np.testing.assert_array_equal(gd["train"], tr)
                    z = np.asarray(gd["samples"], dtype=np.float64)
                    expected_n = len(y_tr) - 2 * int(y_tr.sum())
                    assert len(z) == expected_n and z.shape[1] == 18
                    assert np.all(z == np.rint(z)), "Generated samples must be integer-rounded"
                    q = evaluate_quality_metrics(x_tr, y_tr, z)
                    q["overflow"] = float(gd["overflow"]) if "overflow" in gd else 0.0
                    q["seconds"] = float(gd["seconds"]) if "seconds" in gd else float("nan")
                    q["device"] = str(gd["device"]) if "device" in gd else ""
                    if "physics_loss" in gd:
                        pl_arr = np.asarray(gd["physics_loss"], dtype=np.float64)
                        if pl_arr.ndim == 2 and pl_arr.shape[0] > 0:
                            pl_total = pl_arr[:, 0]
                        else:
                            pl_total = pl_arr.ravel()
                        # Filter strictly positive logged steps (TabDDPM logs every 4 or 16 steps; unlogged rows are 0.0)
                        nz = pl_total[pl_total > 0.0]
                        if len(nz) > 0:
                            win = min(32, max(1, len(nz) // 10))
                            q["phys_loss_start"] = float(nz[:win].mean())
                            q["phys_loss_end"] = float(nz[-win:].mean())
                            q["phys_loss_logged_steps"] = int(len(nz))
                    if "phys_weight" in gd:
                        q["phys_weight"] = float(gd["phys_weight"])
                    quality_rows.append({
                        "mode": mode,
                        "fold": fold,
                        "variant": variant,
                        "seed": int(seed),
                        **q,
                    })

    standalone_df = pd.DataFrame(standalone_rows)
    cycle_df = pd.DataFrame(cycle_rows)
    quality_df = pd.DataFrame(quality_rows)

    standalone_df.to_csv(reports_dir / "standalone_folds.csv", index=False)
    cycle_df.to_csv(reports_dir / "standalone_cycles.csv", index=False)
    quality_df.to_csv(reports_dir / "quality_folds.csv", index=False)

    # Multi-seed summaries
    per_seed = (
        standalone_df.groupby(["mode", "variant", "seed"], as_index=False)[
            ["f1", "ap", "precision", "recall", "fpr", "auc"]
        ].mean()
    )
    per_seed.to_csv(reports_dir / "standalone_per_seed.csv", index=False)

    summary_rows = []
    for (mode, variant), grp in per_seed.groupby(["mode", "variant"]):
        row = {"mode": mode, "variant": variant, "n_seeds": int(len(grp))}
        for col in ("f1", "ap", "precision", "recall", "fpr", "auc"):
            vals = grp[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{col}_min"] = float(vals.min())
            row[f"{col}_max"] = float(vals.max())
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "standalone_summary.csv", index=False)

    # Per-classifier multi-seed breakdown
    per_seed_clf = (
        standalone_df.groupby(["mode", "variant", "model", "seed"], as_index=False)[
            ["f1", "ap", "precision", "recall", "fpr", "auc"]
        ].mean()
    )
    clf_rows = []
    for (mode, variant, model), grp in per_seed_clf.groupby(["mode", "variant", "model"]):
        row = {"mode": mode, "variant": variant, "model": model, "n_seeds": int(len(grp))}
        for col in ("f1", "ap", "fpr"):
            vals = grp[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        clf_rows.append(row)
    pd.DataFrame(clf_rows).to_csv(reports_dir / "standalone_per_classifier.csv", index=False)

    # Quality summaries (per seed & aggregated across seeds, overall and per mode)
    q_metric_cols = [
        c for c in quality_df.columns
        if c not in ("mode", "fold", "variant", "seed", "device") and pd.api.types.is_numeric_dtype(quality_df[c])
    ]
    q_per_seed = quality_df.groupby(["variant", "seed"], as_index=False)[q_metric_cols].mean()
    q_per_seed.to_csv(reports_dir / "quality_per_seed.csv", index=False)

    q_sum_rows = []
    for variant, grp in q_per_seed.groupby("variant"):
        row = {"scope": "all_10_folds", "variant": variant, "n_seeds": int(len(grp))}
        for col in q_metric_cols:
            vals = grp[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.nanmean(vals))
            row[f"{col}_std"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{col}_min"] = float(np.nanmin(vals))
            row[f"{col}_max"] = float(np.nanmax(vals))
        q_sum_rows.append(row)
    for (mode, variant), grp in quality_df.groupby(["mode", "variant"]):
        g_seed = grp.groupby("seed", as_index=False)[q_metric_cols].mean()
        row = {"scope": mode, "variant": variant, "n_seeds": int(len(g_seed))}
        for col in q_metric_cols:
            vals = g_seed[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.nanmean(vals))
            row[f"{col}_std"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{col}_min"] = float(np.nanmin(vals))
            row[f"{col}_max"] = float(np.nanmax(vals))
        q_sum_rows.append(row)
    q_summary_df = pd.DataFrame(q_sum_rows)
    q_summary_df.to_csv(reports_dir / "quality_summary.csv", index=False)

    return standalone_df, cycle_df, summary_df, q_summary_df


def compute_standalone_bootstrap(cycle_df: pd.DataFrame, seeds: Sequence[int], reports_dir: Path) -> pd.DataFrame:
    """5,000-resample paired cycle bootstrap matching revision/physics/report.py."""
    rows: List[dict] = []
    pairs = [
        ("dgot_phys", "dgot_base"),
        ("tabddpm_phys", "tabddpm_base"),
        ("dgot_phys", "ctrl_smote"),
        ("dgot_phys", "ctrl_none"),
        ("dgot_base", "ctrl_smote"),
        ("dgot_base", "ctrl_none"),
        ("tabddpm_phys", "ctrl_smote"),
        ("tabddpm_phys", "ctrl_none"),
        ("tabddpm_base", "ctrl_smote"),
        ("tabddpm_base", "ctrl_none"),
        ("dgot_phys", "prior_dgot_linked"),
        ("tabddpm_phys", "prior_tabddpm_linked"),
    ]

    for mode, grp in cycle_df.groupby("mode"):
        n = int(grp["cycle"].nunique())
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        weights = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAP_RESAMPLES)
        W = np.vstack([np.ones(n), weights])

        def _stat_for_seed(variant: str, seed: int) -> np.ndarray:
            s_use = -1 if variant.startswith(("ctrl_", "prior_")) else seed
            res = []
            for model in MODELS:
                sub = grp[(grp["variant"] == variant) & (grp["seed"] == s_use) & (grp["model"] == model)].sort_values("cycle")
                np.testing.assert_array_equal(sub["cycle"].to_numpy(), np.arange(n))
                tp, pos, pred = (W @ sub[["tp", "pos", "pred"]].to_numpy(dtype=np.float64)).T
                res.append(2.0 * tp / np.maximum(1.0, pos + pred))
            return np.mean(res, axis=0)

        def _stat_seed_mean(variant: str) -> np.ndarray:
            if variant.startswith(("ctrl_", "prior_")):
                return _stat_for_seed(variant, -1)
            return np.mean([_stat_for_seed(variant, s) for s in seeds], axis=0)

        for v_a, v_b in pairs:
            if v_a not in set(grp["variant"]) or v_b not in set(grp["variant"]):
                continue
            # Seed-averaged paired cycle bootstrap
            delta_avg = _stat_seed_mean(v_a) - _stat_seed_mean(v_b)
            lo, hi = np.quantile(delta_avg[1:], [0.025, 0.975])
            rows.append({
                "mode": mode,
                "seed": "mean_3seeds",
                "variant": v_a,
                "reference": v_b,
                "delta": float(delta_avg[0]),
                "ci_low": float(lo),
                "ci_high": float(hi),
            })
            # Per-seed paired cycle bootstrap
            for s in seeds:
                delta_s = _stat_for_seed(v_a, s) - _stat_for_seed(v_b, s)
                lo_s, hi_s = np.quantile(delta_s[1:], [0.025, 0.975])
                rows.append({
                    "mode": mode,
                    "seed": str(s),
                    "variant": v_a,
                    "reference": v_b,
                    "delta": float(delta_s[0]),
                    "ci_low": float(lo_s),
                    "ci_high": float(hi_s),
                })

    boot_df = pd.DataFrame(rows)
    boot_df.to_csv(reports_dir / "standalone_bootstrap.csv", index=False)
    return boot_df


# ---------------------------------------------------------------------------
# PUBLICATION TABLE EXPORT (CSV + MARKDOWN + LATEX)
# ---------------------------------------------------------------------------

def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _escape_latex(val: str) -> str:
    return (
        str(val)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("±", "$\\pm$")
        .replace("−", "-")
        .replace("–", "--")
    )


def _df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    col_spec = "l" + "r" * (len(cols) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{_escape_latex(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_escape_latex(c) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(_escape_latex(str(row[c])) for c in cols) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    return "\n".join(lines)


def _write_table_bundle(df: pd.DataFrame, tables_dir: Path, stem: str, caption: str, label: str) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / f"{stem}.csv", index=False)
    (tables_dir / f"{stem}.md").write_text(_df_to_markdown(df), encoding="utf-8")
    (tables_dir / f"{stem}.tex").write_text(_df_to_latex(df, caption, label), encoding="utf-8")


def _fmt_pct(val: float, digits: int = 2) -> str:
    return f"{100.0 * val:.{digits}f}%"


def _fmt_pct_pm(mean: float, std: float, digits: int = 2) -> str:
    return f"{100.0 * mean:.{digits}f} ± {100.0 * std:.{digits}f}%"


def _fmt_num_pm(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def generate_reviewer3_tables(
    standalone_summary: pd.DataFrame,
    quality_summary: pd.DataFrame,
    cascade_summary: pd.DataFrame,
    reports_dir: Path,
    tables_dir: Path,
    seeds: Sequence[int],
) -> None:
    """Build publication-ready Reviewer 3 comparison tables (CSV + Markdown + LaTeX)."""
    # Load preserved historical baselines
    diff_means = pd.read_csv(REVISION_DIR / "diffusion/results/means.csv")
    diff_tab = diff_means[diff_means["model"].isin(["RF", "XGB", "LGB"])].groupby(["mode", "method"], as_index=False)[
        ["f1", "ap", "fpr"]
    ].mean()
    phys_means = pd.read_csv(REVISION_DIR / "physics/cuda/report/means.csv")
    diff_qual = pd.read_csv(REVISION_DIR / "diffusion/quality/means.csv").set_index("method")
    phys_qual = pd.read_csv(REVISION_DIR / "physics/cuda/report/quality.csv")
    phys_qual_mean = phys_qual.groupby(["method", "arm"], as_index=False)[
        ["unseen_pair", "copy_positive", "corr_mae", "unique"]
    ].mean()

    # ---- TABLE 1: Standalone Tabular Augmentation Comparison ----
    t1_rows = []

    def _add_hist_diff(label: str, method_key: str, budget: str):
        s_row = diff_tab[(diff_tab["mode"] == "standard") & (diff_tab["method"] == method_key)].iloc[0]
        o_row = diff_tab[(diff_tab["mode"] == "optimized") & (diff_tab["method"] == method_key)].iloc[0]
        t1_rows.append({
            "Method": label,
            "Seeds / Budget": budget,
            "Std F1": _fmt_pct(s_row["f1"]),
            "Opt F1": _fmt_pct(o_row["f1"]),
            "Std AP": _fmt_pct(s_row["ap"]),
            "Opt AP": _fmt_pct(o_row["ap"]),
            "Std FPR": _fmt_pct(s_row["fpr"]),
            "Opt FPR": _fmt_pct(o_row["fpr"]),
        })

    _add_hist_diff("No Augmentation", "none", "Fixed (CPU)")
    _add_hist_diff("Undersampling", "under", "1 seed")
    _add_hist_diff("Oversampling", "over", "1 seed")
    _add_hist_diff("Positive-Block Resampling", "blocks", "1 seed")
    _add_hist_diff("SMOTE", "smote", "1 seed")
    _add_hist_diff("Diffusion-TS (rows)", "DiffusionTS", "1 seed / 256 upd")
    _add_hist_diff("TabDDPM (raw, pilot)", "TabDDPM", "1 seed / 256 upd")

    def _add_hist_phys(label: str, method_key: str, arm_key: str, budget: str):
        s_row = phys_means[(phys_means["mode"] == "standard") & (phys_means["method"] == method_key) & (phys_means["arm"] == arm_key)].iloc[0]
        o_row = phys_means[(phys_means["mode"] == "optimized") & (phys_means["method"] == method_key) & (phys_means["arm"] == arm_key)].iloc[0]
        t1_rows.append({
            "Method": label,
            "Seeds / Budget": budget,
            "Std F1": _fmt_pct(s_row["f1"]),
            "Opt F1": _fmt_pct(o_row["f1"]),
            "Std AP": _fmt_pct(s_row["ap"]),
            "Opt AP": _fmt_pct(o_row["ap"]),
            "Std FPR": _fmt_pct(s_row["fpr"]),
            "Opt FPR": _fmt_pct(o_row["fpr"]),
        })

    _add_hist_phys("DGOT Baseline (prior GPU)", "DGOT", "long_raw", "1 seed / 1,280 upd")
    _add_hist_phys("DGOT Post-hoc Projected (prior GPU)", "DGOT", "long_linked", "1 seed / 1,280 upd")
    _add_hist_phys("TabDDPM-Q Baseline (prior GPU)", "TabQuantile", "long_raw", "1 seed / 4,096 upd")
    _add_hist_phys("TabDDPM-Q Post-hoc Projected (prior GPU)", "TabQuantile", "long_linked", "1 seed / 4,096 upd")

    for var_key, label, budget in (
        ("dgot_base", "DGOT Baseline (multi-seed GPU)", f"{len(seeds)} seeds / 1,280 upd"),
        ("dgot_phys", "DGOT Physics-Loss (multi-seed GPU)", f"{len(seeds)} seeds / 1,280 upd"),
        ("tabddpm_base", "TabDDPM-Q Baseline (multi-seed GPU)", f"{len(seeds)} seeds / 4,096 upd"),
        ("tabddpm_phys", "TabDDPM-Q Physics-Loss (multi-seed GPU)", f"{len(seeds)} seeds / 4,096 upd"),
    ):
        s_row = standalone_summary[(standalone_summary["mode"] == "standard") & (standalone_summary["variant"] == var_key)].iloc[0]
        o_row = standalone_summary[(standalone_summary["mode"] == "optimized") & (standalone_summary["variant"] == var_key)].iloc[0]
        t1_rows.append({
            "Method": label,
            "Seeds / Budget": budget,
            "Std F1": _fmt_pct_pm(s_row["f1_mean"], s_row["f1_std"]),
            "Opt F1": _fmt_pct_pm(o_row["f1_mean"], o_row["f1_std"]),
            "Std AP": _fmt_pct_pm(s_row["ap_mean"], s_row["ap_std"]),
            "Opt AP": _fmt_pct_pm(o_row["ap_mean"], o_row["ap_std"]),
            "Std FPR": _fmt_pct_pm(s_row["fpr_mean"], s_row["fpr_std"]),
            "Opt FPR": _fmt_pct_pm(o_row["fpr_mean"], o_row["fpr_std"]),
        })

    _write_table_bundle(
        pd.DataFrame(t1_rows),
        tables_dir,
        "table1_standalone_comparison",
        "Standalone tabular classifier performance (mean across 5 group folds and RF, XGBoost, LightGBM; multi-seed rows report mean ± SD across 3 seeds).",
        "tab:standalone_comparison",
    )

    # ---- TABLE 2: Synthetic Physical Fidelity & Diversity ----
    t2_rows = []
    for key, label in (("smote", "SMOTE (pilot)"), ("DiffusionTS", "Diffusion-TS (pilot)")):
        r = diff_qual.loc[key]
        t2_rows.append({
            "Method": label,
            "Unseen P-V (Pos)": f"{100.0 * r['unsupported_pairs']:.2f}% (all-tr)",
            "Corr MAE": f"{r['correlation_mae']:.4f}",
            "HR-HL Corr MAE": "--",
            "P-V Res MAE": "--",
            "P-V Dist": "--",
            "Wasserstein": f"{r['wasserstein']:.4f}",
            "Unique": _fmt_pct(r["unique"]),
            "Pos Copy": _fmt_pct(r["copy_positive"]),
        })
    # Also evaluate canonical quality.py on preserved revision/physics/cuda long_raw & long_linked for apples-to-apples Table 2
    prior_q_rows = []
    for mode in MODES:
        a = load_hrss_mode(mode)
        for fold, (tr, va, te) in enumerate(partitions(a, False)):
            x_tr, y_tr = a["x"][tr], a["y"][tr]
            for pm in ("DGOT", "TabQuantile"):
                raw_p = REVISION_DIR / f"physics/cuda/{pm}/{mode}_{fold}.npz"
                ev_p = REVISION_DIR / f"physics/cuda/{pm}_eval/{mode}_{fold}.npz"
                if raw_p.exists():
                    z_raw = np.asarray(np.load(raw_p)["samples"], dtype=np.float64)
                    q_raw = evaluate_quality_metrics(x_tr, y_tr, z_raw)
                    prior_q_rows.append({"mode": mode, "fold": fold, "method": pm, "arm": "long_raw", **q_raw})
                if ev_p.exists():
                    z_lnk = np.asarray(np.load(ev_p)["samples_long_linked"], dtype=np.float64)
                    q_lnk = evaluate_quality_metrics(x_tr, y_tr, z_lnk)
                    prior_q_rows.append({"mode": mode, "fold": fold, "method": pm, "arm": "long_linked", **q_lnk})
    prior_q_df = pd.DataFrame(prior_q_rows)
    prior_q_df.to_csv(reports_dir / "prior_quality_folds.csv", index=False)
    prior_q_mean = prior_q_df.groupby(["method", "arm"], as_index=False)[
        ["unseen_pair_pos", "corr_mae", "hr_hl_corr_mae", "pv_residual_mae", "pv_manifold_dist", "wasserstein_pos", "rail_gap_gt10", "unique_ratio", "copy_positive"]
    ].mean()

    for m_key, a_key, label in (
        ("DGOT", "long_raw", "DGOT Baseline (prior GPU, 1 seed)"),
        ("DGOT", "long_linked", "DGOT Post-hoc Projected (prior GPU, 1 seed)"),
        ("TabQuantile", "long_raw", "TabDDPM-Q Baseline (prior GPU, 1 seed)"),
        ("TabQuantile", "long_linked", "TabDDPM-Q Post-hoc Projected (prior GPU, 1 seed)"),
    ):
        r = prior_q_mean[(prior_q_mean["method"] == m_key) & (prior_q_mean["arm"] == a_key)].iloc[0]
        t2_rows.append({
            "Method": label,
            "Unseen P-V (Pos)": _fmt_pct(r["unseen_pair_pos"]),
            "Corr MAE": f"{r['corr_mae']:.4f}",
            "HR-HL Corr MAE": f"{r['hr_hl_corr_mae']:.4f}",
            "P-V Res MAE": f"{r['pv_residual_mae']:.4f}",
            "P-V Dist": f"{r['pv_manifold_dist']:.4f}",
            "Wasserstein": f"{r['wasserstein_pos']:.4f}",
            "Unique": _fmt_pct(r["unique_ratio"]),
            "Pos Copy": _fmt_pct(r["copy_positive"]),
        })

    q_all = quality_summary[quality_summary["scope"] == "all_10_folds"].set_index("variant")
    for var_key, label in (
        ("dgot_base", f"DGOT Baseline ({len(seeds)} seeds)"),
        ("dgot_phys", f"DGOT Physics-Loss ({len(seeds)} seeds)"),
        ("tabddpm_base", f"TabDDPM-Q Baseline ({len(seeds)} seeds)"),
        ("tabddpm_phys", f"TabDDPM-Q Physics-Loss ({len(seeds)} seeds)"),
    ):
        r = q_all.loc[var_key]
        t2_rows.append({
            "Method": label,
            "Unseen P-V (Pos)": _fmt_pct_pm(r["unseen_pair_pos_mean"], r["unseen_pair_pos_std"]),
            "Corr MAE": _fmt_num_pm(r["corr_mae_mean"], r["corr_mae_std"]),
            "HR-HL Corr MAE": _fmt_num_pm(r["hr_hl_corr_mae_mean"], r["hr_hl_corr_mae_std"]),
            "P-V Res MAE": _fmt_num_pm(r["pv_residual_mae_mean"], r["pv_residual_mae_std"]),
            "P-V Dist": _fmt_num_pm(r["pv_manifold_dist_mean"], r["pv_manifold_dist_std"]),
            "Wasserstein": _fmt_num_pm(r["wasserstein_pos_mean"], r["wasserstein_pos_std"]),
            "Unique": _fmt_pct_pm(r["unique_ratio_mean"], r["unique_ratio_std"]),
            "Pos Copy": _fmt_pct_pm(r["copy_positive_mean"], r["copy_positive_std"]),
        })

    _write_table_bundle(
        pd.DataFrame(t2_rows),
        tables_dir,
        "table2_synthetic_quality",
        "Physical consistency and diversity of synthetic positive samples across 10 group folds (multi-seed rows show mean ± SD across 3 seeds).",
        "tab:synthetic_quality",
    )

    # ---- TABLE 3: guard0.8 Cascade Integration ----
    prior_casc = pd.read_csv(REVISION_DIR / "physics/cuda/report/cascade_means.csv")
    prior_boot = pd.read_csv(REVISION_DIR / "physics/cuda/report/cascade_bootstrap.csv")
    t3_rows = []
    strategy_order = [
        ("baseline_guard0.8", "guard0.8 Baseline"),
        ("ctrl_none_legacy", "guard0.8 + No-Aug (legacy max val)"),
        ("ctrl_smote_legacy", "guard0.8 + SMOTE (legacy max val)"),
        ("val_sel_ens_fold_local", "guard0.8 + Val-Selected (Fold-Local, zero overlap)"),
        ("val_sel_ens_per_mode", "guard0.8 + Val-Selected (Per-Mode)"),
        ("val_sel_ens_unified", "guard0.8 + Val-Selected (Unified)"),
        ("dgot_phys__ens__val_unified", "guard0.8 + DGOT Phys-Loss Ens (Val-Unified)"),
        ("tabddpm_phys__ens__val_unified", "guard0.8 + TabDDPM-Q Phys-Loss Ens (Val-Unified)"),
        ("dgot_phys__ens__legacy", "guard0.8 + DGOT Phys-Loss Ens (Legacy max val)"),
        ("tabddpm_phys__ens__legacy", "guard0.8 + TabDDPM-Q Phys-Loss Ens (Legacy max val)"),
    ]
    for mode in MODES:
        mode_lbl = "Standard" if mode == "standard" else "Optimized"
        for shift in (0, 1):
            sh_lbl = "Original (s=0)" if shift == 0 else "Shifted (s=1)"
            # Add prior exploratory linked DGOT & TabDDPM for direct comparison
            for strat_key, strat_lbl in strategy_order:
                sub = cascade_summary[
                    (cascade_summary["strategy"] == strat_key)
                    & (cascade_summary["mode"] == mode)
                    & (cascade_summary["shift"] == shift)
                ]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                ci_str = (
                    "0.000 (ref)"
                    if strat_key == "baseline_guard0.8"
                    else f"{100.0 * r['delta_pooled_f1']:+.3f} [{100.0 * r['ci_low']:+.3f}, {100.0 * r['ci_high']:+.3f}]"
                )
                t3_rows.append({
                    "Mode": mode_lbl,
                    "Label": sh_lbl,
                    "System": strat_lbl,
                    "Mean F1": _fmt_pct(r["mean_f1"]),
                    "Pooled dF1 (pp, 95% CI)": ci_str,
                    "Max Fold FPR": _fmt_pct(r["max_fpr"], 3),
                    "FPR < 1%": "PASS" if bool(r["passes_fpr_1pct"]) else "FAIL",
                    "Power Recall": _fmt_pct(r["power_recall"]),
                    "Extra TP / FP": f"{int(r['extra_tp'])} / {int(r['extra_fp'])}",
                })
            for pm, pm_lbl in (("DGOT", "Prior Post-hoc DGOT (exploratory)"), ("TabQuantile", "Prior Post-hoc TabDDPM-Q (exploratory)")):
                pr = prior_casc[
                    (prior_casc["mode"] == mode)
                    & (prior_casc["method"] == pm)
                    & (prior_casc["arm"] == "long_linked")
                    & (prior_casc["shift"] == shift)
                ].iloc[0]
                pb = prior_boot[
                    (prior_boot["mode"] == mode)
                    & (prior_boot["method"] == pm)
                    & (prior_boot["shift"] == shift)
                ].iloc[0]
                t3_rows.append({
                    "Mode": mode_lbl,
                    "Label": sh_lbl,
                    "System": pm_lbl,
                    "Mean F1": _fmt_pct(pr["mean_f1"]),
                    "Pooled dF1 (pp, 95% CI)": f"{100.0 * pb['delta']:+.3f} [{100.0 * pb['low']:+.3f}, {100.0 * pb['high']:+.3f}]",
                    "Max Fold FPR": _fmt_pct(pr["max_fpr"], 3),
                    "FPR < 1%": "PASS" if pr["max_fpr"] < 0.01 else "FAIL",
                    "Power Recall": _fmt_pct(pr["power_recall"]),
                    "Extra TP / FP": f"{int(pb['extra_tp'])} / {int(pb['extra_fp'])}",
                })

    _write_table_bundle(
        pd.DataFrame(t3_rows),
        tables_dir,
        "table3_guard08_cascade",
        "Integration with archived guard0.8 detector across matched 10 group folds under original (shift=0) and shifted (shift=1) labels.",
        "tab:guard08_cascade",
    )

    # ---- TABLE 4: Multi-seed Stability Breakdown ----
    per_seed_st = pd.read_csv(reports_dir / "standalone_per_seed.csv")
    per_seed_q = pd.read_csv(reports_dir / "quality_per_seed.csv")
    t4_rows = []
    for var_key, label in (
        ("dgot_base", "DGOT Baseline"),
        ("dgot_phys", "DGOT Physics-Loss"),
        ("tabddpm_base", "TabDDPM-Q Baseline"),
        ("tabddpm_phys", "TabDDPM-Q Physics-Loss"),
    ):
        for s in seeds:
            st_s = per_seed_st[(per_seed_st["variant"] == var_key) & (per_seed_st["seed"] == s) & (per_seed_st["mode"] == "standard")].iloc[0]
            st_o = per_seed_st[(per_seed_st["variant"] == var_key) & (per_seed_st["seed"] == s) & (per_seed_st["mode"] == "optimized")].iloc[0]
            qs = per_seed_q[(per_seed_q["variant"] == var_key) & (per_seed_q["seed"] == s)].iloc[0]
            cs_s0 = cascade_summary[(cascade_summary["strategy"] == f"{var_key}__seed{s}__val_unified") & (cascade_summary["mode"] == "standard") & (cascade_summary["shift"] == 0)].iloc[0]
            cs_o1 = cascade_summary[(cascade_summary["strategy"] == f"{var_key}__seed{s}__val_unified") & (cascade_summary["mode"] == "optimized") & (cascade_summary["shift"] == 1)].iloc[0]
            t4_rows.append({
                "Variant": label,
                "Seed": str(s),
                "Std F1": _fmt_pct(st_s["f1"]),
                "Opt F1": _fmt_pct(st_o["f1"]),
                "Unseen P-V": _fmt_pct(qs["unseen_pair_pos"]),
                "Corr MAE": f"{qs['corr_mae']:.4f}",
                "Unique": _fmt_pct(qs["unique_ratio"]),
                "Cascade Std F1 (s=0)": _fmt_pct(cs_s0["mean_f1"]),
                "Cascade Opt Max FPR (s=1)": _fmt_pct(cs_o1["max_fpr"], 3),
            })

    _write_table_bundle(
        pd.DataFrame(t4_rows),
        tables_dir,
        "table4_multiseed_stability",
        "Per-seed stability across all three independent random seeds for standalone performance, synthetic quality, and validation-calibrated guard0.8 cascade.",
        "tab:multiseed_stability",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed aggregation, bootstrap, and Reviewer 3 table generation.")
    parser.add_argument("--outputs-dir", type=Path, default=None, help="Root outputs directory.")
    parser.add_argument("--reports-dir", type=Path, default=HERE / "reports", help="Output reports directory.")
    parser.add_argument("--tables-dir", type=Path, default=HERE / "tables", help="Output tables directory.")
    parser.add_argument("--skip-cascade", action="store_true", help="Skip re-running select_and_integrate.py if already generated.")
    args = parser.parse_args()

    seeds, default_out = get_seeds_and_output_root()
    outputs_root = args.outputs_dir or default_out
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running multi-seed report for seeds={seeds}, outputs_root={outputs_root}")
    _, cycle_df, standalone_summary, quality_summary = collect_standalone_and_quality(
        outputs_root=outputs_root,
        seeds=seeds,
        reports_dir=args.reports_dir,
    )
    boot_df = compute_standalone_bootstrap(cycle_df, seeds, args.reports_dir)

    if args.skip_cascade and (args.reports_dir / "cascade_summary.csv").exists():
        cascade_summary = pd.read_csv(args.reports_dir / "cascade_summary.csv")
    else:
        casc_res = run_cascade_pipeline(
            outputs_root=outputs_root,
            reports_dir=args.reports_dir,
            seeds=seeds,
        )
        cascade_summary = casc_res["summary"]

    generate_reviewer3_tables(
        standalone_summary=standalone_summary,
        quality_summary=quality_summary,
        cascade_summary=cascade_summary,
        reports_dir=args.reports_dir,
        tables_dir=args.tables_dir,
        seeds=seeds,
    )

    print("\n=== STANDALONE MULTI-SEED SUMMARY ===")
    print(standalone_summary[["mode", "variant", "n_seeds", "f1_mean", "f1_std", "ap_mean", "fpr_mean"]].to_string(index=False))
    print("\n=== QUALITY MULTI-SEED SUMMARY (ALL 10 FOLDS) ===")
    q_all = quality_summary[quality_summary["scope"] == "all_10_folds"]
    cols_show = [c for c in ["variant", "unseen_pair_pos_mean", "corr_mae_mean", "hr_hl_corr_mae_mean", "pv_residual_mae_mean", "unique_ratio_mean", "copy_positive_mean"] if c in q_all.columns]
    print(q_all[cols_show].to_string(index=False))
    print("\n=== STANDALONE BOOTSTRAP (3-SEED MEAN) ===")
    print(boot_df[boot_df["seed"] == "mean_3seeds"][["mode", "variant", "reference", "delta", "ci_low", "ci_high"]].to_string(index=False))
    print(f"\nWrote reports to {args.reports_dir} and tables to {args.tables_dir}.")


if __name__ == "__main__":
    main()
