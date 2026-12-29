"""Multi-seed aggregation, paired cycle bootstrap, synthetic quality comparison,
and publication table generator (CSV, Markdown, and LaTeX) for the HRSS
physics-informed diffusion experiments.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    BASELINES_DIR,
    CLASSIFIER_NAMES,
    MODES,
    OUTPUTS_DIR,
    RESULTS_DIR,
    SEED_IDS,
    TABLES_DIR,
    classification_metrics,
    cutoff,
    group_partitions,
    read_mode,
)
from quality import evaluate_quality as canonical_evaluate_quality  # noqa: E402

BOOTSTRAP_RESAMPLES: int = 5000
BOOTSTRAP_SEED: int = 42
VARIANTS: Tuple[str, ...] = ("dgot_base", "dgot_phys", "tabddpm_base", "tabddpm_phys")
VARIANT_FAMILY: Dict[str, str] = {
    "dgot_base": "dgot",
    "dgot_phys": "dgot",
    "tabddpm_base": "tabddpm",
    "tabddpm_phys": "tabddpm",
}


def _find_gen_npz(outputs_root: Path, variant: str, seed: int, mode: str, fold: int) -> Optional[Path]:
    family = VARIANT_FAMILY.get(variant, variant.split("_")[0])
    candidates = [
        outputs_root / family / variant / f"seed_{seed}" / f"{mode}_{fold}.npz",
        outputs_root / family / f"{variant}_seed{seed}" / f"{mode}_{fold}.npz",
        outputs_root / variant / f"seed_{seed}" / f"{mode}_{fold}.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _find_eval_npz(outputs_root: Path, variant: str, seed: int, mode: str, fold: int) -> Optional[Path]:
    family = VARIANT_FAMILY.get(variant, variant.split("_")[0])
    candidates = [
        outputs_root / family / "eval" / variant / f"seed_{seed}" / f"{mode}_{fold}.npz",
        outputs_root / family / f"{variant}_eval" / f"seed_{seed}" / f"{mode}_{fold}.npz",
        outputs_root / "eval" / variant / f"seed_{seed}" / f"{mode}_{fold}.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _extract_model_probs(ev: np.lib.npyio.NpzFile, n_val: int, n_test: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    v_list: List[np.ndarray] = []
    t_list: List[np.ndarray] = []
    for clf in CLASSIFIER_NAMES:
        arr = np.asarray(ev[clf], dtype=np.float64)
        assert arr.shape == (n_val + n_test,), f"Unexpected score length for {clf}: {arr.shape}"
        v, t = np.split(arr, [n_val])
        v_list.append(v)
        t_list.append(t)
    return v_list, t_list


def evaluate_quality_metrics(x_train: np.ndarray, y_train: np.ndarray, z: np.ndarray) -> dict:
    """Evaluate synthetic quality metrics using `quality.py`."""
    res = canonical_evaluate_quality(x_train, y_train, z)
    return {k: float(v) for k, v in res.items() if isinstance(v, (int, float, np.number))}


def collect_standalone_and_quality(
    outputs_root: Path,
    seeds: Sequence[int],
    reports_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute standalone classifier metrics, cycle counts, and synthetic quality across seeds."""
    standalone_rows: List[dict] = []
    cycle_rows: List[dict] = []
    quality_rows: List[dict] = []

    for mode in MODES:
        a = read_mode(mode, round_int=True)
        for fold, (tr, va, te) in enumerate(group_partitions(a)):
            x_tr = a["x"][tr]
            y_tr = a["y"][tr]
            y_va = a["y"][va]
            y_te = a["y"][te]
            e_te = a["e"][te]
            g_te = a["g"][te]

            # Include classical controls when diffusion baseline score archives are available
            hist_path = BASELINES_DIR / "tables" / f"{mode}_{fold}.npz"
            if hist_path.exists():
                hist = np.load(hist_path)
                np.testing.assert_array_equal(hist["train"], tr)
                np.testing.assert_array_equal(hist["val"], va)
                np.testing.assert_array_equal(hist["test"], te)
                for ctrl in ("none", "smote"):
                    for model in CLASSIFIER_NAMES:
                        arr = np.asarray(hist[f"{model}_{ctrl}"], dtype=np.float64)
                        v, t = np.split(arr, [len(va)])
                        thr = cutoff(y_va, v)
                        r = classification_metrics(y_te, t, thr, e_te)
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
                    for model, v, t in zip(CLASSIFIER_NAMES, v_list, t_list):
                        thr = cutoff(y_va, v)
                        r = classification_metrics(y_te, t, thr, e_te)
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
                    assert np.all(z == np.rint(z)), "Generated samples must be integer-rounded."
                    q = evaluate_quality_metrics(x_tr, y_tr, z)
                    q["overflow"] = float(gd["overflow"]) if "overflow" in gd else 0.0
                    q["seconds"] = float(gd["seconds"]) if "seconds" in gd else float("nan")
                    q["device"] = str(gd["device"]) if "device" in gd else ""
                    if "physics_loss" in gd:
                        pl_arr = np.asarray(gd["physics_loss"], dtype=np.float64)
                        pl_total = pl_arr[:, 0] if (pl_arr.ndim == 2 and pl_arr.shape[0] > 0) else pl_arr.ravel()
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
    """Compute 5,000-resample paired cycle bootstrap intervals for pooled F1 differences."""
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
    ]

    for mode, grp in cycle_df.groupby("mode"):
        n = int(grp["cycle"].nunique())
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        weights = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAP_RESAMPLES)
        W = np.vstack([np.ones(n), weights])

        def _stat_for_seed(variant: str, seed: int) -> np.ndarray:
            s_use = -1 if variant.startswith("ctrl_") else seed
            res = []
            for model in CLASSIFIER_NAMES:
                sub = grp[(grp["variant"] == variant) & (grp["seed"] == s_use) & (grp["model"] == model)].sort_values("cycle")
                np.testing.assert_array_equal(sub["cycle"].to_numpy(), np.arange(n))
                tp, pos, pred = (W @ sub[["tp", "pos", "pred"]].to_numpy(dtype=np.float64)).T
                res.append(2.0 * tp / np.maximum(1.0, pos + pred))
            return np.mean(res, axis=0)

        def _stat_seed_mean(variant: str) -> np.ndarray:
            if variant.startswith("ctrl_"):
                return _stat_for_seed(variant, -1)
            return np.mean([_stat_for_seed(variant, s) for s in seeds], axis=0)

        present = set(grp["variant"])
        for v_a, v_b in pairs:
            if v_a not in present or v_b not in present:
                continue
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


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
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


def generate_publication_tables(
    standalone_summary: pd.DataFrame,
    quality_summary: pd.DataFrame,
    reports_dir: Path,
    tables_dir: Path,
    seeds: Sequence[int],
) -> None:
    """Generate standalone comparison, synthetic quality, and per-seed stability tables."""
    diff_means_path = BASELINES_DIR / "results" / "classification_means.csv"
    diff_qual_path = BASELINES_DIR / "results" / "quality_means.csv"

    t1_rows: List[dict] = []
    if diff_means_path.exists():
        diff_means = pd.read_csv(diff_means_path)
        diff_tab = diff_means[diff_means["model"].isin(list(CLASSIFIER_NAMES))].groupby(
            ["mode", "method"], as_index=False
        )[["f1", "ap", "fpr"]].mean()

        def _add_baseline(label: str, method_key: str, budget: str) -> None:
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

        _add_baseline("No Augmentation", "none", "Fixed (CPU)")
        _add_baseline("Undersampling", "under", "1 seed")
        _add_baseline("Oversampling", "over", "1 seed")
        _add_baseline("Positive-Block Resampling", "blocks", "1 seed")
        _add_baseline("SMOTE", "smote", "1 seed")
        _add_baseline("Diffusion-TS (rows)", "DiffusionTS", "1 seed / 256 upd")
        _add_baseline("TabDDPM (raw, pilot)", "TabDDPM", "1 seed / 256 upd")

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
        "augmentation_comparison",
        "Standalone tabular classifier performance (mean across 5 group folds and RF, XGBoost, LightGBM; multi-seed rows report mean ± SD across 3 seeds).",
        "tab:standalone_comparison",
    )

    t2_rows: List[dict] = []
    if diff_qual_path.exists():
        diff_qual = pd.read_csv(diff_qual_path).set_index("method")
        for key, label in (("smote", "SMOTE (pilot)"), ("DiffusionTS", "Diffusion-TS (pilot)")):
            if key in diff_qual.index:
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
        "synthetic_quality_full",
        "Physical consistency and diversity of synthetic positive samples across 10 group folds (multi-seed rows show mean ± SD across 3 seeds).",
        "tab:synthetic_quality",
    )

    per_seed_st_path = reports_dir / "standalone_per_seed.csv"
    per_seed_q_path = reports_dir / "quality_per_seed.csv"
    if per_seed_st_path.exists() and per_seed_q_path.exists():
        per_seed_st = pd.read_csv(per_seed_st_path)
        per_seed_q = pd.read_csv(per_seed_q_path)
        t4_rows: List[dict] = []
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
                t4_rows.append({
                    "Variant": label,
                    "Seed": str(s),
                    "Std F1": _fmt_pct(st_s["f1"]),
                    "Opt F1": _fmt_pct(st_o["f1"]),
                    "Unseen P-V": _fmt_pct(qs["unseen_pair_pos"]),
                    "Corr MAE": f"{qs['corr_mae']:.4f}",
                    "HR-HL Corr MAE": f"{qs['hr_hl_corr_mae']:.4f}",
                    "P-V Res MAE": f"{qs['pv_residual_mae']:.4f}",
                    "Unique": _fmt_pct(qs["unique_ratio"]),
                })

        _write_table_bundle(
            pd.DataFrame(t4_rows),
            tables_dir,
            "multiseed_stability",
            "Per-seed stability across three independent random seeds for standalone classification F1 and synthetic sensor consistency.",
            "tab:multiseed_stability",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed aggregation, paired cycle bootstrap, and table export.")
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR, help="Root outputs directory.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Results directory.")
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR, help="Output tables directory.")
    parser.add_argument("--tables-only", action="store_true", help="Regenerate tables from existing result CSVs.")
    args = parser.parse_args()

    seeds = list(SEED_IDS)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)

    if args.tables_only:
        standalone_summary = pd.read_csv(args.results_dir / "standalone_summary.csv")
        quality_summary = pd.read_csv(args.results_dir / "quality_summary.csv")
    else:
        _, cycle_df, standalone_summary, quality_summary = collect_standalone_and_quality(
            outputs_root=args.outputs_dir,
            seeds=seeds,
            reports_dir=args.results_dir,
        )
        compute_standalone_bootstrap(cycle_df, seeds, args.results_dir)

    generate_publication_tables(
        standalone_summary=standalone_summary,
        quality_summary=quality_summary,
        reports_dir=args.results_dir,
        tables_dir=args.tables_dir,
        seeds=seeds,
    )
    print(f"Wrote tables to {args.tables_dir}.")


if __name__ == "__main__":
    main()
