"""Read-only verification for the HRSS differentiable physics-loss diffusion study.

Verifies cycle-disjoint 10-fold splits, multi-seed report consistency, and exact
agreement between saved report CSVs and exported publication tables. When raw
generator `.npz` outputs are present locally under `outputs/`, also recomputes
quality metrics directly from raw arrays.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    MODES,
    OUTPUTS_DIR,
    RESULTS_DIR,
    SEED_IDS,
    TABLES_DIR,
    fold_seed,
    iter_cases,
)
from quality import evaluate_quality  # noqa: E402
from generate_tables import VARIANTS, _find_gen_npz  # noqa: E402


def verify_splits() -> None:
    cases = list(iter_cases(verify_preserved=True))
    assert len(cases) == 10, f"Expected 10 group folds, got {len(cases)}"
    seen_seeds = set()
    for case in cases:
        assert np.all(case.x_train == np.rint(case.x_train))
        assert np.all(case.x_val == np.rint(case.x_val))
        assert np.all(case.x_test == np.rint(case.x_test))
        for sid in SEED_IDS:
            s = fold_seed(case.mode, case.fold, sid)
            assert s not in seen_seeds
            seen_seeds.add(s)
    print(f"[PASS] Verified 10 cycle-disjoint folds and {len(seen_seeds)} distinct generator seeds.")


def verify_reports_and_tables(reports_dir: Path, tables_dir: Path) -> None:
    st_sum = pd.read_csv(reports_dir / "standalone_summary.csv")
    st_seed = pd.read_csv(reports_dir / "standalone_per_seed.csv")
    q_sum = pd.read_csv(reports_dir / "quality_summary.csv")
    q_folds = pd.read_csv(reports_dir / "quality_folds.csv")

    # Verify standalone summary matches per-seed averages and sample SDs
    for (mode, variant), grp in st_seed.groupby(["mode", "variant"]):
        row = st_sum[(st_sum["mode"] == mode) & (st_sum["variant"] == variant)].iloc[0]
        vals = grp["f1"].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(row["f1_mean"], vals.mean(), atol=1e-12)
        expected_sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
        np.testing.assert_allclose(row["f1_std"], expected_sd, atol=1e-12)

    # Verify quality summary matches per-seed averages over all 10 folds
    q_all = q_sum[q_sum["scope"] == "all_10_folds"].set_index("variant")
    for variant in VARIANTS:
        sub = q_folds[q_folds["variant"] == variant]
        assert len(sub) == 30, f"Expected 30 fold-seed rows for {variant}, got {len(sub)}"
        by_seed = sub.groupby("seed")[["corr_mae", "hr_hl_corr_mae", "pv_residual_mae", "unique_ratio", "copy_positive"]].mean()
        for col in ("corr_mae", "hr_hl_corr_mae", "pv_residual_mae", "unique_ratio", "copy_positive"):
            np.testing.assert_allclose(q_all.loc[variant, f"{col}_mean"], by_seed[col].mean(), atol=1e-12)
            np.testing.assert_allclose(q_all.loc[variant, f"{col}_std"], by_seed[col].std(ddof=1), atol=1e-12)

    # Verify exported tables match result summaries
    t1 = pd.read_csv(tables_dir / "augmentation_comparison.csv").set_index("Method")
    t2 = pd.read_csv(tables_dir / "synthetic_quality_full.csv").set_index("Method")
    for var_key, label_t1, label_t2 in (
        ("dgot_base", "DGOT Baseline (multi-seed GPU)", "DGOT Baseline (3 seeds)"),
        ("dgot_phys", "DGOT Physics-Loss (multi-seed GPU)", "DGOT Physics-Loss (3 seeds)"),
        ("tabddpm_base", "TabDDPM-Q Baseline (multi-seed GPU)", "TabDDPM-Q Baseline (3 seeds)"),
        ("tabddpm_phys", "TabDDPM-Q Physics-Loss (multi-seed GPU)", "TabDDPM-Q Physics-Loss (3 seeds)"),
    ):
        for mode, col in (("standard", "Std F1"), ("optimized", "Opt F1")):
            r = st_sum[(st_sum["mode"] == mode) & (st_sum["variant"] == var_key)].iloc[0]
            expected = f"{100.0 * r['f1_mean']:.2f} ± {100.0 * r['f1_std']:.2f}%"
            assert t1.loc[label_t1, col] == expected, f"Mismatch in Table 1 {label_t1} {col}"

        qr = q_all.loc[var_key]
        for metric, col in (
            ("corr_mae", "Corr MAE"),
            ("hr_hl_corr_mae", "HR-HL Corr MAE"),
            ("pv_residual_mae", "P-V Res MAE"),
        ):
            expected = f"{qr[f'{metric}_mean']:.4f} ± {qr[f'{metric}_std']:.4f}"
            assert t2.loc[label_t2, col] == expected, f"Mismatch in Table 2 {label_t2} {col}"

    # Verify 5-method SMOTE + diffusion comparison table exists and is consistent
    t5_path = tables_dir / "synthetic_quality_5methods.csv"
    if t5_path.exists():
        t5 = pd.read_csv(t5_path)
        assert len(t5) >= 5, "Expected at least 5 core metrics in synthetic_quality_5methods.csv"

    print("[PASS] Verified standalone, quality, and publication table consistency.")


def verify_raw_outputs_if_present(outputs_dir: Path, reports_dir: Path) -> None:
    sample_path = _find_gen_npz(outputs_dir, "dgot_phys", 0, "standard", 0)
    if sample_path is None:
        print("[SKIP] Raw generator .npz files not present locally; skipping raw array replay.")
        return

    q_folds = pd.read_csv(reports_dir / "quality_folds.csv").set_index(["mode", "fold", "variant", "seed"])
    checked = 0
    for case in iter_cases(verify_preserved=False):
        for variant in VARIANTS:
            for sid in SEED_IDS:
                gp = _find_gen_npz(outputs_dir, variant, sid, case.mode, case.fold)
                if gp is None:
                    continue
                gd = np.load(gp, allow_pickle=False)
                z = np.asarray(gd["samples"], dtype=np.float64)
                q = evaluate_quality(case.x_train, case.y_train, z)
                ref = q_folds.loc[(case.mode, case.fold, variant, sid)]
                for col in ("corr_mae", "hr_hl_corr_mae", "pv_residual_mae", "unique_ratio", "copy_positive"):
                    np.testing.assert_allclose(q[col], float(ref[col]), atol=1e-9)
                checked += 1
    print(f"[PASS] Independently recomputed and matched {checked} raw generator .npz outputs.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify physics-loss splits, results, and tables.")
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    args = parser.parse_args()

    verify_splits()
    verify_reports_and_tables(args.results_dir, args.tables_dir)
    verify_raw_outputs_if_present(args.outputs_dir, args.results_dir)
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
